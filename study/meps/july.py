"""MEPS: another algorithm or another training outcome, July to December.

    python -m study.meps.july --fit --device cuda:0 [--methods resnet transformer]
    python -m study.meps.july [--draws 2000]

The outcome of the main analysis covers the whole second year, and the interview that completes the predictors falls in that
year. Here people interviewed by June are kept, expenditure is left out, and a stay counts only if it began between July and
December. Linear logistic regression and the 4 other methods are fitted once to all development participants of panels 13 to
21, trained on any such stay and on a target stay. The target cases reached are counted in 20% of each later panel, with 2,000
resamples of sampling units and fitted models fixed. TabICLv2 scores each later panel by itself.
Scores go to <data>/scores_july. Writes results/meps/july.csv (each method and training outcome) and july_contrasts.csv.
Aggregate outputs only.
"""
import argparse
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '2')
import numpy as np
import pandas as pd

from study.audit.core import Ranked, resampling_weights
from study.meps.later_window import everyone
from study.meps.refit import EXPENDITURE
from study.meps.training_outcome import SAMPLES
from study.models.rows import bind, check
from study.models.zoo import FIT
from study.paths import DATA, RESULTS

ALPHA, T = 0.20, RESULTS / 'meps'
FOLD = DATA / 'scores_july'
METHODS = ('logistic', 'boost', 'resnet', 'transformer', 'tabicl')
OUTCOMES = {'any': 'late', 'target': 'late_target'}


def fit(methods, device):
    z, x, meta = everyone()
    cols = [c for c in meta['feature_sets']['full'] if c != EXPENDITURE]
    cat = [c for c in meta.get('categorical', []) if c in cols]
    dev, new = (z.panel <= 21) & z.late_eligible, z.panel >= 22
    xd, panel = x.loc[dev, cols].reset_index(drop=True), z.panel[new].to_numpy()
    xt = x.loc[new, cols].reset_index(drop=True)
    FOLD.mkdir(parents=True, exist_ok=True)
    rows_ = pd.concat([z, x], axis=1)
    for m in methods:
        for o, column in OUTCOMES.items():
            out, t0 = FOLD / f'{m}.{o}.npy', time.time()
            bind(out, rows_[dev], rows_[new], predictors=cols, categorical=cat)
            if out.exists():
                continue
            y, s = z.loc[dev, column].to_numpy(int), np.empty(len(xt), np.float32)
            score = lambda rows: FIT[m](xd, y, xt[rows].reset_index(drop=True), cat, seed=0, device=device, groups=np.arange(len(xd)))
            for rows in ([panel == k for k in (22, 23, 24)] if m == 'tabicl' else [np.ones(len(xt), bool)]):
                s[rows] = score(rows)
            assert np.isfinite(s).all()
            np.save(out, s)
            print(m, o, len(xd), int(y.sum()), f'{time.time() - t0:.0f}s', flush=True)


def reached(job):
    """Target cases reached by every list in every resample; the first row is the sample itself."""
    z, cluster, keep, draws = job
    t, cluster = z[keep].reset_index(drop=True), cluster[keep]
    y, panel = t.late_target.to_numpy(float), t.panel.to_numpy()
    lists = {(m, o): Ranked(np.load(FOLD / f'{m}.{o}.npy')[keep], panel) for m in METHODS for o in OUTCOMES}
    rng, done, out, cases = np.random.default_rng(37), 0, {k: [] for k in lists}, []
    while done < draws + 1:
        w = np.ones((1, len(t))) if done == 0 else resampling_weights(len(t), min(50, draws + 1 - done), rng, cluster).astype(float)
        done += len(w)
        cases.append(w @ y)
        for k, r in lists.items():
            out[k].append((w * r.invite(ALPHA, w)) @ y)
    return t, {k: np.concatenate(v) for k, v in out.items()}, np.concatenate(cases)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fit', action='store_true')
    p.add_argument('--methods', nargs='*', default=METHODS)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    warnings.filterwarnings('ignore', category=FutureWarning)
    if a.fit:
        return fit(a.methods, a.device)
    z, x, _ = everyone()
    check(FOLD.glob('*.npy'), pd.concat([z, x], axis=1)[z.panel >= 22])
    dev = z[(z.panel <= 21) & z.late_eligible]
    e, cluster = z[z.panel >= 22].reset_index(drop=True), x.loc[z.panel >= 22, 'cluster'].to_numpy()
    keep = [((e.panel < 24 if k == 0 else e.panel == 24) & e.late_eligible).to_numpy() for k in range(2)]
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(reached, [(e, cluster, k, a.draws) for k in keep]))
    rows, contrasts = [], []
    for smp, (t, hit, cases) in zip(SAMPLES, res):
        base = dict(sample=smp, development=len(dev), development_any=int(dev.late.sum()), development_target=int(dev.late_target.sum()),
                    people=len(t), any_cases=int(t.late.sum()), target_cases=int(t.late_target.sum()), places=ALPHA * len(t))
        share = {k: 100 * v / cases for k, v in hit.items()}
        first = share['logistic', 'any']
        ci = lambda v: dict(zip(('lo', 'hi'), np.quantile(v[1:], [0.025, 0.975])))
        for (m, o), v in share.items():
            rows.append(base | dict(method=m, trained=o, reached=hit[m, o][0], capture=v[0], difference=(v - first)[0], **ci(v - first)))
        algorithm = np.mean([share[m, 'any'] for m in METHODS[1:]], axis=0) - first
        outcome = share['logistic', 'target'] - first
        methods = np.mean([share[m, 'target'] for m in METHODS[1:]], axis=0) - share['logistic', 'target']
        for name, v in (('another algorithm', algorithm), ('another training outcome', outcome), ('outcome minus algorithm', outcome - algorithm),
                        ('all on the target', methods)):
            contrasts.append(dict(sample=smp, contrast=name, points=v[0], **ci(v), draws=a.draws))
    pd.DataFrame(rows).to_csv(T / 'july.csv', index=False)
    pd.DataFrame(contrasts).to_csv(T / 'july_contrasts.csv', index=False)
    print(pd.DataFrame(rows).drop(columns=['development', 'development_any', 'development_target']).round(2).to_string(index=False))
    print(pd.DataFrame(contrasts).round(2).to_string(index=False))


if __name__ == '__main__':
    main()
