"""Added variables that carry the gain in 2 amyloid PET tasks. Aggregate outputs only.

    python -m study.audit.added_predictors [--draws 2000]

Logistic regression and boosting with their fixed configurations are fitted on variants of the predictor
sets of A4 and HABS-HD, and variants are compared at 20% capacity with the paired bootstrap of the
main analysis. Writes results/replacement/added_predictors.csv.
"""
import argparse
import os

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '4')
import numpy as np
import pandas as pd

from study.audit.core import Ranked, audit, resampling_weights
from study.models.zoo import FIT, load_task
from study.paths import RESULTS

ALPHA = 0.20
MODELS = ('logistic', 'boost')
KEYS = ('share', 'gain', 'loss', 'net', 'capture_diff', 'auc_diff')


def comparisons(task, frame, sets):
    """Predictor variants (name -> columns), comparisons (new, reference) and row restrictions."""
    if task == 'a4_amyloid':
        base, full = sets['base'], sets['full']
        variants = {'base': base, 'base + APOE': base + ['x_apoe4_count'],
                    'full without APOE': [c for c in full if c != 'x_apoe4_count'], 'full': full}
        pairs = [('base + APOE', 'base'), ('full without APOE', 'base'), ('full', 'base'), ('full', 'base + APOE'),
                 ('full', 'full without APOE')]
        return variants, pairs, {'all': np.ones(len(frame), bool)}
    if task == 'habshd_amyloid':
        full, plasma = sets['full'], sets['plasma']
        assays = [c for c in plasma if c not in full]
        for c in assays:                                           # which results exist, without their values
            frame['x_flag_' + c[2:]] = frame[c].isna().astype(float)
        flags = ['x_flag_' + c[2:] for c in assays]
        variants = {'clinical': full, 'clinical + which assays were run': full + flags, 'clinical + plasma': plasma}
        pairs = [('clinical + which assays were run', 'clinical'), ('clinical + plasma', 'clinical'),
                 ('clinical + plasma', 'clinical + which assays were run')]
        return variants, pairs, {'all': np.ones(len(frame), bool),
                                 'visit in a month before the scan': frame.aux_lag_months.ge(1).to_numpy()}
    raise KeyError(task)


def run(task, draws):
    frame, meta = load_task(task)
    frame = frame.copy()
    variants, pairs, samples = comparisons(task, frame, meta['feature_sets'])
    rows = []
    for sample, keep in samples.items():
        dev = frame[(frame.split == 'dev') & keep].reset_index(drop=True)
        test = frame[(frame.split == 'test') & keep].reset_index(drop=True)
        y, g = test.y.to_numpy(float), test.group.to_numpy()
        for model in MODELS:
            ranked = {}
            for name, cols in variants.items():
                cat = [c for c in meta.get('categorical', []) if c in cols]
                s = FIT[model](dev[cols], dev.y.to_numpy(), test[cols], cat, seed=0, groups=np.arange(len(dev)))
                ranked[name] = Ranked(s, g)
            point = {p: audit(y, ranked[p[0]], ranked[p[1]], ALPHA) for p in pairs}
            boot = {p: {k: [] for k in KEYS} for p in pairs}
            rng = np.random.default_rng(37)
            done = 0
            while done < draws:
                b = min(50, draws - done)
                w = resampling_weights(len(y), b, rng, None).astype(float)
                for p in pairs:
                    r = audit(y, ranked[p[0]], ranked[p[1]], ALPHA, w)
                    for k in KEYS:
                        boot[p][k].append(np.asarray(r[k], float))
                done += b
            for p in pairs:
                q = point[p]
                row = dict(task=task, sample=sample, model=model, set_new=p[0], set_ref=p[1],
                           predictors_new=len(variants[p[0]]), predictors_ref=len(variants[p[1]]),
                           dev_n=len(dev), dev_cases=int(dev.y.sum()), n=len(y), cases=int(y.sum()),
                           places=float(q['places']), capture_new=float(q['capture_new']),
                           capture_ref=float(q['capture_ref']),
                           yield_new=float(q['capture_new'] * y.sum() / q['places']),
                           yield_ref=float(q['capture_ref'] * y.sum() / q['places']))
                for k in KEYS:
                    v = np.concatenate(boot[p][k])
                    row[k] = float(q[k])
                    row[k + '_lo'], row[k + '_hi'] = np.quantile(v, [0.025, 0.975])
                rows.append(row)
            print(task, sample, model, 'done', flush=True)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    d = pd.concat([run(t, a.draws) for t in ('a4_amyloid', 'habshd_amyloid')], ignore_index=True)
    d.to_csv(RESULTS / 'replacement/added_predictors.csv', index=False)
    show = d[['task', 'sample', 'model', 'set_new', 'set_ref', 'share', 'net', 'capture_diff', 'capture_diff_lo',
              'capture_diff_hi']].copy()
    for c in ('share', 'capture_diff', 'capture_diff_lo', 'capture_diff_hi'):
        show[c] = (100 * show[c]).round(2)
    print(show.to_string(index=False))


if __name__ == '__main__':
    main()
