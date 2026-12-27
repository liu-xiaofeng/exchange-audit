"""MEPS: training on the target against a change of method, by capacity. Aggregate outputs only.

    python -m study.meps.training_outcome [--draws 2000]

All lists of one sample and capacity are formed on the same resamples of sampling units (fitted models fixed) and the
cases reached are stored for every outcome, so that every contrast below is paired. At 20% capacity the contrasts are
repeated for models without total expenditure. Writes results/meps/training_outcome.csv.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):        # 1 process per sample and capacity
    os.environ.setdefault(v, '1')
import numpy as np
import pandas as pd

from study.audit.replacement import scores
from study.audit.core import Ranked, resampling_weights
from study.meps.refit import both_outcomes, stored
from study.models.rows import load
from study.paths import DATA, RESULTS

P = DATA
T = RESULTS
TASK = {'any': 'meps_admit', 'other': 'meps_other'}
METHODS = ('boost', 'resnet', 'transformer', 'tabicl')
REFERENCES = ('logistic', 'logistic_rcs')
MODELS = (*REFERENCES, *METHODS)
SAMPLES = ('panels 22 and 23', 'panel 24')
ALPHAS = (0.05, 0.10, 0.20, 0.30)


def sample(name, source):
    """Outcome matrix, its column names, sampling units and scores of one evaluation sample."""
    frame = both_outcomes()
    test = frame[frame.split == 'test'].reset_index(drop=True)
    new = pd.read_pickle(P / 'tasks' / 'meps_p24.pkl')
    z = np.load(P / 'aux' / 'meps_defs.npz')
    first = name == SAMPLES[0]
    t, y = (test, z['old']) if first else (new, z['p24'])
    names = [str(k) for k in z['names']]
    women = t.x_female.to_numpy(float)
    target = y[:, names.index('target')].astype(float)
    y = np.column_stack([y.astype(float), target * women, target * (1 - women)])
    names += ['women_target', 'men_target']
    if source == 'stored':
        if first:
            s = {}
            for tg, task in TASK.items():
                old = scores(task)
                s.update({(tg, m): old[f'full|{m}|0'] for m in MODELS})
        else:
            q = load([P / 'scores_panel24' / 'meps_p24.npz'], new)
            s = {(tg, m): q[f'{tg}|{m}'] for tg in TASK for m in MODELS}
    else:
        q = stored(source)
        part = slice(0, len(test)) if first else slice(len(test), None)
        s = {(tg, m): q[f'13-21|{tg}|{m}'][part] for tg in TASK for m in MODELS}
    assert all(len(v) == len(t) for v in s.values()) and np.array_equal(y[:, names.index('any')], t.y)
    return y, names, t.cluster.to_numpy(), s


def run(job):
    """Cases reached: point (list, outcome) and draws (list, draw, outcome), with the case totals."""
    name, source, alpha, draws = job
    y, names, cluster, s = sample(name, source)
    keys = list(s)
    r = {k: Ranked(v, np.zeros(len(y), int)) for k, v in s.items()}
    inv = {k: v.invite(alpha) for k, v in r.items()}
    point = np.stack([inv[k] @ y for k in keys])
    reach, total = [], []
    rng = np.random.default_rng(37)
    done = 0
    while done < draws:
        b = min(50, draws - done)
        w = resampling_weights(len(y), b, rng, cluster).astype(float)
        reach.append(np.stack([(w * r[k].invite(alpha, w)) @ y for k in keys]))
        total.append(w @ y)
        done += b
    return job, keys, names, len(y), point, y.sum(0), np.concatenate(reach, 1), np.concatenate(total, 0)


class Store:
    def __init__(self, out):
        (self.sample, self.source, self.alpha, _), self.keys, self.names, self.n, self.p, self.c, self.r, self.t = out

    def capture(self, key, outcome):
        """Point and draws of the share of cases of one outcome reached by one list."""
        i, j = self.keys.index(key), self.names.index(outcome)
        return np.r_[self.p[i, j] / self.c[j], self.r[i, :, j] / self.t[:, j]]

    def reached(self, key, outcome):
        i, j = self.keys.index(key), self.names.index(outcome)
        return np.r_[self.p[i, j], self.r[i, :, j]]


def summary(v, scale=1.0, tag=''):
    lo, hi = np.quantile(v[1:], [0.025, 0.975])
    return {f'{tag}estimate': scale * v[0], f'{tag}lo': scale * lo, f'{tag}hi': scale * hi}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--draws', type=int, default=2000)
    p.add_argument('--without-refits', action='store_true')
    a = p.parse_args()
    jobs = [(s, 'stored', al, a.draws) for s in SAMPLES for al in ALPHAS]
    if not a.without_refits:
        jobs += [(s, 'noexp', 0.20, a.draws) for s in SAMPLES]
    with ProcessPoolExecutor(10) as ex:
        st = [Store(o) for o in ex.map(run, jobs)]
    contrast = []
    for q in st:
        tag = dict(sample=q.sample, models='as analyzed' if q.source == 'stored' else 'without total expenditure', alpha=q.alpha)
        cap = lambda tg, m: q.capture((tg, m), 'target')
        gain = {m: cap('other', m) - cap('any', m) for m in MODELS}                  # training on the target
        for m in MODELS if q.source == 'stored' and q.alpha == 0.20 else REFERENCES:
            contrast.append(dict(**tag, contrast='training on the target', model=m, **summary(gain[m], 100)))
        for ref in REFERENCES:
            change = np.mean([cap('any', m) - cap('any', ref) for m in METHODS], axis=0)
            again = np.mean([cap('other', m) - cap('other', ref) for m in METHODS], axis=0)
            for name, v in ((f'change of method, any stay, from {ref}', change), (f'change of method, target, from {ref}', again),
                            (f'training on the target minus change of method, from {ref}', gain[ref] - change)):
                contrast.append(dict(**tag, contrast=name, model='mean of 4', **summary(v, 100)))
    contrast = pd.DataFrame(contrast)
    contrast.to_csv(T / 'meps/training_outcome.csv', index=False)
    pd.set_option('display.width', 250)
    show = contrast[(contrast.models == 'as analyzed') & (contrast.contrast == 'training on the target minus change of method, from logistic')]
    print(show.drop(columns=['models', 'contrast']).round(2).to_string(index=False))
    print(contrast[(contrast.alpha == .2) & (contrast.contrast == 'training on the target')].drop(columns='contrast').round(2).to_string(index=False))


if __name__ == '__main__':
    main()
