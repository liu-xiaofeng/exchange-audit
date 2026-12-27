"""MEPS: moves that recur between models developed in 2 separate periods. Aggregate outputs only.

    python -m study.meps.periods [--draws 2000]

Every method is developed on panels 13 to 16 and on panels 18 to 21 (and with panel 17 added to either period), and logistic
regression also with the target as the training outcome (study/meps/refit.py --what era). The change from one list to another
is compared between the periods among the same people of panels 22 and 23 and of Panel 24, at 20% capacity.
Intervals: 2,000 paired resamples of sampling units, fitted models fixed. Rates per 1,000 places are formed within each
resample, whose number of people varies.
Writes results/meps/periods.csv. The alternative cuts are used for the changes of method only.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):        # 1 process per sample and pair of periods
    os.environ.setdefault(v, '1')
import numpy as np
import pandas as pd

from study.audit.core import Ranked, resampling_weights
from study.meps.refit import stored
from study.meps.training_outcome import METHODS, SAMPLES, sample
from study.models.zoo import load_task
from study.paths import DATA, RESULTS

P = DATA
ALPHA = 0.20
CUTS = (('13-16', '18-21'), ('13-17', '18-21'), ('13-16', '17-21'))
LISTS = (*(('any', m) for m in ('logistic', *METHODS)), ('other', 'logistic'))
CHANGES = {**{f'any|logistic -> any|{m}': (('any', 'logistic'), ('any', m)) for m in METHODS},
           'any|logistic -> other|logistic': (('any', 'logistic'), ('other', 'logistic'))}
MEAN = 'any|logistic -> any|mean of 4'


def quantities(a1, b1, a2, b2, w, y):
    """Shared changes of 2 periods (a: old list, b: new list). y has the columns any, target, birth."""
    u, v = b1 - a1, b2 - a2
    shared = np.clip(np.minimum(np.maximum(a1, b1), np.maximum(a2, b2)) - np.maximum(np.minimum(a1, b1), np.minimum(a2, b2)), 0, None)
    up, down, opp = (shared * k for k in ((u > 0) & (v > 0), (u < 0) & (v < 0), u * v < 0))
    total = (w * (np.abs(u) + np.abs(v))).sum(-1)
    # as in the split-sample comparison: shared length over the mean length moved in the 2 periods
    out = {'same_share': 200 * (w * (up + down)).sum(-1) / total, 'opposite_share': 200 * (w * opp).sum(-1) / total,
           'moved': total / 4, 'gain_weight': (w * up).sum(-1), 'loss_weight': (w * down).sum(-1)}
    out['same_minus_opposite'] = out['same_share'] - out['opposite_share']
    for j, k in enumerate(('any', 'target', 'birth')):
        out[f'net_{k}'] = (w * up) @ y[:, j] - (w * down) @ y[:, j]
        out[f'net_{k}_per1000'] = 1000 * out[f'net_{k}'] / (ALPHA * w.sum(-1))
    return out


def run(job):
    name, cut, draws = job
    y, names, cluster, _ = sample(name, 'stored')
    y = y[:, [names.index(k) for k in ('any', 'target', 'birth')]]
    test = int((load_task('meps_admit')[0].split == 'test').sum())
    part = slice(0, test) if name == SAMPLES[0] else slice(test, None)
    q = stored('era')
    r = {(c, tg, m): Ranked(q[f'{c}|{tg}|{m}'][part], np.zeros(len(y), int)) for c in cut for tg, m in LISTS}
    rng = np.random.default_rng(37)
    draw = {}
    weights = [np.ones((1, len(y)))]
    done = 0
    while done < draws or weights:
        w = weights.pop() if weights else resampling_weights(len(y), min(50, draws - done), rng, cluster).astype(float)
        if len(w) > 1:
            done += len(w)
        inv = {k: v.invite(ALPHA, w) for k, v in r.items()}
        for c, (a, b) in CHANGES.items():
            for k, v in quantities(inv[(cut[0], *a)], inv[(cut[0], *b)], inv[(cut[1], *a)], inv[(cut[1], *b)], w, y).items():
                draw.setdefault((c, k), []).append(v)
        for k in ('same_share', 'opposite_share', *(f'net_{y_}{e}' for y_ in ('any', 'target', 'birth') for e in ('', '_per1000'))):
            draw.setdefault((MEAN, k), []).append(np.mean([draw[f'any|logistic -> any|{m}', k][-1] for m in METHODS], axis=0))
    rows = {}
    for (c, k), v in draw.items():
        v = np.concatenate(v)
        lo, hi = np.quantile(v[1:], [0.025, 0.975])
        rows.setdefault(c, dict(sample=name, first=cut[0], second=cut[1], change=c)).update({k: v[0], k + '_lo': lo, k + '_hi': hi})
    return [r for r in rows.values() if cut == CUTS[0] or r['change'] in list(CHANGES)[:len(METHODS)]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--draws', type=int, default=2000)
    p.add_argument('--main-only', action='store_true', help='the 2 separate periods only')
    a = p.parse_args()
    with ProcessPoolExecutor(6) as ex:
        d = pd.DataFrame(sum(ex.map(run, [(s, c, a.draws) for s in SAMPLES for c in (CUTS[:1] if a.main_only else CUTS)]), []))
    d.to_csv(RESULTS / 'meps/periods.csv', index=False)
    pd.set_option('display.width', 250)
    print(d[['sample', 'first', 'second', 'change', 'moved', 'same_share', 'same_share_lo', 'same_share_hi', 'opposite_share', 'gain_weight', 'loss_weight',
             'net_any', 'net_birth', 'net_birth_lo', 'net_birth_hi', 'net_target', 'net_target_lo', 'net_target_hi']].round(1).to_string(index=False))


if __name__ == '__main__':
    main()
