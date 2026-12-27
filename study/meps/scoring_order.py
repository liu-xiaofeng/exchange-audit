"""MEPS: effect of the order in which TabICLv2 scores people on the moves that recur.

    python -m study.meps.scoring_order --fit --device cuda:0 [--part 0 2]
    python -m study.meps.scoring_order

The 20 fits of TabICLv2 on halves of the development participants are repeated with the same rows, seeds and settings, in
the original order and in 2 random orders of the evaluation participants (scored in batches of 4,096). Reported: the share
of places that differ, the number of fits whose list differs from the stored one, and the recurring net cases per 1,000 places
with their childbirth part.
Scores go to <data>/scores_order. Writes results/meps/scoring_order.csv. Aggregate outputs only.
"""
import argparse
import os
import time

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '4')
import numpy as np
import pandas as pd

from study.audit.core import Ranked
from study.audit.intervals import directed, load
from study.meps.sensitivity import SAMPLES, people
from study.models.fit_halves import SPLITS, halves
from study.models.rows import bind, check
from study.models.zoo import FIT, load_task
from study.paths import DATA, RESULTS

ALPHA, T, FOLD = 0.20, RESULTS, DATA / 'scores_order'
ORDERS = {'original order': None, 'random order 1': 51, 'random order 2': 52}


def fit(device, part, parts):
    frame, meta = load_task('meps_admit')
    cols = meta['feature_sets']['full']
    cat = [c for c in meta.get('categorical', []) if c in cols]
    dev, test = (frame[frame.split == s].reset_index(drop=True) for s in ('dev', 'test'))
    y = dev.y.to_numpy()
    FOLD.mkdir(parents=True, exist_ok=True)
    for i, (k, h) in enumerate((k, h) for k in range(1, SPLITS + 1) for h in (0, 1)):
        out = FOLD / f'{k}.{h}.npz'
        if i % parts != part:
            continue
        bind(out, dev, test, predictors=cols, categorical=cat)
        if out.exists():
            continue
        rows, t0, s = halves(y, k)[h], time.time(), {}
        for name, seed in ORDERS.items():
            order = np.arange(len(test)) if seed is None else np.random.default_rng(seed).permutation(len(test))
            v = FIT['tabicl'](dev.loc[rows, cols].reset_index(drop=True), y[rows], test.loc[order, cols].reset_index(drop=True), cat,
                              seed=10 * k + h, device=device, groups=None, split_seed=380000 + 10 * k + h)
            s[name] = np.empty(len(test), np.float32)
            s[name][order] = v
        assert all(np.isfinite(v).all() for v in s.values())
        np.savez(out, **s)
        print(k, h, f'{time.time() - t0:.0f}s', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fit', action='store_true')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--part', nargs=2, type=int, default=(0, 1))
    a = p.parse_args()
    if a.fit:
        return fit(a.device, *a.part)
    t, y, g, r = load('meps_admit', ('logistic', 'tabicl'))
    check(FOLD.glob('*.npz'), t)
    s = people(SAMPLES[0])
    Y = np.stack([s['birth'], s['target']], 1).astype(float)
    assert np.array_equal(Y.sum(1), y)
    q, places, rows = 1000 / (ALPHA * len(y)), ALPHA * len(y), []
    for k in range(1, SPLITS + 1):
        old = [r['logistic', k, h].invite(ALPHA) for h in (0, 1)]
        new = {'stored': [r['tabicl', k, h].invite(ALPHA) for h in (0, 1)]}
        z = [np.load(FOLD / f'{k}.{h}.npz') for h in (0, 1)]
        new |= {n: [Ranked(v[n], g).invite(ALPHA) for v in z] for n in ORDERS}
        for n, u in new.items():
            up, down, _ = directed(old[0], u[0], old[1], u[1])
            birth, target = q * (up - down) @ Y
            apart = [[100 * np.abs(u[h] - new[ref][h]).sum() / (2 * places) for h in (0, 1)] for ref in ('stored', 'original order')]
            rows.append(dict(split=k, order=n, net=birth + target, birth_net=birth, from_stored=np.mean(apart[0]), from_original=np.mean(apart[1]),
                             from_stored_max=max(apart[0]), from_original_max=max(apart[1]),
                             fits_from_stored=sum(v > 1e-9 for v in apart[0])))
    d = pd.DataFrame(rows)
    o = d.groupby('order', sort=False).agg({'net': 'mean', 'birth_net': 'mean', 'from_stored': 'mean', 'from_original': 'mean',
                                            'from_stored_max': 'max', 'from_original_max': 'max', 'fits_from_stored': 'sum'}).reset_index()
    old = pd.read_csv(T / 'recurrence/intervals.csv').set_index(['task', 'model']).loc[('meps_admit', 'tabicl')]
    assert abs(o.net[0] - old.net_per1000) < 1e-8
    o.to_csv(T / 'meps/scoring_order.csv', index=False)
    print(o.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
