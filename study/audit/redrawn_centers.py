"""The NACC tasks with a redrawn development sample.

    python -m study.audit.redrawn_centers --fit --device cuda:0 --worker 0 --workers 12 [--task nacc_faq] [--draws 400]
    python -m study.audit.redrawn_centers

All other intervals of the paper hold the fitted models fixed. Here the development centers are drawn with replacement,
the distinct participants of a draw are divided into 2 halves with equal numbers of events, and logistic regression and
the other methods are fitted to each half: all 4 for dementia at 5 years, and TabICLv2 for functional impairment, the
comparison with the smallest difference between the 2 shares. All copies of a participant stay on 1 half and on 1 side of the split for
early stopping. The 4 lists are formed among the evaluation participants, unchanged and in 1 resample of their centers
per draw. Scores go to <data>/scores_redrawn and scores_redrawn_faq, aggregates to results/recurrence/redrawn_centers.csv.
"""
import argparse
import os
import time

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '2')
import numpy as np
import pandas as pd

from study.audit.core import Ranked, resampling_weights
from study.audit.intervals import directed
from study.models.rows import bind, load
from study.models.zoo import FIT, load_task
from study.paths import DATA, RESULTS

ALPHA = 0.20
METHODS = {'nacc_dem': ('boost', 'resnet', 'transformer', 'tabicl'), 'nacc_faq': ('tabicl',)}
PRED = {'nacc_dem': DATA / 'scores_redrawn', 'nacc_faq': DATA / 'scores_redrawn_faq'}


def draw(y, center, i):
    """Rows of the 2 halves in draw i: centers with replacement, distinct participants divided at random within outcome."""
    rng = np.random.default_rng(4100 + i)
    ids, code = np.unique(center, return_inverse=True)
    times = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)))[code]
    side = np.full(len(y), -1)
    for value in (0, 1):
        rows = rng.permutation(np.flatnonzero((y == value) & (times > 0)))
        side[rows] = np.arange(len(rows)) >= len(rows) // 2
    return [np.repeat(np.flatnonzero(side == h), times[side == h]) for h in (0, 1)]


def fit(a, task):
    frame, meta = load_task(task)
    cols = meta['feature_sets']['full']
    cat = [c for c in meta.get('categorical', []) if c in cols]
    dev = frame[frame.split == 'dev'].reset_index(drop=True)
    test = frame[frame.split == 'test'].reset_index(drop=True)
    y, center = dev.y.to_numpy(), dev.cluster.to_numpy()
    PRED[task].mkdir(parents=True, exist_ok=True)
    out = PRED[task] / f'part{a.worker:02d}of{a.workers:02d}.npz'
    bind(out, dev, test, predictors=cols, categorical=cat)
    store = dict(np.load(out)) if out.exists() else {}
    for i in range(1, a.draws + 1):
        if i % a.workers != a.worker:
            continue
        t0, before = time.time(), len(store)
        for h, rows in enumerate(draw(y, center, i)):
            x = dev.loc[rows, cols].reset_index(drop=True)
            for m in ('logistic', *METHODS[task]):
                key = f'{m}|{i}|{h}'
                if key not in store:
                    s = FIT[m](x, y[rows], test[cols], cat, seed=10 * i + h, device=a.device, groups=rows, split_seed=410000 + 10 * i + h)
                    assert np.isfinite(s).all()
                    store[key] = s.astype(np.float32)
        if len(store) > before:
            np.savez(out, **store)
            print('draw', i, f'{time.time() - t0:.0f}s', flush=True)


def audit(a, task):
    methods = METHODS[task]
    frame, _ = load_task(task)
    t = frame[frame.split == 'test'].reset_index(drop=True)
    y, g, center = t.y.to_numpy(float), t.group.to_numpy(), t.cluster.to_numpy()
    s = load(PRED[task].glob('part*.npz'), t)
    draws = sorted({int(k.split('|')[1]) for k in s})
    assert draws == list(range(1, a.draws + 1)) and len(s) == 2 * (1 + len(methods)) * a.draws
    rows = []
    for i in draws:
        r = {(m, h): Ranked(s[f'{m}|{i}|{h}'], g) for m in ('logistic', *methods) for h in (0, 1)}
        w = np.stack([np.ones(len(y)), resampling_weights(len(y), 1, np.random.default_rng(4600 + i), center)[0].astype(float)])
        u = {k: v.invite(ALPHA, w) for k, v in r.items()}
        places = ALPHA * w.sum(-1)
        for m in methods:
            a1, b1, a2, b2 = u['logistic', 0], u[m, 0], u['logistic', 1], u[m, 1]
            up, down, opp = directed(a1, b1, a2, b2)
            moved = (w * (np.abs(b1 - a1) + np.abs(b2 - a2))).sum(-1) / 4
            same, opposite = (w * (up + down)).sum(-1) / 2, (w * opp).sum(-1) / 2
            net, half = (w * y * (up - down)).sum(-1), (w * y * (b1 - a1 + b2 - a2)).sum(-1) / 2
            for j, name in enumerate(('unchanged', 'redrawn')):
                rows.append(dict(draw=i, evaluation=name, model=m, moved=100 * moved[j] / places[j], same_share=100 * same[j] / moved[j],
                                 opposite_share=100 * opposite[j] / moved[j], excess_places=100 * (same[j] - opposite[j]) / places[j],
                                 net_recurring=1000 * net[j] / places[j], net_per1000=1000 * half[j] / places[j]))
    d = pd.DataFrame(rows)
    d['difference'] = d.same_share - d.opposite_share
    out = []
    for (m, e), x in d.groupby(['model', 'evaluation'], sort=False):
        r = dict(task=task, model=m, evaluation=e, draws=len(x), same_larger=int((x.difference > 1e-9).sum()), more_cases=int((x.net_recurring > 1e-9).sum()))
        for k in ('moved', 'same_share', 'opposite_share', 'difference', 'excess_places', 'net_recurring', 'net_per1000'):
            r.update({k: x[k].median(), k + '_lo': x[k].quantile(0.025), k + '_hi': x[k].quantile(0.975)})
        out.append(r)
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fit', action='store_true')
    p.add_argument('--task', choices=list(METHODS), help='default: both')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--draws', type=int, default=400)
    a = p.parse_args()
    tasks = [a.task] if a.task else list(METHODS)
    if a.fit:
        for task in tasks:
            fit(a, task)
        return
    out = pd.concat([audit(a, task) for task in METHODS], ignore_index=True)
    out.to_csv(RESULTS / 'recurrence/redrawn_centers.csv', index=False)
    pd.set_option('display.width', 250)
    print(out.round(2).T.to_string())


if __name__ == '__main__':
    main()
