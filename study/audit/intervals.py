"""Uncertainty of the recurrence, the spline reference and the exchange at full development.

    python -m study.audit.intervals [--draws 2000]

At 20% capacity under the primary rule, for the 10 splits of every task:
  intervals of the share of moves that recur, the share that reverse, their difference and the recurring net cases, from paired
  resamples of the evaluation sample with the units of the main analysis; fitted models fixed
  how much of the recurring moves, and of the moves seen on one half only, is also made at full development
  different methods on the 2 halves with the spline regression as the reference
Writes results/recurrence/intervals.csv, recurrence/full_development.csv and recurrence/different_methods_spline.csv. Aggregates only.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import numpy as np
import pandas as pd

from study.audit.replacement import CLUSTERED, scores
from study.audit.core import Ranked, resampling_weights
from study.models.rows import load as read
from study.models.zoo import load_task
from study.models.fit_halves import SPLITS
from study.audit.recurrence import PRED, recurrence
from study.paths import RESULTS

METHODS = ('boost', 'resnet', 'transformer', 'tabicl')
TASKS = ('nacc_dem', 'nacc_faq', 'a4_amyloid', 'ideas_amyloid', 'habshd_amyloid', 'nhanes_mort', 'support_mort', 'gusto_mort',
         'diab_readmit', 'meps_admit')
ALPHA = 0.20
T = RESULTS


def load(task, methods):
    frame, _ = load_task(task)
    t = frame[frame.split == 'test'].reset_index(drop=True)
    y, g = t.y.to_numpy(float), t.group.to_numpy()
    s = read(PRED.glob(f'{task}.*.part.npz'), t)
    r = {(m, k, h): Ranked(s[f'{m}|{k}|{h}|main'], g) for m in methods for k in range(1, SPLITS + 1) for h in (0, 1)}
    return t, y, g, r


def directed(a1, b1, a2, b2):
    """Length over which both changes raise, or both lower, the probability; and over which they oppose."""
    up = np.clip(np.minimum(b1, b2) - np.maximum(a1, a2), 0, None)
    down = np.clip(np.minimum(a1, a2) - np.maximum(b1, b2), 0, None)
    opp = np.clip(np.minimum(b1, a2) - np.maximum(a1, b2), 0, None) + np.clip(np.minimum(a1, b2) - np.maximum(b1, a2), 0, None)
    return up, down, opp


def intervals(job):
    task, method, draws = job
    t, y, g, r = load(task, ('logistic', method))
    cluster = t.cluster.to_numpy() if task in CLUSTERED else None
    stratum = t.stratum.to_numpy() if CLUSTERED.get(task) else None
    rng = np.random.default_rng(37)
    store, done = [], 0
    while done < draws + 1:
        w = np.ones((1, len(y))) if done == 0 else resampling_weights(len(y), min(50, draws + 1 - done), rng, cluster, stratum).astype(float)
        done += len(w)
        total = np.zeros((5, len(w)))
        for k in range(1, SPLITS + 1):
            a1, b1, a2, b2 = (r[m, k, h].invite(ALPHA, w) for h in (0, 1) for m in ('logistic', method))
            up, down, opp = directed(a1, b1, a2, b2)
            total += np.stack([(w * (up + down)).sum(-1) / 2, (w * opp).sum(-1) / 2, (w * (np.abs(b1 - a1) + np.abs(b2 - a2))).sum(-1) / 4,
                               (w * y * up).sum(-1), (w * y * down).sum(-1)])
        places = ALPHA * w.sum(-1) * SPLITS
        same, opposite, moved, gain, loss = total
        store.append(np.stack([100 * same / moved, 100 * opposite / moved, 100 * (same - opposite) / moved, 1000 * (gain - loss) / places]))
    z = np.concatenate(store, 1)
    row = dict(task=task, model=method, draws=draws)
    for name, v in zip(('same_share', 'opposite_share', 'difference', 'net_per1000'), z):
        lo, hi = np.quantile(v[1:], [0.025, 0.975])
        row.update({name: v[0], name + '_lo': lo, name + '_hi': hi})
    return row


def full(task):
    """The moves of the halves against the move of the 2 models developed on everybody."""
    t, y, g, r = load(task, ('logistic', *METHODS))
    s = scores(task)
    f = {m: Ranked(s[f'full|{m}|0'], g).invite(ALPHA) for m in ('logistic', *METHODS)}
    overlap3 = lambda lo, hi: np.clip(np.minimum.reduce(hi) - np.maximum.reduce(lo), 0, None).sum()
    rows = []
    for m in METHODS:
        A, B = f['logistic'], f[m]
        tot = dict.fromkeys(('same', 'same_full', 'moved', 'moved_full', 'opp', 'opp_full'), 0.0)
        for k in range(1, SPLITS + 1):
            a1, b1, a2, b2 = (r[x, k, h].invite(ALPHA) for h in (0, 1) for x in ('logistic', m))
            up, down, opp = directed(a1, b1, a2, b2)
            tot['same'] += (up + down).sum()
            tot['same_full'] += overlap3((a1, a2, A), (b1, b2, B)) + overlap3((b1, b2, B), (a1, a2, A))
            tot['opp'] += opp.sum()
            # an opposite pair counts once on each half; the part that agrees with the full move, in either direction
            tot['opp_full'] += sum(overlap3((p, q, A), (P, Q, B)) + overlap3((p, q, B), (P, Q, A)) for p, P, q, Q in ((a1, b1, b2, a2), (b1, a1, a2, b2)))
            for a, b in ((a1, b1), (a2, b2)):
                tot['moved'] += np.abs(b - a).sum()
                u, d, _ = directed(a, b, A, B)
                tot['moved_full'] += (u + d).sum()
        only = tot['moved'] - 2 * tot['same'] - 2 * tot['opp']
        only_full = tot['moved_full'] - 2 * tot['same_full'] - tot['opp_full']
        exchange = np.abs(B - A).sum()
        rows.append(dict(task=task, model=m, recurring_also_full=100 * tot['same_full'] / tot['same'], one_half_also_full=100 * only_full / only,
                         full_that_is_recurring=100 * tot['same_full'] / SPLITS / exchange, full_moved=100 * exchange / (2 * ALPHA * len(y)),
                         half_moved=100 * tot['moved'] / (4 * SPLITS * ALPHA * len(y))))
    return rows


def spline(task):
    t, y, g, r = load(task, ('logistic_rcs', *METHODS))
    u = {k: v.invite(ALPHA) for k, v in r.items()}
    rows = []
    for m, n in [*combinations(METHODS, 2), *((m, m) for m in METHODS)]:
        d = pd.DataFrame([recurrence(y, u['logistic_rcs', k, 0], u[p, k, 0], u['logistic_rcs', k, 1], u[q, k, 1], ALPHA)
                          for k in range(1, SPLITS + 1) for p, q in ({(m, n), (n, m)})])
        rows.append(dict(task=task, first=m, second=n, change=d.change.mean(), same_share=d.same.sum() / d.change.sum(),
                         opposite_share=d.opposite.sum() / d.change.sum()))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--draws', type=int, default=2000)
    p.add_argument('--no-intervals', action='store_true')
    a = p.parse_args()
    size = {'meps_admit': 0, 'diab_readmit': 1, 'nhanes_mort': 2, 'gusto_mort': 3}
    with ProcessPoolExecutor(30) as ex:
        ci = ex.map(intervals, [(t, m, a.draws) for t in sorted(TASKS, key=lambda t: size.get(t, 9)) for m in METHODS]) if not a.no_intervals else None
        fu, sp = ex.map(full, TASKS), ex.map(spline, TASKS)
        fu, sp = pd.DataFrame(sum(fu, [])), pd.DataFrame(sum(sp, []))
        fu.to_csv(T / 'recurrence/full_development.csv', index=False)
        sp.to_csv(T / 'recurrence/different_methods_spline.csv', index=False)
        pd.set_option('display.width', 250)
        print(fu.round(1).to_string(index=False)); print(fu.drop(columns=['task', 'model']).median().round(1).to_string())
        for name, q in (('different', sp[sp['first'] != sp.second]), ('own', sp[sp['first'] == sp.second])):
            print(name, len(q), q[['same_share', 'opposite_share']].median().round(3).to_dict(), 'excess', round((q.same_share - q.opposite_share).median(), 3),
                  'same > opposite in', int((q.same_share > q.opposite_share).sum()))
        if ci is None:
            return
        ci = pd.DataFrame(list(ci)).set_index(['task', 'model']).loc[[(t, m) for t in TASKS for m in METHODS]].reset_index()
    ci.to_csv(T / 'recurrence/intervals.csv', index=False)
    old = pd.read_csv(T / 'recurrence/recurrence.csv')
    old = old[np.isclose(old.alpha, ALPHA)].set_index(['task', 'model'])
    gap = max(abs(q.same_share - 100 * old.loc[(q.task, q.model), 'same_share']) for q in ci.itertuples())
    print('largest gap from the stored share of moves that recur', gap); assert gap < 1e-8
    print(ci.drop(columns='draws').round(1).to_string(index=False))
    print('difference above 0:', int((ci.difference_lo > 0).sum()), 'net above 0:', int((ci.net_per1000_lo > 0).sum()), 'net below 0:', int((ci.net_per1000_hi < 0).sum()))


if __name__ == '__main__':
    main()
