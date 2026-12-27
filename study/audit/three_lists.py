"""Counts that are enough for the recurring cases, and the two parts of the count.

    python -m study.audit.three_lists [--workers 12]

1. The recurring net cases follow from the cases on 2 pairs and on the 4 triples of the lists of a split (for fractional places
   the smallest invitation probability of the lists is summed over the cases; describe.py writes these counts for 2 tasks), and with the
   cases on all 4 lists the cases gained twice and those lost twice. A table of the 16 patterns by lengths of thresholds gives them, too.
2. Both ends of the ranges of pairs_of_lists.py are reached with the outcome of every person unchanged: within a
   stratum the patterns are given to other people with the same outcome. The 6 tables of the pairs (and, in the narrower
   version, the number of people with each pattern) stay the same in every split.
3. The tables of 3 lists do not in general show how many cases are gained twice and how many are lost twice. With all of them
   fixed, the cases can only change by the same number in every pattern with an even number of lists (gained twice and lost
   twice are 2 of these) and by its negative in every pattern with an odd number. The largest changes in both directions that
   leave no number below 0 are found for every stratum and added up, once with the number of people with each pattern fixed
   and once without. People with a fractional place keep their contribution.
4. The recurring net cases have 2 parts: the difference in case rate between the places gained and lost twice, times the mean
   number of places on the 2 sides, and the difference in the number of places, times the mean case rate.
At 20% capacity, 40 comparisons, 10 splits. Writes results/recurrence/three_lists.csv, and
three_lists_splits.csv with the numbers of cases of point 3 in every split. Aggregate outputs only.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint

from study.audit.intervals import ALPHA, METHODS, SPLITS, T, TASKS, directed, load
from study.audit.pairs_of_lists import NET, PATTERNS, SEEN, solve

EVEN = PATTERNS.sum(1) % 2 == 0
GAIN_LOSS = np.stack([NET == 1, NET == -1], axis=1).astype(float)


def least(*lists):
    return np.minimum.reduce(lists)


def by_threshold(u):
    """Length of the thresholds between 0 and 1 at which each person has each of the 16 patterns (the lists above the threshold)."""
    ends = np.sort(np.vstack([np.zeros(u.shape[1]), u, np.ones(u.shape[1])]), axis=0)
    out = np.zeros((u.shape[1], 16))
    for low, high in zip(ends[:-1], ends[1:]):
        code = (u > (low + high) / 2).T @ np.array([8, 4, 2, 1])
        np.add.at(out, (np.arange(len(code)), code), high - low)
    return out


def reassign(case, code, g, whole, sign, sizes):
    """New patterns for the people with whole invitations. Outcomes, strata and all tables of pairs stay as they are."""
    new = code.copy()
    for s in np.unique(g[whole]):
        m = (g == s) & whole
        c, o = np.flatnonzero(m & case), np.flatnonzero(m & ~case)
        have, others = np.bincount(code[c], minlength=16), np.bincount(code[o], minlength=16)
        if not len(c):
            continue
        top = have + others if sizes else np.full(16, len(c))
        x = solve(sign * NET, Bounds(0, top), LinearConstraint(SEEN, SEEN @ have, SEEN @ have))
        z = have + others - x if sizes else others
        new[c], new[o] = np.repeat(np.arange(16), x), np.repeat(np.arange(16), z)
        for rows, before in ((c, have), (o, others)):
            assert np.array_equal(SEEN @ np.bincount(new[rows], minlength=16), SEEN @ before)
        assert not sizes or np.array_equal(np.bincount(new[m], minlength=16), have + others)
    return new


def together(cases, others, sizes):
    """By how many the cases gained twice and lost twice can both be fewer, or more, when no table of 3 lists changes."""
    low, high = cases[EVEN].min(), cases[~EVEN].min()
    return (min(low, others[~EVEN].min()), min(high, others[EVEN].min())) if sizes else (low, high)


def one(job):
    task, method, k = job
    _, y, g, r = load(task, ('logistic', method))
    a1, b1, a2, b2 = u = np.stack([r[m, k, h].invite(ALPHA) for h in (0, 1) for m in ('logistic', method)])
    case, q = y == 1, 1000 / (ALPHA * len(y))
    up, down, _ = directed(*u)
    all4 = least(a1, b1, a2, b2)
    gained, lost = least(b1, b2) - least(b1, b2, a1) - least(b1, b2, a2) + all4, least(a1, a2) - least(a1, a2, b1) - least(a1, a2, b2) + all4
    error = max(np.abs(gained - up).max(), np.abs(lost - down).max(), np.abs(by_threshold(u) @ GAIN_LOSS - np.stack([up, down], 1)).max())
    row = dict(task=task, model=method, split=k, error=float(error), net=q * ((up - down) @ y),
               net_all=q * ((b1 - a1 + b2 - a2) @ y) / 2, gained=q * (up @ y), lost=q * (down @ y), places_gained=q * up.sum(), places_lost=q * down.sum(),
               cases_gained=up @ y, cases_lost=down @ y)
    v = np.where(np.abs(u - np.rint(u)) < 1e-9, np.rint(u), u)
    whole = (v == np.rint(v)).all(0)
    code = np.rint(v).astype(int).T @ np.array([8, 4, 2, 1])
    rest = ((up - down) * ~whole) @ y
    for name, sign, sizes in (('low', 1, True), ('high', -1, True), ('low_free', 1, False), ('high_free', -1, False)):
        p = PATTERNS[reassign(case, code, g, whole, sign, sizes)].T.astype(float)
        a, b, _ = directed(*p)
        row[name] = q * (rest + ((a - b) * whole) @ y)
    for name, sizes in (('', True), ('_free', False)):
        d = np.sum([together(np.bincount(code[whole & case & (g == s)], minlength=16), np.bincount(code[whole & ~case & (g == s)], minlength=16), sizes)
                    for s in np.unique(g[whole])], 0)
        row |= {'fewer' + name: q * d[0], 'more' + name: q * d[1], 'open_splits' + name: int(d.sum() > 0)}
        row |= {'cases_fewer' + name: d[0], 'cases_more' + name: d[1]}
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=12)
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        z = pd.DataFrame(ex.map(one, [(t, m, k) for t in TASKS for m in METHODS for k in range(1, SPLITS + 1)]))
    people = [c for c in z if c.startswith('cases_')]
    z[['task', 'model', 'split', *people]].to_csv(T / 'recurrence/three_lists_splits.csv', index=False)
    d = z.drop(columns=people).groupby(['task', 'model'], sort=False).mean().reset_index().drop(columns=['split', 'error'])
    for c in ('open_splits', 'open_splits_free'):
        d[c] = (SPLITS * d[c]).round().astype(int)
    old = pd.read_csv(T / 'recurrence/pairs_of_lists.csv')
    for c in ('net', 'low', 'high', 'low_free', 'high_free'):
        np.testing.assert_allclose(d[c], old[c], atol=1e-8)
    rate = d.gained / d.places_gained, d.lost / d.places_lost
    d['rate_gained'], d['rate_lost'] = 100 * rate[0], 100 * rate[1]
    d['from_rates'] = (d.places_gained + d.places_lost) / 2 * (rate[0] - rate[1])
    d['from_places'] = (d.places_gained - d.places_lost) * (rate[0] + rate[1]) / 2
    np.testing.assert_allclose(d.from_rates + d.from_places, d.net, atol=1e-8)
    d['against_rates'], d['against_all'] = (d.net * d.from_rates < 0).astype(int), (d.net * d.net_all < 0).astype(int)
    d.to_csv(T / 'recurrence/three_lists.csv', index=False)
    print('largest error of the 7 counts and of the table of patterns', z.error.max(), '| ranges reached with fixed outcomes in', len(z), 'splits')
    print(d[['against_rates', 'against_all', 'open_splits', 'open_splits_free']].sum().to_dict(),
          '| comparisons', int((d.open_splits > 0).sum()), int((d.open_splits_free > 0).sum()))
    print(d[(d.model == 'tabicl') & d.task.isin(['nacc_dem', 'meps_admit'])].round(2).T.to_string())


if __name__ == '__main__':
    main()
