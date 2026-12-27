"""Limits that 2 lists at a time set for the cases of the recurring moves.

    python -m study.audit.pairs_of_lists [--workers 12]

A person has 1 of 16 patterns on the 4 lists of a split (current and new model on half 1, on half 2). The recurring net
cases are the cases with the pattern 0101 (a place gained twice) minus those with 1010 (lost twice). Held fixed, in every
stratum and split: for each of the 6 pairs of lists the numbers of cases, and of people without the event, that are on both,
on either one and on neither; and the number of people with each pattern. People with a fractional invitation keep their own
contribution. The smallest and the largest recurring net cases that agree with these numbers come from an integer program.
Its ranges are checked with a second formulation, in the 5 directions that no pair of lists sees.
The same is done with finer tables, kept in every stratum by sex or gender (_sex), or by sex or gender and third of age (_sex_age).
The lists stay the same. The columns with _free leave the number of people with each pattern open.
At 20% capacity, 40 comparisons, means over the 10 splits per 1,000 places. The ranges describe missing information; they are
not confidence intervals. Writes results/recurrence/pairs_of_lists.csv. Aggregate outputs only.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from study.audit.intervals import ALPHA, METHODS, SPLITS, T, TASKS, directed, load
from study.audit.replacement import thirds

PATTERNS = np.array(list(product((0, 1), repeat=4)))                 # current 1, new 1, current 2, new 2
NET = (PATTERNS == (0, 1, 0, 1)).all(1).astype(int) - (PATTERNS == (1, 0, 1, 0)).all(1)
# the total, the 4 lists and the 6 overlaps of 2 lists determine all 6 two-by-two tables
SEEN = np.array([np.ones(16, int), *PATTERNS.T, *(PATTERNS[:, i] * PATTERNS[:, j] for i, j in combinations(range(4), 2))])
# the 5 directions that they do not see: 1 for each overlap of 3 or 4 lists
HIDDEN = np.array([[(-1) ** (len(s) - p.sum()) if set(np.flatnonzero(p)) <= set(s) else 0 for p in PATTERNS]
                   for s in (*combinations(range(4), 3), (0, 1, 2, 3))]).T
assert not (SEEN @ HIDDEN).any() and np.linalg.matrix_rank(SEEN) == 11 and np.linalg.matrix_rank(HIDDEN) == 5


def solve(cost, limits, rows=None):
    r = milp(cost, integrality=np.ones(len(cost)), bounds=limits, constraints=rows, options={'mip_rel_gap': 0})
    if not r.success:
        raise RuntimeError(r.message)
    return np.rint(r.x).astype(int)


def extremes(cases, people):
    """Smallest and largest net cases among all numbers of cases per pattern that give the same pairs of lists."""
    b, out = SEEN @ cases, []
    for sign in (1, -1):
        x = solve(sign * NET, Bounds(0, people), LinearConstraint(SEEN, b, b))
        assert (x >= 0).all() and (x <= people).all() and np.array_equal(SEEN @ x, b)
        z = solve(sign * NET @ HIDDEN, Bounds(-np.inf, np.inf), LinearConstraint(HIDDEN, -cases, people - cases))
        x2 = cases + HIDDEN @ z
        assert (x2 >= 0).all() and (x2 <= people).all() and np.array_equal(SEEN @ x2, b)
        if NET @ x != NET @ x2:
            raise RuntimeError('the 2 formulations disagree')
        out.append(int(NET @ x))
    return out


def example():
    """8 people with 4 places and 4 cases. The new model invites the same 4 on both halves, the current model a different 4 on each.
    In 2 cohorts every pair of lists shows the same numbers of cases, and the recurring net cases are +1 and -1."""
    people = PATTERNS[PATTERNS[:, 1] == PATTERNS[:, 3]]
    case = people[:, :3].sum(1) % 2
    count = lambda y: np.array([(y[(people == p).all(1)]).sum() for p in PATTERNS])
    assert (people.sum(0) == 4).all() and case.sum() == 4 and np.array_equal(SEEN @ count(case), SEEN @ count(1 - case))
    return people, case, (int(NET @ count(case)), int(NET @ count(1 - case)))


def cells(t, g):
    """The groups of people for whom the tables of 2 lists are kept."""
    code = lambda *a: np.unique(np.stack([np.unique(v, return_inverse=True)[1].ravel() for v in a]), axis=1, return_inverse=True)[1].ravel()
    sex, age = t.attr_sex.fillna('unknown').astype(str).to_numpy(), thirds(t.attr_age.to_numpy(float))
    return {'': code(g), '_sex': code(g, sex), '_sex_age': code(g, sex, age)}


def compare(job):
    task, method, k = job
    t, y, g, r = load(task, ('logistic', method))
    u = np.stack([r[m, k, h].invite(ALPHA) for h in (0, 1) for m in ('logistic', method)])
    u = np.where(np.abs(u - np.rint(u)) < 1e-9, np.rint(u), u)
    whole, case = (u == np.rint(u)).all(0), y == 1
    up, down, _ = directed(*u)
    rest = float(((up - down) * case * ~whole).sum())
    code = np.rint(u).astype(int).T @ np.array([8, 4, 2, 1])
    seen, q = float(((up - down) * case).sum()), 1000 / (ALPHA * len(y))
    row = dict(task=task, model=method, split=k, fractional_cases=int((case & ~whole).sum()), net=q * seen)
    for name, cell in cells(t, g).items():
        low = high = low_free = high_free = rest
        for s in np.unique(cell):
            cases, people = (np.bincount(code[(cell == s) & whole & w], minlength=16) for w in (case, True))
            if cases.sum():
                a, b = extremes(cases, people)
                c, d = extremes(cases, np.full(16, cases.sum()))
                low, high, low_free, high_free = low + a, high + b, low_free + c, high_free + d
        assert low_free <= low + 1e-9 <= seen + 2e-9 and seen <= high + 1e-9 <= high_free + 2e-9
        row |= {'low' + name: q * low, 'high' + name: q * high, 'low_free' + name: q * low_free, 'high_free' + name: q * high_free}
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=12)
    a = p.parse_args()
    assert example()[2] == (1, -1)
    with ProcessPoolExecutor(a.workers) as ex:
        z = pd.DataFrame(ex.map(compare, [(t, m, k) for t in TASKS for m in METHODS for k in range(1, SPLITS + 1)]))
    both = lambda d, e='': (d['low' + e] < -1e-9) & (d['high' + e] > 1e-9)
    kinds = [free + cell for cell in ('', '_sex', '_sex_age') for free in ('', '_free')]
    z = z.assign(**{'splits_both_signs' + e: both(z, e).astype(int) for e in kinds})
    d = z.groupby(['task', 'model'], sort=False).agg(fractional_cases=('fractional_cases', 'mean'), net=('net', 'mean'),
                                                     **{k + e: (k + e, 'mean') for e in kinds for k in ('low', 'high')},
                                                     **{'splits_both_signs' + e: ('splits_both_signs' + e, 'sum') for e in kinds}).reset_index()
    d = d.assign(**{'both_signs' + e: both(d, e).astype(int) for e in kinds})
    old = pd.read_csv(T / 'recurrence/intervals.csv').set_index(['task', 'model']).loc[pd.MultiIndex.from_frame(d[['task', 'model']])]
    np.testing.assert_allclose(d.net, old.net_per1000, atol=1e-8)
    d['interval_excludes_0'] = ((old.net_per1000_lo > 0) | (old.net_per1000_hi < 0)).astype(int).to_numpy()
    d.to_csv(T / 'recurrence/pairs_of_lists.csv', index=False)
    print(d.round(2).to_string(index=False))
    print(d[['interval_excludes_0', *(k + e for e in kinds for k in ('both_signs', 'splits_both_signs'))]].sum().to_dict(),
          'interval excludes 0 and range holds both signs:', int((d.both_signs * d.interval_excludes_0).sum()),
          'median width of the range:', {e: round(float((d['high' + e] - d['low' + e]).median()), 1) for e in kinds})


if __name__ == '__main__':
    main()
