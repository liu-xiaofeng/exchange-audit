"""The ranges of pairs_of_lists.py when people with a fractional place can be exchanged as well.

    python -m study.audit.pairs_with_shared_places [--workers 12]

pairs_of_lists.py keeps the contribution of people with a fractional invitation at its observed value, which uses more
than the pairs of lists show. Here every invitation probability is a category of its own. In every stratum and split, for each of
the 6 pairs of lists, the number of cases, and of people without the event, with each combination of the 2 probabilities is held
fixed. In the second version the number of people with each combination on all 4 lists is held fixed too. A person contributes the
length by which both changes raise the probability minus the length by which both lower it. The smallest and the largest sum over
the cases come from an integer program. At 20% capacity, 40 comparisons, means over the 10 splits per 1,000 places.
Writes results/recurrence/pairs_with_shared_places.csv. Aggregate outputs only.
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


def ends(u, case, pattern_sizes):
    """Smallest and largest recurring net cases of 1 stratum. u: 4 lists by people."""
    levels = [np.unique(x) for x in u]
    cells = np.array(list(product(*(range(len(v)) for v in levels))))                       # every combination of levels
    index = {tuple(c): i for i, c in enumerate(cells)}
    mine = np.array([index[tuple(c)] for c in np.array([np.searchsorted(v, x) for v, x in zip(levels, u)]).T])
    people, cases = np.bincount(mine, minlength=len(cells)), np.bincount(mine[case], minlength=len(cells))
    up, down, _ = directed(*(v[c] for v, c in zip(levels, cells.T)))
    value = up - down
    seen = np.array([(cells[:, i] == p) & (cells[:, j] == q) for i, j in combinations(range(4), 2)
                     for p in range(len(levels[i])) for q in range(len(levels[j]))]).astype(float)
    held, out = seen @ cases, []
    most = people if pattern_sizes else np.full(len(cells), case.sum())
    # Without the pattern sizes the people without the event keep their patterns, so their pairs of lists stay as they are.
    for sign in (1, -1):
        r = milp(sign * value, integrality=np.ones(len(cells)), bounds=Bounds(0, most), constraints=LinearConstraint(seen, held, held),
                 options={'mip_rel_gap': 0})
        if not r.success:
            raise RuntimeError(r.message)
        x = np.rint(r.x)
        assert np.array_equal(seen @ x, held) and (x >= 0).all() and (x <= most).all()
        out.append(float(value @ x))
    return float(value @ cases), *out


def compare(job):
    task, method, k = job
    _, y, g, r = load(task, ('logistic', method))
    u = np.round(np.stack([r[m, k, h].invite(ALPHA) for h in (0, 1) for m in ('logistic', method)]), 9)
    total = np.zeros(5)
    for s in np.unique(g):
        i = g == s
        if y[i].sum():
            net, low, high = ends(u[:, i], y[i] == 1, True)
            _, low_free, high_free = ends(u[:, i], y[i] == 1, False)
            total += net, low, high, low_free, high_free
    assert total[3] <= total[1] + 1e-6 <= total[0] + 2e-6 and total[0] <= total[2] + 1e-6 <= total[4] + 2e-6
    return dict(task=task, model=method, split=k, **dict(zip(('net', 'low', 'high', 'low_free', 'high_free'), 1000 * total / (ALPHA * len(y)))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=12)
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        z = pd.DataFrame(ex.map(compare, [(t, m, k) for t in TASKS for m in METHODS for k in range(1, SPLITS + 1)]))
    both = lambda d, e='': ((d['low' + e] < -1e-6) & (d['high' + e] > 1e-6)).astype(int)
    z['splits_both_signs'], z['splits_both_signs_free'] = both(z), both(z, '_free')
    d = z.groupby(['task', 'model'], sort=False).agg(**{k: (k, 'mean') for k in ('net', 'low', 'high', 'low_free', 'high_free')},
                                                     splits_both_signs=('splits_both_signs', 'sum'), splits_both_signs_free=('splits_both_signs_free', 'sum')).reset_index()
    d['both_signs'], d['both_signs_free'] = both(d), both(d, '_free')
    old = pd.read_csv(T / 'recurrence/pairs_of_lists.csv').set_index(['task', 'model']).loc[pd.MultiIndex.from_frame(d[['task', 'model']])].reset_index()
    np.testing.assert_allclose(d.net, old.net, atol=1e-5)
    for e in ('', '_free'):                                            # more people can be exchanged, so a range can only become wider
        assert (d['low' + e] <= old['low' + e] + 1e-5).all() and (d['high' + e] >= old['high' + e] - 1e-5).all()
        d['wider' + e] = np.maximum(old['low' + e] - d['low' + e], d['high' + e] - old['high' + e]).clip(lower=0)
    assert (d.both_signs == old.both_signs).all() and (d.both_signs_free == old.both_signs_free).all()
    d.to_csv(T / 'recurrence/pairs_with_shared_places.csv', index=False)
    print(d[['both_signs', 'both_signs_free', 'splits_both_signs', 'splits_both_signs_free']].sum().to_dict(), d[['wider', 'wider_free']].max().round(3).to_dict(),
          int((d.wider > 1e-5).sum()), int((d.wider_free > 1e-5).sum()))


if __name__ == '__main__':
    main()
