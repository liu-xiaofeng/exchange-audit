"""MEPS: what the tables of every 2 lists show about the effect of the months used for training.

    python -m study.meps.window_pairs [--workers 12]

Each split of study.meps.later_window has 8 lists of the same people: the current and the new model on both halves, trained on
the stays of the whole year and trained on the stays counted. The 4 lists of a training, joined person by person, give the people
who gain a place twice, or lose one twice, and the cases among them. The question here is whether tables of 2 lists at a time
would show in which direction these numbers differ between the 2 trainings.
Held fixed, in every list and split: for each of the 28 pairs of lists the numbers of cases, and of people without the event,
that are on both, on either one and on neither; the number of people with each of the 256 patterns of the 8 lists; everyone with a
fractional invitation; and, for people with only stays to give birth or with another stay, the people with a stay of the other
kind. The smallest and the largest difference (trained on the stays counted minus trained on the whole year) that agree with these
numbers come from an integer program. Each solution is checked by giving the cases to people and forming all tables again.
The ranges describe missing information; they are not confidence intervals.
Writes 2 tables. results/meps/later_window_pairs.csv has every split by itself; percentages are differences of the single split.
results/meps/later_window_pairs_pooled.csv has the reported differences, which pool the 10 splits (percentages are ratios of
totals). The tables name nobody and do not link the splits, so an end of the pooled range is the sum of the ends of the splits.
The halves of the 2 trainings were drawn separately, and a split of one is set beside the split of the other with the same number.
The columns _tightest give, for each end, the pairing of the splits that leaves least open. Aggregate outputs only.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment

from study.audit.intervals import directed
from study.audit.pairs_of_lists import solve
from study.meps.later_window import ALPHA, LISTS, OUTCOMES, T, candidates, everyone, ranked
from study.models.fit_halves import SPLITS

PATTERNS = np.array(list(product((0, 1), repeat=8)))                 # whole year: current 1, new 1, current 2, new 2; then the stays counted
SEEN = np.array([np.ones(256, int), *PATTERNS.T, *(PATTERNS[:, i] * PATTERNS[:, j] for i, j in combinations(range(8), 2))])


def lists(trained, k, keep, stratum):
    """Invitations of everyone on the 4 lists of a training."""
    u = np.stack([v.invite(ALPHA) for v in ranked(trained, k, keep, stratum)])
    return np.where(np.abs(u - np.rint(u)) < 1e-9, np.rint(u), u)


def places(job):
    """People who gain a place twice, and who lose one twice, with a training in a split."""
    return [v.sum() for v in directed(*lists(*job))[:2]]


def differences(year, window, q, size):
    """What 1 case adds to each difference, from the places it gains twice, or loses twice, on the lists of the 2 trainings.
    q: per 1,000 places; size: the people who gain, or lose, a place twice with each training."""
    (gy, ly), (gw, lw), ((ngy, nly), (ngw, nlw)) = year, window, size
    return dict(gained=q * (gw - gy), share_gained=100 * (gw / ngw - gy / ngy), lost=q * (lw - ly), share_lost=100 * (lw / nlw - ly / nly),
                net=q * (gw - lw - gy + ly))


def compare(job):
    """Ranges for split k of the whole year beside split l of the stays counted: what they add to the pooled differences, and, for
    splits with the same number, the differences of the split itself."""
    smp, counted, k, l, Y, keep, stratum, total = job
    u = np.concatenate([lists('year', k, keep, stratum), lists(counted, l, keep, stratum)])
    whole, code, cell = (u == np.rint(u)).all(0), np.rint(u).astype(int).T @ 2 ** np.arange(7, -1, -1), stratum[keep]
    birth, target = Y[keep].T
    of_people, of_patterns = ([directed(*v[i:i + 4])[:2] for i in (0, 4)] for v in (u, PATTERNS.T))
    q = 1000 / (ALPHA * u.shape[1])
    base = dict(sample=smp, counted=counted, split=k)
    out = [dict(base, other=l)]
    weights = [(q / SPLITS, total)]
    if k == l:
        out.append(dict(base, people=u.shape[1], fractional=int((~whole).sum())))
        weights.append((q, [[v.sum() for v in s] for s in of_people]))
    for row, w in zip(out, weights):
        person, pattern = (differences(*s, *w) for s in (of_people, of_patterns))     # for a person, and for a pattern of the 8 lists
        for kind, case, other in (('target', target, birth), ('birth', birth, target), ('all', birth | target, np.zeros(len(birth), bool))):
            for name in (person if kind == 'target' else ('net',)):
                ends = []
                for sign in (1, -1):
                    given = case & ~whole
                    for s in np.unique(cell):
                        here = whole & (cell == s)
                        cases, room = (np.bincount(code[here & v], minlength=256) for v in (case, ~other))
                        b = SEEN @ cases
                        x = solve(sign * pattern[name], Bounds(0, room), LinearConstraint(SEEN, b, b))
                        for p in np.flatnonzero(x):
                            given[np.flatnonzero(here & ~other & (code == p))[:x[p]]] = True
                    for s in np.unique(cell):                        # the same 28 tables, formed from the people
                        v = u[:, cell == s]
                        np.testing.assert_allclose((v * given[cell == s]) @ v.T, (v * case[cell == s]) @ v.T, atol=1e-9)
                    assert given.sum() == case.sum()
                    ends.append(float(person[name] @ given))
                seen = float(person[name] @ case)
                assert ends[0] <= seen + 1e-9 and seen <= ends[1] + 1e-9
                column = kind + '_' + name if name != 'net' else kind
                row |= {column: seen, column + '_low': ends[0], column + '_high': ends[1]}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=12)
    a = p.parse_args()
    z, _, _ = everyone()
    e = z[z.panel >= 22].reset_index(drop=True)
    sets, numbers = {(smp, c): candidates(e, smp, c) for smp in LISTS for c in OUTCOMES[1:]}, range(1, SPLITS + 1)
    with ProcessPoolExecutor(a.workers) as ex:
        size = {key: np.array(list(ex.map(places, [(t, k, *v[1:]) for t in ('year', key[1]) for k in numbers]))).reshape(2, SPLITS, 2).sum(1) for key, v in sets.items()}
        z = list(ex.map(compare, [(*key, k, l, *v, size[key]) for key, v in sets.items() for k in numbers for l in numbers], chunksize=4))
    d, parts = pd.DataFrame([r[1] for r in z if len(r) == 2]), pd.DataFrame([r[0] for r in z])
    d.to_csv(T / 'later_window_pairs.csv', index=False)
    names = [c.removesuffix('_low') for c in d.columns if c.endswith('_low')]
    both = pd.DataFrame({c: (d[c + '_low'] < -1e-9) & (d[c + '_high'] > 1e-9) for c in names}).groupby([d['sample'], d.counted], sort=False).sum()
    old, rows = pd.read_csv(T / 'later_window_contrasts.csv').set_index(['sample', 'counted']), []
    for key, v in parts.groupby(['sample', 'counted'], sort=False):
        for c in names:
            value, low, high = (v.pivot(index='split', columns='other', values=c + s).to_numpy() for s in ('', '_low', '_high'))
            np.testing.assert_allclose(np.trace(value), old.loc[key, c + '_difference'], atol=1e-8)
            row = dict(zip(('sample', 'counted'), key), difference_in=c, difference=np.trace(value), low=np.trace(low), high=np.trace(high))
            for name, m, largest in (('low_tightest', low, True), ('high_tightest', high, False)):
                row[name] = m[linear_sum_assignment(m, maximize=largest)].sum()
            rows.append(row | dict(splits_open=int(both.loc[key, c])))
    d = pd.DataFrame(rows)
    d.to_csv(T / 'later_window_pairs_pooled.csv', index=False)
    print(d.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
