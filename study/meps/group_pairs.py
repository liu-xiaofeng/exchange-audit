"""MEPS: limits that the 6 pairs of the 4 period lists set for the target cases of single groups.

    python -m study.meps.group_pairs [--draws 2000]

Linear logistic regression trained on any stay and on the target, 20% capacity. For the whole target group, men, women aged 45
or older and women aged 18 to 44, in panels 22 and 23 and in Panel 24:
  the cases reached by both regressions developed on all panels, and those gained and lost between them;
  the cases gained, and lost, with the models of both calendar periods, and how many of them also move the same way with the
  models of all panels; of the cases on both, and on neither, of the lists of the original regression, those who lose, and
  gain, a place with the models of the first and of the second period;
  the smallest and largest numbers of cases gained twice, lost twice and their difference that agree with the 6 pairs of the
  period lists among the target cases of the group (integer program of audit/pairs_of_lists.py, in 2 formulations; people
  with a fractional place keep their own contribution).
Window 'year': any stay of the outcome year, 1 list, stored scores. Window 'late': stays from July to December, people
interviewed by June, no expenditure, a list for each panel; the regression is fitted to each period here.
Intervals from 2,000 resamples of sampling units, fitted models fixed. Writes results/meps/group_pairs.csv.
Aggregate outputs only.
"""
import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '4')
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint

from study.audit.core import Ranked, resampling_weights
from study.audit.intervals import directed
from study.audit.pairs_of_lists import HIDDEN, NET, SEEN, extremes, solve
from study.meps.july import FOLD
from study.meps.later_window import everyone
from study.meps.refit import EXPENDITURE
from study.meps.same_people import COUNTS, follow
from study.meps.sensitivity import people, period_scores
from study.meps.sex_and_age import ALPHA, ERAS, LIMIT
from study.meps.training_outcome import SAMPLES
from study.models.rows import load
from study.models.zoo import FIT
from study.paths import RESULTS

GROUPS = ('all', 'men', 'women 45+', 'women 18-44')
SINGLE = [c for c in COUNTS if c not in ('lost_both', 'gained_both')]
TWICE = {'gained_twice': (NET == 1).astype(int), 'lost_twice': (NET == -1).astype(int), 'net_twice': NET}
PERIODS = ((13, 16), (18, 21))


def ranges(patterns, cases):
    """Smallest and largest values among all numbers of cases per pattern that give the same 6 pairs of lists."""
    b, out = SEEN @ patterns, {}
    for name, weight in TWICE.items():
        ends = []
        for sign in (1, -1):
            x = solve(sign * weight, Bounds(0, cases), LinearConstraint(SEEN, b, b))
            z = patterns + HIDDEN @ solve(sign * weight @ HIDDEN, Bounds(-np.inf, np.inf), LinearConstraint(HIDDEN, -patterns, cases - patterns))
            assert np.array_equal(SEEN @ x, b) and np.array_equal(SEEN @ z, b) and x.min() >= 0 and z.min() >= 0 and weight @ x == weight @ z
            ends.append(int(weight @ x))
        out |= {name + '_min': ends[0], name + '_max': ends[1]}
    assert [out['net_twice_min'], out['net_twice_max']] == extremes(patterns, np.full(16, cases))
    return out


def count(job):
    window, name, target, women, young, stratum, cluster, scores, draws = job
    n = len(target)
    member = np.column_stack([np.ones(n, bool), ~women, women & ~young, women & young])
    case = np.flatnonzero(target)
    Y = member[case].astype(float)
    lists = [Ranked(s, stratum) for s in scores]                                 # period 1 any, target; period 2 any, target; all panels any, target
    u = np.stack([r.invite(ALPHA)[case] for r in lists[:4]])
    whole = (np.abs(u - np.rint(u)) < 1e-9).all(0)                                # people with a fractional place keep their own contribution
    code = np.rint(u).astype(int).T @ np.array([8, 4, 2, 1])
    up, down, _ = directed(*u)
    own = {'gained_twice': up, 'lost_twice': down, 'net_twice': up - down}
    rng, done, store = np.random.default_rng(37), 0, []
    while done < draws + 1:
        w = np.ones((1, n)) if done == 0 else resampling_weights(n, min(50, draws + 1 - done), rng, cluster).astype(float)
        done += len(w)
        a1, b1, a2, b2, a, b = (r.invite(ALPHA, w)[:, case] for r in lists)
        if done == 1:
            single = dict(zip(COUNTS, follow(a1[0], b1[0], a2[0], b2[0]) @ Y))
        up, down, _ = directed(a1, b1, a2, b2)
        gained, lost = np.clip(b - a, 0, None), np.clip(a - b, 0, None)
        v = np.stack([a, b, b - a, gained, lost, up, down, up - down, np.minimum(up, gained), np.minimum(down, lost)])
        store.append((v * w[:, case]) @ Y)                                        # quantity, draw, group
    z = np.concatenate(store, 1)
    lo, hi = np.quantile(z[:, 1:], [0.025, 0.975], axis=1)
    names = ('before', 'after', 'net', 'gained', 'lost', 'gained_twice', 'lost_twice', 'net_twice', 'gained_three', 'lost_three')
    rows = []
    for g, group in enumerate(GROUPS):
        m = member[case, g]
        r = dict(window=window, sample=name, group=group, cases=int(m.sum()))
        for k, c in enumerate(names):
            r |= {c: z[k, 0, g], c + '_lo': lo[k, g], c + '_hi': hi[k, g]}
        r |= {c: single[c][g] for c in SINGLE}
        r['fractional'] = int((m & ~whole).sum())
        ends = ranges(np.bincount(code[m & whole], minlength=16), int((m & whole).sum()))
        r |= {k: v + float(own[k.rsplit('_', 1)[0]][m & ~whole].sum()) for k, v in ends.items()}
        assert all(r[c + '_min'] - 1e-6 <= r[c] <= r[c + '_max'] + 1e-6 for c in TWICE)
        rows.append(r)
    return rows


def jobs(draws):
    q, out = period_scores(), []
    for name in SAMPLES:                                                          # whole year, as in same_people.py
        s = people(name)
        n = len(s['target'])
        lists = [q[f'{e}|{o}|logistic'][s['part']] for e in ERAS for o in ('any', 'other')] + [s['stored'][o, 'logistic'] for o in ('any', 'other')]
        out.append(('year', name, s['target'] == 1, s['women'], s['young'], np.zeros(n, int), s['cluster'], lists, draws))
    z, x, meta = everyone()                                                       # July to December, as in july.py
    cols = [c for c in meta['feature_sets']['full'] if c != EXPENDITURE]
    cat = [c for c in meta.get('categorical', []) if c in cols]
    new = (z.panel >= 22).to_numpy()
    xt, lists = x.loc[new, cols].reset_index(drop=True), []
    for a, b in PERIODS:
        dev = z.panel.between(a, b) & z.late_eligible
        for column in ('late', 'late_target'):
            lists.append(FIT['logistic'](x.loc[dev, cols].reset_index(drop=True), z.loc[dev, column].to_numpy(int), xt, cat, seed=0).astype(np.float32))
    late = load([FOLD / f'logistic.{o}.npy' for o in ('any', 'target')], pd.concat([z, x], axis=1)[new])
    lists += [late[f'logistic.{o}'] for o in ('any', 'target')]
    e, cluster = z[new].reset_index(drop=True), x.loc[new, 'cluster'].to_numpy()
    for k, name in enumerate(SAMPLES):
        m = ((e.panel < 24 if k == 0 else e.panel == 24) & e.late_eligible).to_numpy()
        out.append(('late', name, e.late_target[m].to_numpy(bool), e.female[m].to_numpy(bool), (e.age[m] < LIMIT).to_numpy(), e.panel[m].to_numpy(),
                    cluster[m], [s[m] for s in lists], draws))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    warnings.filterwarnings('ignore', category=FutureWarning)
    with ProcessPoolExecutor(4) as ex:
        d = pd.DataFrame(sum(ex.map(count, jobs(a.draws)), []))
    old = pd.read_csv(RESULTS / 'meps/same_people.csv').set_index(['sample', 'group'])
    for r in d[d.window == 'year'].itertuples():
        np.testing.assert_allclose([r.lost_twice, r.gained_twice, r.lost_twice_lo, r.lost_twice_hi, r.gained_twice_lo, r.gained_twice_hi],
                                   old.loc[(r.sample, r.group), ['lost_both', 'gained_both', 'lost_both_lo', 'lost_both_hi', 'gained_both_lo', 'gained_both_hi']], atol=1e-6)
        np.testing.assert_allclose([getattr(r, c) for c in SINGLE], old.loc[(r.sample, r.group), SINGLE].to_numpy(float), atol=1e-6)
    d['draws'] = a.draws
    d.to_csv(RESULTS / 'meps/group_pairs.csv', index=False)
    pd.set_option('display.width', 250)
    print(d[['window', 'sample', 'group', 'cases', 'before', 'after', 'net', 'net_lo', 'net_hi', 'gained', 'lost', 'gained_twice', 'lost_twice', 'gained_three', 'lost_three']].round(1).to_string(index=False))
    print(d[['window', 'sample', 'group', 'net_twice', 'net_twice_lo', 'net_twice_hi', 'fractional', 'net_twice_min', 'net_twice_max', 'gained_twice_min', 'gained_twice_max', 'lost_twice_min',
             'lost_twice_max']].round(1).to_string(index=False))


if __name__ == '__main__':
    main()
