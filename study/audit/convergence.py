"""Effect of the point at which logistic regression stops.

    python -m study.audit.convergence --data SOLVED_DATA --results SOLVED_RESULTS

The regressions of the paper use the default solver and tolerance of scikit-learn and stop before the exact solution. To repeat the
whole analysis with regressions that are solved, link everything but the scores of the regressions into a second data folder and run
the fits and the audits with EXCHANGE_AUDIT_SOLVED=1, EXCHANGE_AUDIT_DATA=SOLVED_DATA and EXCHANGE_AUDIT_RESULTS=SOLVED_RESULTS. The
regressions are then fitted by Newton steps in double precision, and the scores of the other methods stay the same. This module sets
the two sets of results side by side. Aggregates only. Writes to results/replacement/:
  converged_regression.csv         the main results with the regression of the paper and with the solved one
  converged_regression_lists.csv   the share of places that the two regressions, fitted to the same rows, give to different people
  converged_regression_net.csv     the recurring net cases per 1,000 places in the 40 comparisons
  converged_regression_groups.csv  hospital stays: target cases reached, gained and lost by retraining the regression, for men and women
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from study.audit.core import Ranked
from study.audit.intervals import METHODS, TASKS
from study.models.fit_halves import SPLITS
from study.models.rows import load
from study.models.zoo import load_task
from study.paths import DATA, RESULTS

ALPHA = 0.20
EVALUATION, LATER = 'panels 22 and 23', 'panel 24'


def results(folder):
    """(part, quantity, value, lower limit, upper limit) for the results that the text states."""
    r = lambda name: pd.read_csv(folder / f'{name}.csv')
    none, out = (np.nan, np.nan), []

    def add(part, quantity, value, limits=none):
        out.append((part, quantity, float(value), *map(float, limits)))
    d = r('replacement/primary')
    d = d[(d.rule == 'primary') & (d.kind == 'algorithm') & np.isclose(d.alpha, ALPHA) & (d.model_ref == 'logistic') & d.model_new.isin(METHODS)]
    assert len(d) == 40
    part = '40 replacements of the regression'
    add(part, 'places moved per 1,000, median', d.moved_per_1000.median())
    add(part, 'net cases per 1,000 places, median', d.net_per_1000.median())
    add(part, 'capture differences with an interval above 0', (d.capture_diff_lo > 0).sum())
    add(part, 'capture differences with an interval below 0', (d.capture_diff_hi < 0).sum())
    q = r('replacement/pooled')
    q = q[(q.subset == 'all') & (q.pair == 'mean of 4 for logistic') & np.isclose(q.alpha, ALPHA)].iloc[0]
    add(part, 'pooled capture difference, mean of the four methods, points', 100 * q.capture_mean, (100 * q.capture_lo, 100 * q.capture_hi))
    part = 'recurrence on two halves'
    d = r('recurrence/recurrence')
    d = d[np.isclose(d.alpha, ALPHA) & (d.reference == 'logistic') & d.model.isin(METHODS)]
    s = r('recurrence/single_splits')
    s = s[(s.design == 'random halves') & s.model.isin(METHODS)]
    c = r('recurrence/sources')
    c = c[c.design == 'random halves']
    assert len(d) == 40 and len(s) == 400 and len(c) == 40
    add(part, 'moves that recurred, % of places moved, median', 100 * d.same_share.median())
    add(part, 'moves that were reversed, % of places moved, median', 100 * d.opposite_share.median())
    add(part, 'comparisons in which more moves recurred than were reversed, of 40', (d.excess > 1e-12).sum())
    add(part, 'single splits in which more moves recurred than were reversed, of 400', (s.difference > 1e-12).sum())
    add(part, 'combinations of method and split with an excess in all nine sources, of 40', (c.positive == c.sources).sum())
    part = 'cases of the recurring moves'
    d = r('recurrence/intervals').set_index(['task', 'model'])
    limits = lambda q, k: (q[f'{k}_lo'], q[f'{k}_hi'])
    add(part, 'comparisons with an interval above 0, of 40', (d.net_per1000_lo > 0).sum())
    add(part, 'comparisons with an interval below 0, of 40', (d.net_per1000_hi < 0).sum())
    b = r('recurrence/pairs_of_lists')
    clear = b[b.interval_excludes_0 == 1]
    add(part, 'direction open from pairs of lists, of 40', b.both_signs_free.sum())
    add(part, 'direction open also when the size of every pattern is known, of 40', b.both_signs.sum())
    add(part, 'the same, of the comparisons with an interval that excludes 0', clear.both_signs.sum())
    q = d.loc[('nacc_dem', 'tabicl')]
    add(part, 'TabICLv2, dementia, net cases per 1,000 places', q.net_per1000, limits(q, 'net_per1000'))
    d = r('meps/recurring_by_reason').set_index(['rule', 'reference', 'model']).loc[('one list', 'logistic', 'tabicl')]
    add(part, 'TabICLv2, hospital stays, net cases per 1,000 places', d.all_net, limits(d, 'all_net'))
    add(part, 'of these, only stays to give birth', d.birth_net, limits(d, 'birth_net'))
    d = r('meps/later_window').set_index(['sample', 'trained', 'counted']).loc[(EVALUATION, 'late', 'late')]
    add(part, 'stays from July to December, net cases per 1,000 places', d.all_net, limits(d, 'all_net'))
    add(part, 'of these, only stays to give birth, July to December', d.birth_net, limits(d, 'birth_net'))
    d = r('meps/later_window_contrasts').set_index(['sample', 'counted'])
    for sample in (EVALUATION, LATER):                          # the same people and stays counted, both models trained on these months or on the whole year
        q = d.loc[(sample, 'late')]
        for k, name in (('birth', 'only stays to give birth'), ('target_gained', 'target cases gained twice'), ('target_share_gained', 'target cases in % of the places gained twice'),
                        ('target_lost', 'target cases lost twice'), ('all', 'all stays')):
            add(part, f'{name}, July to December, trained on these months minus on the whole year, {sample}', q[f'{k}_difference'], limits(q, f'{k}_difference'))
    reached = r('meps/cases_reached').set_index(['sample', 'trained_on', 'model']).reached_other
    t = r('meps/training_outcome')
    t = t[(t.models == 'as analyzed') & np.isclose(t.alpha, ALPHA)].set_index(['sample', 'contrast', 'model'])
    j = r('meps/july_contrasts').set_index(['sample', 'contrast'])
    for sample in (EVALUATION, LATER):
        part = f'hospital stays, {sample}'
        add(part, 'target cases reached, regression trained on any stay', reached[sample, 'any', 'logistic'])
        add(part, 'target cases reached, regression trained on the target', reached[sample, 'other', 'logistic'])
        q = t.loc[(sample, 'training on the target minus change of method, from logistic', 'mean of 4')]
        add(part, 'new outcome minus new method, whole year, points', q.estimate, (q.lo, q.hi))
        q = j.loc[(sample, 'outcome minus algorithm')]
        add(part, 'new outcome minus new method, July to December, points', q.points, (q.lo, q.hi))
    return pd.DataFrame(out, columns=['part', 'quantity', 'value', 'lo', 'hi'])


GROUP = ['before', 'after', 'net', 'gained_twice', 'lost_twice']


def groups(folder):
    """Target cases reached before and after retraining the regression, and moves with the models of both periods."""
    d = pd.read_csv(folder / 'meps/group_pairs.csv').set_index(['window', 'sample', 'group'])
    assert len(d) == 16 and (abs(d.after - d.before - d.net) < 1e-6).all()
    return d[['cases'] + [k + e for k in GROUP for e in ('', '_lo', '_hi')]]


def scores(folder, task, t):
    """Full development and random halves."""
    return {k: v for name in ('scores', 'scores_halves') for k, v in load((folder / name).glob(f'{task}.*.part.npz'), t).items()}


def lists(task, folder):
    frame, _ = load_task(task)
    t = frame[frame.split == 'test'].reset_index(drop=True)
    y, g, a, b, rows = t.y.to_numpy(float), t.group.to_numpy(), scores(DATA, task, t), scores(folder, task, t), []
    for m in ('logistic', 'logistic_rcs'):
        keys = [('all participants', f'full|{m}|0')] + [('random halves', f'{m}|{k}|{h}|main') for k in range(1, SPLITS + 1) for h in (0, 1)]
        for fitted, key in keys:
            old, new = Ranked(a[key], g), Ranked(b[key], g)
            u, v = old.invite(ALPHA), new.invite(ALPHA)
            rows.append(dict(task=task, model=m, fitted=fitted, different=100 * np.abs(u - v).sum() / (2 * ALPHA * len(y)),
                             cases=y @ (v - u), auc_diff=new.auc(y) - old.auc(y)))
    d = pd.DataFrame(rows).groupby(['task', 'model', 'fitted'])
    return d.agg(fits=('cases', 'size'), different_mean=('different', 'mean'), different_max=('different', 'max'), cases_mean=('cases', 'mean'),
                 auc_diff_mean=('auc_diff', 'mean')).reset_index()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--results', type=Path, required=True)
    a = p.parse_args()
    one, two = results(RESULTS), results(a.results)
    assert one[['part', 'quantity']].equals(two[['part', 'quantity']])
    d = one.join(two[['value', 'lo', 'hi']].add_prefix('solved_'))
    q = pd.concat([lists(t, a.data) for t in TASKS], ignore_index=True)
    net = lambda folder: pd.read_csv(folder / 'recurrence/intervals.csv').set_index(['task', 'model'])[['net_per1000', 'net_per1000_lo', 'net_per1000_hi']]
    n = net(RESULTS).join(net(a.results).add_prefix('solved_'), validate='1:1')
    assert len(n) == 40 and n.notna().all(axis=None)
    n.reset_index().to_csv(RESULTS / 'replacement' / 'converged_regression_net.csv', index=False)
    g, solved = groups(RESULTS), groups(a.results)
    assert g.index.equals(solved.index) and (g.cases == solved.cases).all()
    g = g.join(solved.drop(columns='cases').add_prefix('solved_'))
    g.reset_index().to_csv(RESULTS / 'replacement' / 'converged_regression_groups.csv', index=False)
    d.to_csv(RESULTS / 'replacement' / 'converged_regression.csv', index=False)
    q.to_csv(RESULTS / 'replacement' / 'converged_regression_lists.csv', index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_colwidth', 80)
    print(d.round(2).to_string(index=False))
    print(q.round(3).to_string(index=False))
    print(g[[c for c in g if not c.endswith(('_lo', '_hi'))]].round(0).to_string())


if __name__ == '__main__':
    main()
