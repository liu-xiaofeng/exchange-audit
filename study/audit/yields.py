"""Yield per 100 places moved, and the paired results of the halves. Aggregate outputs only.

    python -m study.audit.yields [--draws 2000]

A replacement of one list by another has the yield 100 x (cases gained - cases lost) / places moved. Starting from linear
logistic regression with the base predictors, 2 changes are compared for every task and method, on the same participants and at
the same capacity: adding the further predictors, and changing to the method with the base predictors.
Intervals at 20% capacity from paired resamples of the evaluation sample, fitted models fixed.
The paired results are the signs of the difference in cases on the 2 halves of every split (method against linear logistic
regression). Writes results/replacement/yields.csv and results/recurrence/paired_results.csv.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from study.audit.replacement import CLUSTERED, scores
from study.audit.core import Ranked, resampling_weights
from study.models.zoo import load_task
from study.audit.recurrence import TIE
from study.paths import RESULTS, WORK

ALPHAS = (0.05, 0.10, 0.20, 0.30)
METHODS = ('boost', 'resnet', 'transformer', 'tabicl')
TASKS = ('nacc_dem', 'nacc_faq', 'a4_amyloid', 'ideas_amyloid', 'habshd_amyloid', 'nhanes_mort', 'support_mort',
         'gusto_mort', 'diab_readmit', 'meps_admit')
T = RESULTS


def changes(m):
    """(new list, old list) of the predictor change and of the method change, both from the regression with the base set."""
    return (('full', 'logistic'), ('base', 'logistic')), (('base', m), ('base', 'logistic'))


def measure(y, inv, pair, w):
    d = (inv[pair[0]] - inv[pair[1]]) * w
    moved, net = np.clip(d, 0, None).sum(-1), (d * y).sum(-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        rate = np.where(moved > 1e-9, 100 * net / moved, 0.0)          # no exchange, no yield
    return np.stack([rate, 100 * net / (w * y).sum(-1), moved, net])


def run(job):
    task, draws = job
    frame, _ = load_task(task)
    t = frame[frame.split == 'test'].reset_index(drop=True)
    y, g = t.y.to_numpy(float), t.group.to_numpy()
    s = scores(task)
    r = {(fs, m): Ranked(s[f'{fs}|{m}|0'], g) for fs in ('base', 'full') for m in ('logistic', *METHODS)}
    cluster = t.cluster.to_numpy() if task in CLUSTERED else None
    stratum = t.stratum.to_numpy() if CLUSTERED.get(task) else None
    ones, rows = np.ones(len(y)), []
    keep = {}
    rng = np.random.default_rng(37)
    done = 0
    while done < draws:
        b = min(50, draws - done)
        w = resampling_weights(len(y), b, rng, cluster, stratum).astype(float)
        inv = {k: v.invite(0.20, w) for k, v in r.items()}
        for m in METHODS:
            info, algo = changes(m)
            keep.setdefault(m, []).append(np.stack([measure(y, inv, info, w), measure(y, inv, algo, w)]))
        done += b
    for a in ALPHAS:
        inv = {k: v.invite(a) for k, v in r.items()}
        for m in METHODS:
            info, algo = changes(m)
            i, j = measure(y, inv, info, ones), measure(y, inv, algo, ones)
            row = dict(task=task, model=m, alpha=a)
            for name, v in (('info', i), ('method', j)):
                row.update({f'{name}_yield': v[0], f'{name}_capture': v[1], f'{name}_moved': v[2], f'{name}_net': v[3],
                            f'{name}_share': 100 * v[2] / (a * len(y))})
            row['yield_difference'], row['capture_difference'] = i[0] - j[0], i[1] - j[1]
            if a == 0.20:
                v = np.concatenate(keep[m], axis=2)          # (change, measure, draw)
                for name, x in (('info_yield', v[0, 0]), ('method_yield', v[1, 0]), ('yield_difference', v[0, 0] - v[1, 0]),
                                ('capture_difference', v[0, 1] - v[1, 1])):
                    row[name + '_lo'], row[name + '_hi'] = np.quantile(x, [0.025, 0.975])
            rows.append(row)
    return rows


def signs():
    d = pd.read_csv(WORK / 'split.csv')
    d = d[d.kind == 'algorithm']
    p = d.pivot_table(index=['task', 'model', 'alpha', 'split'], columns='half', values='net')
    s = np.sign(np.where(p.abs() <= TIE, 0, p))
    p['kind'] = np.select([(s == 0).any(1), (s > 0).all(1), (s < 0).all(1)], ['tie', 'both positive', 'both negative'], 'opposite')
    q = p.groupby(['task', 'model', 'alpha']).kind.value_counts().unstack(fill_value=0).reset_index()
    names = {'both positive': 'both_ahead', 'both negative': 'both_behind', 'opposite': 'signs_differ', 'tie': 'tie'}
    q = q.rename(columns=names)
    assert set(names.values()) <= set(q.columns) and (q[list(names.values())].sum(axis=1) == 10).all()
    return q


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    q = signs()
    q.to_csv(T / 'recurrence/paired_results.csv', index=False)
    for al, x in q.groupby('alpha'):
        print('signs', al, x[['both_ahead', 'both_behind', 'signs_differ', 'tie']].sum().to_dict())
    with ProcessPoolExecutor(5) as ex:
        d = pd.DataFrame(sum(ex.map(run, [(t, a.draws) for t in TASKS]), []))
    d.to_csv(T / 'replacement/yields.csv', index=False)
    for al, x in d.groupby('alpha'):
        print(al, x[['info_yield', 'method_yield', 'yield_difference', 'capture_difference']].median().round(2).to_dict(),
              'higher yield', int((x.yield_difference > 0).sum()), 'interval above 0', int((x.yield_difference_lo > 0).sum()),
              'higher capture', int((x.capture_difference > 0).sum()), 'of', len(x))


if __name__ == '__main__':
    main()
