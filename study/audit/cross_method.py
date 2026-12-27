"""Moves that recur between different methods. Aggregate outputs only.

The recurrence of a change of method is computed over the 2 halves of a split with method m on one half and method n on
the other, for every pair of the 4 methods, next to the recurrence of m and of n with themselves.
Writes results/recurrence/different_methods.csv.
"""
from itertools import combinations_with_replacement
from multiprocessing import Pool

import pandas as pd

from study.audit.core import Ranked
from study.models.rows import load
from study.models.zoo import load_task
from study.models.fit_halves import SPLITS
from study.audit.recurrence import ALPHAS, PRED, recurrence
from study.paths import RESULTS

METHODS = ['boost', 'resnet', 'transformer', 'tabicl']
TASKS = ['nacc_dem', 'nacc_faq', 'a4_amyloid', 'ideas_amyloid', 'habshd_amyloid', 'nhanes_mort', 'support_mort', 'gusto_mort',
         'diab_readmit', 'meps_admit']


def run(task):
    frame, _ = load_task(task)
    t = frame[frame.split == 'test'].reset_index(drop=True)
    y, g = t.y.to_numpy(float), t.group.to_numpy()
    s = load(PRED.glob(f'{task}.*.part.npz'), t)
    r = {f'{m}|{k}|{h}': Ranked(s[f'{m}|{k}|{h}|main'], g) for m in ['logistic', *METHODS] for k in range(1, SPLITS + 1) for h in (0, 1)}
    rows = []
    for a in ALPHAS:
        u = {key: v.invite(a) for key, v in r.items()}
        for m, n in combinations_with_replacement(METHODS, 2):
            parts = []
            for k in range(1, SPLITS + 1):
                for p, q in ({(m, n), (n, m)} if m != n else {(m, n)}):
                    parts.append(recurrence(y, u[f'logistic|{k}|0'], u[f'{p}|{k}|0'], u[f'logistic|{k}|1'], u[f'{q}|{k}|1'], a))
            d = pd.DataFrame(parts)
            rows.append(dict(task=task, alpha=a, first=m, second=n, change=d.change.mean(), same_share=d.same.sum() / d.change.sum(),
                             opposite_share=d.opposite.sum() / d.change.sum(),
                             net_recurring_per1000=1000 * (d.gain_recurring - d.loss_recurring).mean() / d.places.iloc[0]))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    with Pool(5) as pool:
        out = pd.concat(pool.map(run, TASKS), ignore_index=True)
    own = out[out['first'] == out.second].set_index(['task', 'alpha', 'first']).same_share
    out['own_share'] = [(own[(t, a, m)] + own[(t, a, n)]) / 2 for t, a, m, n in zip(out.task, out.alpha, out['first'], out.second)]
    out.to_csv(RESULTS / 'recurrence/different_methods.csv', index=False)
    for a in ALPHAS:
        q = out[(out.alpha == a) & (out['first'] != out.second)]
        print(a, len(q), 'cross', q.same_share.median().round(3), 'own', q.own_share.median().round(3), 'opposite', q.opposite_share.median().round(3),
              'same>opp', int((q.same_share > q.opposite_share).sum()))
    rec = pd.read_csv(RESULTS / 'recurrence/recurrence.csv')
    rec = rec.set_index(['task', 'alpha', 'model']).same_share
    z = out[out['first'] == out.second]
    print('largest gap from the stored own recurrence', max(abs(v - rec[(t, a, m)]) for t, a, m, v in zip(z.task, z.alpha, z['first'], z.same_share)))
