"""Halves that share no center, practice, region or sampling unit. Aggregate outputs only.

    python -m study.audit.separate_units

The analyses of the random halves (study/audit/recurrence.py) repeated on the fits of
study/models/fit_halves.py --by-unit. Writes results/recurrence/separate_units.csv (one row per task, method and capacity, with
the values for random halves next to those for separate units).
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from study.audit.core import Ranked
from study.models.rows import load
from study.models.zoo import load_task
from study.models.fit_halves import PRED_UNITS, SPLITS, UNIT_TASKS, unit_halves, units
from study.audit.recurrence import ALPHAS, TIE, recurrence, summarize_recurrence
from study.paths import RESULTS

METHODS = ('boost', 'resnet', 'transformer', 'tabicl')
T = RESULTS


def run(task):
    frame, _ = load_task(task)
    t = frame[frame.split == 'test'].reset_index(drop=True)
    y, g = t.y.to_numpy(float), t.group.to_numpy()
    s = load(PRED_UNITS.glob(f'{task}.*.part.npz'), t)
    r = {(m, k, h): Ranked(s[f'{m}|{k}|{h}|main'], g) for m in ('logistic', *METHODS) for k in range(1, SPLITS + 1) for h in (0, 1)}
    rows = []
    for a in ALPHAS:
        inv = {k: v.invite(a) for k, v in r.items()}
        for m in METHODS:
            for k in range(1, SPLITS + 1):
                net = [float((y * (inv[m, k, h] - inv['logistic', k, h])).sum()) for h in (0, 1)]
                sign = [0 if abs(v) <= TIE else np.sign(v) for v in net]
                kind = 'tie' if 0 in sign else 'opposite' if sign[0] != sign[1] else 'both positive' if sign[0] > 0 else 'both negative'
                rows.append(dict(task=task, model=m, reference='logistic', split=k, alpha=a, kind=kind,
                                 **recurrence(y, inv['logistic', k, 0], inv[m, k, 0], inv['logistic', k, 1], inv[m, k, 1], a)))
    dev = frame[frame.split == 'dev']
    unit = units(task, frame)
    share = [min(dev.y.to_numpy()[h].sum() for h in unit_halves(dev.y.to_numpy(), unit, k)) / dev.y.sum() for k in range(1, SPLITS + 1)]
    return pd.DataFrame(rows), dict(task=task, unit=UNIT_TASKS[task], units=len(np.unique(unit)), smaller_half_cases=float(min(share)))


def main():
    with ProcessPoolExecutor(6) as ex:
        parts, info = zip(*ex.map(run, UNIT_TASKS))
    d = pd.concat(parts, ignore_index=True)
    out = summarize_recurrence(d)
    kinds = d.groupby(['task', 'alpha', 'model']).kind.value_counts().unstack(fill_value=0)
    names = {'both positive': 'both_ahead', 'both negative': 'both_behind', 'opposite': 'signs_differ', 'tie': 'tie'}
    kinds = kinds.rename(columns=names).reindex(columns=list(names.values()), fill_value=0)
    again = d.groupby(['task', 'alpha', 'model']).again_new.mean().rename('again')
    out = out.merge(kinds.reset_index(), on=['task', 'alpha', 'model']).merge(again.reset_index(), on=['task', 'alpha', 'model'])
    old = pd.read_csv(T / 'recurrence/recurrence.csv')
    old = old[['task', 'alpha', 'model', 'change', 'same_share', 'opposite_share', 'excess_positive']]
    out = out.merge(old, on=['task', 'alpha', 'model'], suffixes=('', '_random')).merge(pd.DataFrame(info), on='task')
    out.to_csv(T / 'recurrence/separate_units.csv', index=False)
    x = out[out.alpha == 0.20]
    print(x[['task', 'model', 'unit', 'units', 'change', 'again', 'same_share', 'opposite_share', 'same_share_random', 'opposite_share_random',
             'excess_positive', 'both_ahead', 'both_behind', 'signs_differ', 'tie']].round(3).to_string(index=False))
    for a, z in out.groupby('alpha'):
        print(a, 'same > opposite', int((z.same_share > z.opposite_share).sum()), 'of', len(z), 'median same', round(100 * z.same_share.median(), 1),
              'opposite', round(100 * z.opposite_share.median(), 1), '| random', round(100 * z.same_share_random.median(), 1), round(100 * z.opposite_share_random.median(), 1),
              'splits positive', int(z.excess_positive.sum()))


if __name__ == '__main__':
    main()
