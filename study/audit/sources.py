"""Recurrence against reversal over independent development samples.

    python -m study.audit.sources

If the two methods are interchangeable, exchanging their lists on one half turns every move in the same direction into an opposite
one and back. In a single split the difference between the two recurrences then has a distribution that is symmetric around 0 and
is positive with a probability of at most one half, whatever the evaluation sample. For each method: the number of sources with a
positive difference in split 1, the first split of every task, and the one-sided probability of so many under interchangeable
methods in every source, with signs that are independent between the nine sources. Independence is an assumption: the sources are
separate studies, but de-identified records do not show whether someone took part in two of them. Interchangeable lists are more
than equal chances of a place, so the test does not by itself show unequal chances. NACC counts once, by the dementia outcome; the
functional outcome stands next to it. Two designs: the random halves, and halves that share no center, practice, region or sampling
unit where the task records one (random halves in the others). The second is a sensitivity analysis, because four sources enter it
with the same halves. Splits 2 to 10 use the same development participants again and are not independent repeats.
At 20% capacity. Writes results/recurrence/single_splits.csv and sources.csv. Aggregate outputs only.
"""
from concurrent.futures import ProcessPoolExecutor
from math import comb

import numpy as np
import pandas as pd

from study.audit.core import Ranked
from study.audit.recurrence import recurrence
from study.models.fit_halves import PRED_UNITS, SPLITS, UNIT_TASKS
from study.models.rows import load
from study.models.zoo import load_task
from study.paths import RESULTS, WORK

METHODS = ('boost', 'resnet', 'transformer', 'tabicl')
TASKS = ('nacc_dem', 'nacc_faq', 'a4_amyloid', 'ideas_amyloid', 'habshd_amyloid', 'nhanes_mort', 'support_mort', 'gusto_mort',
         'diab_readmit', 'meps_admit')
SECOND = 'nacc_faq'                                                    # the second outcome of a source that is already counted
ALPHA = 0.20
T = RESULTS


def separate_units(task):
    frame, _ = load_task(task)
    t = frame[frame.split == 'test'].reset_index(drop=True)
    y, g, s = t.y.to_numpy(float), t.group.to_numpy(), load(PRED_UNITS.glob(f'{task}.*.part.npz'), t)
    u = {(m, k, h): Ranked(s[f'{m}|{k}|{h}|main'], g).invite(ALPHA) for m in ('logistic', *METHODS) for k in range(1, SPLITS + 1) for h in (0, 1)}
    out = []
    for m in METHODS:
        for k in range(1, SPLITS + 1):
            r = recurrence(y, u['logistic', k, 0], u[m, k, 0], u['logistic', k, 1], u[m, k, 1], ALPHA)
            out.append(dict(design='separate units', task=task, model=m, split=k, same=r['same'], opposite=r['opposite']))
    return out


def main():
    d = pd.read_csv(WORK / 'recur.csv')                                # written by study.audit.recurrence
    d = d[np.isclose(d.alpha, ALPHA) & (d.reference == 'logistic') & d.model.isin(METHODS)]
    d = d[['task', 'model', 'split', 'same', 'opposite']].assign(design='random halves')
    with ProcessPoolExecutor(6) as ex:
        d = pd.concat([d, pd.DataFrame(sum(ex.map(separate_units, UNIT_TASKS), []))], ignore_index=True)
    d['difference'] = d.same - d.opposite
    d = d[['design', 'task', 'model', 'split', 'same', 'opposite', 'difference']]
    assert len(d) == 400 + 10 * 4 * len(UNIT_TASKS)
    d.to_csv(T / 'recurrence/single_splits.csv', index=False)
    s = d.set_index(['design', 'task', 'model', 'split']).difference
    rows = []
    for design in ('random halves', 'separate units'):
        for m in METHODS:
            for k in range(1, SPLITS + 1):
                v = {t: s['separate units' if design == 'separate units' and t in UNIT_TASKS else 'random halves', t, m, k] for t in TASKS}
                first = [v[t] for t in TASKS if t != SECOND]
                n, up = len(first), sum(x > 0 for x in first)
                rows.append(dict(design=design, model=m, split=k, sources=n, positive=up, probability=sum(comb(n, i) for i in range(up, n + 1)) / 2 ** n,
                                 functional_outcome_positive=int(v[SECOND] > 0)))
    z = pd.DataFrame(rows)
    z.to_csv(T / 'recurrence/sources.csv', index=False)
    print(z[z.split == 1].to_string(index=False))
    print(z.pivot_table(index=['design', 'model'], columns='split', values='positive').to_string())
    print(d.groupby('design').difference.agg(['size', lambda x: (x > 0).sum()]))
    print(d[d.difference <= 0].to_string(index=False))


if __name__ == '__main__':
    main()
