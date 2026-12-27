"""Redevelopment and the fitting procedure. Aggregate outputs only.

    python -m study.audit.refit_groups

On the bootstrap refits of the full-size models (the same resampled participants for every method), scores are
averaged over groups of k refits. A change of method compares the averaged scores of a method and of linear
logistic regression on the same group. Redevelopment compares the averaged scores of the method on 2 disjoint
groups. Medians over all groups and all disjoint pairs, 20% capacity, primary rule.
Writes results/replacement/refit_groups.csv.
"""
from itertools import combinations

import numpy as np
import pandas as pd

from study.audit.replacement import scores
from study.audit.core import Ranked, audit
from study.models.zoo import load_task
from study.paths import RESULTS

ALPHA = 0.20
METHODS = ('boost', 'resnet', 'transformer', 'tabicl')
TASKS = ('nacc_dem', 'nacc_faq', 'a4_amyloid', 'ideas_amyloid', 'habshd_amyloid', 'nhanes_mort', 'support_mort',
         'gusto_mort', 'diab_readmit', 'meps_admit')
REPS = (1, 2, 3, 4, 5)                 # refits that every method has


def main():
    rows = []
    for task in TASKS:
        frame, _ = load_task(task)
        t = frame[frame.split == 'test'].reset_index(drop=True)
        y, g = t.y.to_numpy(float), t.group.to_numpy()
        s = scores(task)
        share = lambda a, b: float(audit(y, Ranked(a, g), Ranked(b, g), ALPHA)['share'])
        mean = lambda m, grp: np.mean([s[f'full|{m}|{r}'] for r in grp], axis=0)
        for k in (1, 2):
            groups = list(combinations(REPS, k))
            pairs = [(a, b) for a, b in combinations(groups, 2) if not set(a) & set(b)]
            for m in METHODS:
                change = [share(mean(m, grp), mean('logistic', grp)) for grp in groups]
                again = [share(mean(m, a), mean(m, b)) for a, b in pairs]
                again_ref = [share(mean('logistic', a), mean('logistic', b)) for a, b in pairs]
                rows.append(dict(task=task, model=m, fits_per_group=k, groups=len(groups), pairs=len(pairs),
                                 change=float(np.median(change)), again_new=float(np.median(again)),
                                 again_ref=float(np.median(again_ref))))
        print(task, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / 'replacement/refit_groups.csv', index=False)
    for k, x in d.groupby('fits_per_group'):
        print(k, 'change', round(100 * x.change.median(), 2), 'again', round(100 * x.again_new.median(), 2),
              'change <= again:', int((x.change <= x.again_new).sum()), 'of', len(x))


if __name__ == '__main__':
    main()
