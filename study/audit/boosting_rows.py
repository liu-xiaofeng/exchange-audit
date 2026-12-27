"""Effect of the rows held out for early stopping on gradient boosting. Aggregate outputs only.

    python -m study.audit.boosting_rows

Boosting as analyzed, and refitted on all development rows with the number of iterations chosen on the rows that the
networks hold out. Writes results/replacement/boosting_rows.csv.
"""
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np
import pandas as pd

from study.audit.replacement import scores
from study.audit.core import Ranked, audit
from study.models.zoo import Prep, load_task, stopping_split
from study.paths import RESULTS

ALPHA = 0.20
TASKS = ('nacc_dem', 'nacc_faq', 'a4_amyloid', 'ideas_amyloid', 'habshd_amyloid', 'nhanes_mort', 'support_mort',
         'gusto_mort', 'diab_readmit', 'meps_admit')


def boosting(task):
    from sklearn.ensemble import HistGradientBoostingClassifier
    frame, meta = load_task(task)
    cols = meta['feature_sets']['full']
    dev, t = frame[frame.split == 'dev'], frame[frame.split == 'test']
    prep = Prep(dev[cols], [c for c in meta.get('categorical', []) if c in cols])
    x, flags = prep.tree(dev[cols])
    z = prep.tree(t[cols])[0]
    yd, y, g = dev.y.to_numpy(), t.y.to_numpy(float), t.group.to_numpy()
    kw = dict(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=25, l2_regularization=2.0, random_state=0,
              categorical_features=flags if flags.any() else None)
    train, held = stopping_split(len(dev), 0)
    a = HistGradientBoostingClassifier(max_iter=1000, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, **kw)
    a.fit(x[train], yd[train], X_val=x[held], y_val=yd[held])
    best = max(1, int(np.argmax(a.validation_score_)))
    b = HistGradientBoostingClassifier(max_iter=best, early_stopping=False, **kw).fit(x, yd)
    s = scores(task)
    main = HistGradientBoostingClassifier(max_iter=1000, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, **kw).fit(x, yd)
    assert np.abs(main.decision_function(z) - s['full|boost|0']).max() < 1e-5
    rounds = {'as analyzed': int(main.n_iter_), 'all development rows': best}
    r = {'as analyzed': Ranked(s['full|boost|0'], g), 'all development rows': Ranked(b.decision_function(z), g)}
    ref = Ranked(s['full|logistic|0'], g)
    out = []
    for name, v in r.items():
        p, q = audit(y, v, ref, ALPHA), audit(y, v, r['as analyzed'], ALPHA)
        out.append(dict(task=task, variant=name, iterations=rounds[name], share=100 * float(p['share']), net=float(p['net']),
                        capture_diff=100 * float(p['capture_diff']), share_from_analyzed=100 * float(q['share'])))
    return pd.DataFrame(out)


def main():
    with ProcessPoolExecutor(5) as ex:
        d = pd.concat(ex.map(boosting, TASKS), ignore_index=True)
    d.to_csv(RESULTS / 'replacement/boosting_rows.csv', index=False)
    print(d.groupby('variant')[['share', 'capture_diff', 'share_from_analyzed']].median().round(2))


if __name__ == '__main__':
    main()
