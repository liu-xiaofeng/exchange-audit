"""One replacement in NACC at every capacity. Aggregate outputs only.

    python -m study.audit.capacity_curve [--draws 2000]

The Transformer against linear logistic regression, full predictors, primary rule, capacities 2% to 50%.
Writes results/replacement/capacity_curve.csv.
"""
import argparse

import numpy as np
import pandas as pd

from study.audit.replacement import scores
from study.audit.core import Ranked, audit, resampling_weights
from study.models.zoo import load_task
from study.paths import RESULTS

TASK = 'nacc_dem'
ALPHAS = np.round(np.arange(0.02, 0.501, 0.01), 2)
METHODS = ('transformer',)
KEYS = ('share', 'capture_diff', 'net')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    frame, _ = load_task(TASK)
    t = frame[frame.split == 'test'].reset_index(drop=True)
    y, g, cluster = t.y.to_numpy(float), t.group.to_numpy(), t.cluster.to_numpy()
    s = scores(TASK)
    r = {m: Ranked(s[f'full|{m}|0'], g) for m in ('logistic', *METHODS)}
    point = {(m, al): audit(y, r[m], r['logistic'], al) for m in METHODS for al in ALPHAS}
    boot = {k: {q: [] for q in KEYS} for k in point}
    rng = np.random.default_rng(37)
    done = 0
    while done < a.draws:
        b = min(50, a.draws - done)
        w = resampling_weights(len(y), b, rng, cluster).astype(float)
        cases = (w * y).sum(1)
        for al in ALPHAS:
            ref = r['logistic'].invite(al, w)
            places = al * w.sum(1)
            for m in METHODS:
                d = r[m].invite(al, w) - ref
                net = (w * y * d).sum(1)
                boot[m, al]['share'].append((w * np.clip(d, 0, None)).sum(1) / places)
                boot[m, al]['net'].append(net)
                boot[m, al]['capture_diff'].append(net / cases)
        done += b
    rows = []
    for (m, al), q in point.items():
        row = dict(task=TASK, model=m, alpha=float(al), places=float(q['places']), cases=float(q['cases']),
                   capture_new=float(q['capture_new']), capture_ref=float(q['capture_ref']), gain=float(q['gain']),
                   loss=float(q['loss']))
        for k in KEYS:
            v = np.concatenate(boot[m, al][k])
            row[k] = float(q[k])
            row[k + '_lo'], row[k + '_hi'] = np.quantile(v, [0.025, 0.975])
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / 'replacement/capacity_curve.csv', index=False)
    q = d[d.alpha.isin([0.05, 0.1, 0.2, 0.3])]
    print(q[['alpha', 'share', 'capture_diff', 'capture_diff_lo', 'capture_diff_hi']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
