"""MEPS: the recurring cases on random halves by the reason for the stay. Aggregate outputs only.

    python -m study.meps.recurring_by_reason [--draws 2000]

The people who gain a place on both halves of a split, and those who lose one on both, are divided into people with only
stays reported as stays to give birth and people with at least one other stay (the target group). Panels 22 and 23, 20%
capacity, means over the 10 splits per 1,000 places. Rules: a single list, against the linear and against the spline
regression, and one list for each panel. Intervals use the resamples of study.audit.intervals, fitted models fixed.
Writes results/meps/recurring_by_reason.csv.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import numpy as np
import pandas as pd

from study.audit.core import Ranked, resampling_weights
from study.audit.intervals import directed
from study.meps.refit import panels
from study.meps.sensitivity import METHODS, people
from study.meps.training_outcome import SAMPLES
from study.models.fit_halves import SPLITS
from study.models.rows import load
from study.models.zoo import load_task
from study.paths import DATA, RESULTS

ALPHA, PRED = 0.20, DATA / 'scores_halves'
RULES = ('one list', 'one list per panel')
REFERENCES = ('logistic', 'logistic_rcs')


def split(job):
    """Cases per 1,000 places in 1 split: draws x (gained twice, lost twice) x (birth, target)."""
    rule, ref, method, k, draws = job
    s = people(SAMPLES[0])
    n = len(s['target'])
    frame, _ = load_task('meps_admit')
    g = panels(frame)[(frame.split == 'test').to_numpy()] if rule == RULES[1] else np.zeros(n, int)
    z = load(PRED.glob('meps_admit.*.part.npz'), frame[frame.split == 'test'].reset_index(drop=True))
    r = {(m, h): Ranked(z[f'{m}|{k}|{h}|main'], g) for h in (0, 1) for m in (ref, method)}
    Y = np.stack([s['birth'], s['target']], 1).astype(float)
    case = np.flatnonzero(Y.any(1))
    assert not Y.all(1).any()
    rng, out, done = np.random.default_rng(37), [], 0
    while done < draws + 1:                                     # the first is the sample itself
        w = np.ones((1, n)) if done == 0 else resampling_weights(n, min(50, draws + 1 - done), rng, s['cluster']).astype(float)
        done += len(w)
        up, down, _ = directed(*(r[m, h].invite(ALPHA, w)[:, case] for h in (0, 1) for m in (ref, method)))
        v = w[:, case]
        out.append(1000 * np.stack([(v * up) @ Y[case], (v * down) @ Y[case]], 1) / (ALPHA * w.sum(1))[:, None, None])
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--draws', type=int, default=2000)
    p.add_argument('--workers', type=int, default=12)
    a = p.parse_args()
    sets = [(RULES[0], ref, m) for ref in REFERENCES for m in METHODS] + [(RULES[1], 'logistic', m) for m in METHODS]
    with ProcessPoolExecutor(a.workers) as ex:
        z = list(ex.map(split, [(*q, k, a.draws) for q in sets for k in range(1, SPLITS + 1)]))
    rows = []
    for i, (rule, ref, m) in enumerate(sets):
        x = np.stack(z[SPLITS * i:SPLITS * (i + 1)])            # split x draw x (gained, lost) x (birth, target)
        one, x = x[:, 0], x.mean(0)
        net = x[:, 0] - x[:, 1]
        row = dict(rule=rule, reference=ref, model=m, draws=a.draws, birth_share_net=100 * net[0, 0] / net[0].sum(),
                   birth_share_gained=100 * x[0, 0, 0] / x[0, 0].sum(), birth_share_lost=100 * x[0, 1, 0] / x[0, 1].sum(),
                   splits_birth_larger=int((one[:, 0, 0] - one[:, 1, 0] > one[:, 0, 1] - one[:, 1, 1]).sum()))
        for name, v in (('birth_gained', x[:, 0, 0]), ('birth_lost', x[:, 1, 0]), ('birth_net', net[:, 0]), ('target_gained', x[:, 0, 1]),
                        ('target_lost', x[:, 1, 1]), ('target_net', net[:, 1]), ('all_gained', x[:, 0].sum(1)), ('all_lost', x[:, 1].sum(1)),
                        ('all_net', net.sum(1)), ('birth_less_target', net[:, 0] - net[:, 1])):
            lo, hi = np.quantile(v[1:], [0.025, 0.975])
            row.update({name: v[0], name + '_lo': lo, name + '_hi': hi})
        rows.append(row)
    d = pd.DataFrame(rows)
    old = pd.read_csv(RESULTS / 'recurrence/intervals.csv').query("task == 'meps_admit'").set_index('model')
    new = d[(d.rule == RULES[0]) & (d.reference == 'logistic')].set_index('model').loc[old.index]
    if a.draws == int(old.draws.iloc[0]):
        for e in ('', '_lo', '_hi'):
            np.testing.assert_allclose(new['all_net' + e], old['net_per1000' + e], atol=1e-8)
        print('net cases and both ends of their intervals agree with results/recurrence/intervals.csv')
    d.to_csv(RESULTS / 'meps/recurring_by_reason.csv', index=False)
    print(d.round(2).set_index(['rule', 'reference', 'model']).T.to_string())


if __name__ == '__main__':
    main()
