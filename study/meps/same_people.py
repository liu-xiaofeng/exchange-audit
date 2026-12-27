"""MEPS: people who lose, or gain, a place with the models of both calendar periods.

    python -m study.meps.same_people [--draws 2000]

Linear logistic regression trained on any stay (original) and on the target (retrained), developed separately on panels
13 to 16 and on panels 18 to 21, 20% capacity in a single list of all adults. Target cases by sex and age. Of those on both
original lists: how many lose their place with the models of the first period, of the second, and of both. Of those on
neither original list: how many gain one. Paired resamples of sampling units, fitted models fixed. Aggregate outputs only.
Writes results/meps/same_people.csv.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import numpy as np
import pandas as pd

from study.audit.core import Ranked, resampling_weights
from study.meps.sex_and_age import ALPHA, ERAS, GROUPS, LIMIT
from study.meps.refit import stored
from study.meps.training_outcome import SAMPLES, sample
from study.models.zoo import load_task
from study.paths import DATA, RESULTS

COUNTS = ('on_both', 'lost_first', 'lost_second', 'lost_both', 'on_neither', 'gained_first', 'gained_second', 'gained_both')


def follow(a1, b1, a2, b2):
    """Expected indicator of each count. a: original list, b: retrained list, 1 and 2: periods. Exact for whole places."""
    both, neither = np.minimum(a1, a2), 1 - np.maximum(a1, a2)
    l1, l2 = np.clip(both - b1, 0, None), np.clip(both - b2, 0, None)
    g1, g2 = np.clip(neither - (1 - b1), 0, None), np.clip(neither - (1 - b2), 0, None)
    return np.stack([both, l1, l2, np.minimum(l1, l2), neither, g1, g2, np.minimum(g1, g2)])


def run(job):
    name, draws = job
    y, names, cluster, _ = sample(name, 'stored')
    frame, _ = load_task('meps_admit')
    test = frame[frame.split == 'test'].reset_index(drop=True)
    t = test if name == SAMPLES[0] else pd.read_pickle(DATA / 'tasks' / 'meps_p24.pkl')
    part = slice(0, len(test)) if name == SAMPLES[0] else slice(len(test), None)
    w1, age = t.x_female.to_numpy() == 1, t.x_age.to_numpy(float)
    assert len(t) == len(y) and age.min() >= 18
    member = np.column_stack([np.ones(len(y), bool), w1, w1 & (age < LIMIT), w1 & (age >= LIMIT), ~w1]).astype(float)
    Y = member * y[:, [names.index('target')]]
    q = stored('era')
    one = np.zeros(len(y), int)
    lists = [Ranked(q[f'{e}|{outcome}|logistic'][part], one) for e in ERAS for outcome in ('any', 'other')]
    u = [v.invite(ALPHA) for v in lists]
    fractional = np.any([(x > 0) & (x < 1) for x in u], axis=0).astype(float) @ Y
    rng, done, store = np.random.default_rng(37), 0, []
    while done < draws + 1:
        w = np.ones((1, len(y))) if done == 0 else resampling_weights(len(y), min(50, draws + 1 - done), rng, cluster).astype(float)
        done += len(w)
        store.append((w * follow(*(v.invite(ALPHA, w) for v in lists))) @ Y)       # count, draw, group
    z = np.concatenate(store, 1)
    lo, hi = np.quantile(z[:, 1:], [0.025, 0.975], axis=1)
    rows = []
    for g, group in enumerate(GROUPS):
        r = dict(sample=name, group=group, cases=int(Y[:, g].sum()), fractional=int(fractional[g]))
        for k, c in enumerate(COUNTS):
            r.update({c: z[k, 0, g], f'{c}_lo': lo[k, g], f'{c}_hi': hi[k, g]})
        rows.append(r)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    with ProcessPoolExecutor(2) as ex:
        d = pd.DataFrame(sum(ex.map(run, [(s, a.draws) for s in SAMPLES]), []))
    d.to_csv(RESULTS / 'meps/same_people.csv', index=False)
    pd.set_option('display.width', 250)
    print(d[['sample', 'group', 'cases', 'fractional', *COUNTS]].round(2).to_string(index=False))
    print(d[['sample', 'group', 'lost_both', 'lost_both_lo', 'lost_both_hi', 'gained_both', 'gained_both_lo', 'gained_both_hi']].round(1).to_string(index=False))


if __name__ == '__main__':
    main()
