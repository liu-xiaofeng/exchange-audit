"""MEPS: women and men, the joint restriction in time, Panel 24 scored alone, cases gained and lost.

    python -m study.meps.checks [--draws 2000]

Aggregate outputs only. Writes results/meps/women_and_men.csv, meps/time_limits.csv (no expenditure among the predictors, and
only target stays that began after round 3), meps/panel24_alone.csv, meps/gained_and_lost.csv and recurrence/new_seeds.csv.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

for v_ in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v_, '1')
import numpy as np
import pandas as pd

from study.audit.core import Ranked
from study.meps.training_outcome import METHODS, P, SAMPLES, T, Store, run, sample, summary
from study.models.rows import load
from study.paths import WORK

A, O = ('any', 'logistic'), ('other', 'logistic')


def contrasts(q, outcome, scale):
    """The 2 changes to the regression trained on any stay, and their difference."""
    f = (lambda k: q.reached(k, outcome)) if scale == 1 else (lambda k: q.capture(k, outcome))
    train = f(O) - f(A)
    method = np.mean([f(('any', m)) - f(A) for m in METHODS], axis=0)
    return {'training outcome': train, 'method, mean of 4': method, 'difference': train - method}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    with ProcessPoolExecutor(4) as ex:
        st = [Store(o) for o in ex.map(run, [(s, src, 0.20, a.draws) for s in SAMPLES for src in ('stored', 'noexp')])]
    who, joint = [], []
    for q in (s for s in st if s.source == 'stored'):
        for o, label in (('target', 'all'), ('women_target', 'women'), ('men_target', 'men')):
            for name, v in contrasts(q, o, 1).items():
                w = contrasts(q, o, 100)[name]
                who.append(dict(sample=q.sample, models=q.source, who=label, cases=q.c[q.names.index(o)], change=name,
                                reached_ref=q.reached(A, o)[0], reached_train=q.reached(O, o)[0], **summary(v, 1, 'cases_'), **summary(w, 100, 'points_')))
    o = 'after3_target'
    for q in (s for s in st if s.source == 'noexp'):
        cap = lambda tg, m: q.capture((tg, m), o)
        for ref in ('logistic', 'logistic_rcs'):
            train = cap('other', ref) - cap('any', ref)
            method = np.mean([cap('any', m) - cap('any', ref) for m in METHODS], axis=0)
            again = np.mean([cap('other', m) - cap('other', ref) for m in METHODS], axis=0)
            for name, v in {'training outcome': train, 'method, mean of 4': method, 'difference': train - method, 'all on the target': again}.items():
                joint.append(dict(sample=q.sample, models=q.source, reference=ref, outcome=o, cases=q.c[q.names.index(o)], change=name,
                                  net=v[0] * q.c[q.names.index(o)], **summary(v, 100)))
    who, joint = pd.DataFrame(who), pd.DataFrame(joint)
    who.to_csv(T / 'meps/women_and_men.csv', index=False)
    joint.to_csv(T / 'meps/time_limits.csv', index=False)
    gross, alone = [], []
    for s in SAMPLES:
        y, names, _, sc = sample(s, 'stored')
        birth, target, any_ = (y[:, names.index(k)] for k in ('birth', 'target', 'any'))
        g = np.zeros(len(y), int)
        inv = {k: Ranked(v, g).invite(0.20) for k, v in sc.items()}
        for new, name in [(('any', m), m) for m in METHODS] + [(O, 'training outcome')]:
            d = inv[new] - inv[A]
            up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
            gross.append(dict(sample=s, change=name, places=inv[A].sum(), moved=up.sum(), gained=up @ any_, gained_birth=up @ birth, gained_target=up @ target,
                              lost=dn @ any_, lost_birth=dn @ birth, lost_target=dn @ target))
        if s == SAMPLES[1]:
            new = pd.read_pickle(P / 'tasks' / 'meps_p24.pkl')
            for tg in ('any', 'other'):
                f = P / 'scores_panel24' / f'alone_tabicl_{tg}.npz'
                if not f.exists():
                    print('not yet scored alone:', tg)
                    continue
                v = Ranked(load([f], new)['score'], g).invite(0.20)
                w = inv[tg, 'tabicl']
                alone.append(dict(trained_on=tg, places=w.sum(), places_that_differ=np.clip(v - w, 0, None).sum(), any_batch=w @ any_, any_alone=v @ any_,
                                  target_batch=w @ target, target_alone=v @ target))
    gross = pd.DataFrame(gross)
    gross.to_csv(T / 'meps/gained_and_lost.csv', index=False)
    if alone:
        pd.DataFrame(alone).to_csv(T / 'meps/panel24_alone.csv', index=False)
    split = pd.read_csv(WORK / 'split.csv')
    seed = split[(split.kind == 'seed') & np.isclose(split.alpha, 0.20)].groupby(['task', 'model']).share.median().unstack()
    (100 * seed).to_csv(T / 'recurrence/new_seeds.csv')
    pd.set_option('display.width', 250)
    print(who.round(2).to_string(index=False)); print(joint.round(2).to_string(index=False)); print(gross.round(1).to_string(index=False))
    print(pd.DataFrame(alone).round(2).to_string(index=False)); print((100 * seed).median().round(2))


if __name__ == '__main__':
    main()
