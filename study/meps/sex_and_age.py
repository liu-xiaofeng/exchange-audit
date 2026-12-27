"""MEPS: age of the women whose place changes. Aggregate outputs only.

    python -m study.meps.sex_and_age [--draws 2000]

Target cases reached at 20% capacity in a single list by linear logistic regression trained on the target, against
(1) the same regression trained on any stay and (2) the 4 methods trained on any stay (mean), by sex and age.
Full: models developed on panels 13 to 21. Recurring: net target cases among the moves made both by the models of
panels 13 to 16 and by those of panels 18 to 21. Paired resamples of sampling units, fitted models fixed.
Writes results/meps/sex_and_age.csv and meps/retraining_exchange.csv.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import numpy as np
import pandas as pd

from study.audit.core import Ranked, resampling_weights
from study.meps.refit import stored
from study.meps.training_outcome import METHODS, SAMPLES, sample
from study.models.zoo import load_task
from study.audit.intervals import directed
from study.paths import DATA, RESULTS

P = DATA
ALPHA, ERAS, LIMIT = 0.20, ('13-16', '18-21'), 45
GROUPS = ('all', 'women', 'women 18-44', 'women 45+', 'men')
NEW, REFS = ('other', 'logistic'), (('any', 'logistic'), *(('any', m) for m in METHODS))


def run(job):
    name, draws = job
    y, names, cluster, s = sample(name, 'stored')
    frame, _ = load_task('meps_admit')
    test = frame[frame.split == 'test'].reset_index(drop=True)
    t = test if name == SAMPLES[0] else pd.read_pickle(P / 'tasks' / 'meps_p24.pkl')
    part = slice(0, len(test)) if name == SAMPLES[0] else slice(len(test), None)
    w1, age = t.x_female.to_numpy() == 1, t.x_age.to_numpy(float)
    assert len(t) == len(y) and age.min() >= 18
    member = np.column_stack([np.ones(len(y), bool), w1, w1 & (age < LIMIT), w1 & (age >= LIMIT), ~w1]).astype(float)
    Y = member * y[:, [names.index('target')]]
    q = stored('era')
    one = np.zeros(len(y), int)
    full = {k: Ranked(s[k], one) for k in (NEW, *REFS)}
    era = {(e, k): Ranked(q[f'{e}|{k[0]}|{k[1]}'][part], one) for e in ERAS for k in (NEW, *REFS)}
    rng, done, store = np.random.default_rng(37), 0, []
    while done < draws + 1:
        w = np.ones((1, len(y))) if done == 0 else resampling_weights(len(y), min(50, draws + 1 - done), rng, cluster).astype(float)
        done += len(w)
        F = {k: v.invite(ALPHA, w) for k, v in full.items()}
        E = {k: v.invite(ALPHA, w) for k, v in era.items()}
        out = []
        for ref in REFS:
            up, down, _ = directed(E[ERAS[0], ref], E[ERAS[0], NEW], E[ERAS[1], ref], E[ERAS[1], NEW])
            out.append(np.stack([(w * (F[NEW] - F[ref])) @ Y, (w * (up - down)) @ Y]))
        out = np.stack(out)
        store.append(np.stack([out[0], out[1:].mean(0)]))                # reference, part, draw, group
    z = np.concatenate(store, 2)
    u = {k: v.invite(ALPHA) for k, v in full.items()}
    rows = []
    for i, ref in enumerate(('regression trained on any stay', 'mean of the 4 methods trained on any stay')):
        ks = REFS[:1] if i == 0 else REFS[1:]
        for j, what in enumerate(('full', 'recurring')):
            for g, group in enumerate(GROUPS):
                lo, hi = np.quantile(z[i, j, 1:, g], [0.025, 0.975])
                rows.append(dict(sample=name, reference=ref, part=what, group=group, people=int(member[:, g].sum()), cases=int(Y[:, g].sum()),
                                 reached_ref=np.mean([u[k] @ Y[:, g] for k in ks]), reached_new=u[NEW] @ Y[:, g],
                                 places_ref=np.mean([u[k] @ member[:, g] for k in ks]), places_new=u[NEW] @ member[:, g],
                                 net=z[i, j, 0, g], net_lo=lo, net_hi=hi))
    d = u[NEW] - u[REFS[0]]
    ex = dict(sample=name, places=ALPHA * len(y), moved=np.clip(d, 0, None).sum(), target_gained=np.clip(d, 0, None) @ Y[:, 0], target_lost=np.clip(-d, 0, None) @ Y[:, 0])
    return rows, ex


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    with ProcessPoolExecutor(2) as ex:
        rows, moved = zip(*ex.map(run, [(s, a.draws) for s in SAMPLES]))
    d, m = pd.DataFrame(sum(rows, [])), pd.DataFrame(moved)
    d.to_csv(RESULTS / 'meps/sex_and_age.csv', index=False)
    m.to_csv(RESULTS / 'meps/retraining_exchange.csv', index=False)
    pd.set_option('display.width', 250)
    print(d.round(1).to_string(index=False)); print(m.round(1).to_string(index=False))


if __name__ == '__main__':
    main()
