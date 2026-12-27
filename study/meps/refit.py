"""MEPS refits: 2 development periods, and models without total expenditure.

    python -m study.meps.refit --what era --device cuda:0 [--models boost]
    python -m study.meps.refit --what noexp --device cuda:1

Scores of panels 22 and 23 (task file order) followed by Panel 24 go to <data>/scores_meps/<what>.<models>.npz
under "<period>|<training outcome>|<model>". Finished keys are skipped.
"""
import argparse
import os
import time

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '4')
import numpy as np
import pandas as pd

from study.models.rows import bind, load
from study.models.zoo import FIT, load_task
from study.paths import DATA, RESULTS

PRED = DATA / 'scores_meps'
TASK = {'any': 'meps_admit', 'other': 'meps_other'}
MODELS = ('logistic', 'logistic_rcs', 'boost', 'resnet', 'transformer', 'tabicl')
PERIODS = {'13-16': (13, 16), '18-21': (18, 21), '13-17': (13, 17), '17-21': (17, 21)}
EXPENDITURE = 'x_log1p_total_expenditure'


def panels(frame):
    """Panel of every row: the task file is ordered by panel. Checked against the case counts of each panel."""
    q = pd.read_csv(RESULTS / 'meps/stays_by_reason.csv')
    panel = np.repeat(q.panel.to_numpy(int), q.people.to_numpy(int))
    assert len(panel) == len(frame) and np.array_equal(panel <= 21, (frame.split == 'dev').to_numpy())
    for r in q.itertuples():
        assert int(frame.y.to_numpy()[panel == r.panel].sum()) == r.cases
    return panel


def both_outcomes():
    """Panels 13 to 23 with both training outcomes. The 2 task files must hold the same people in the same order."""
    any_, other = (load_task(task)[0].reset_index(drop=True) for task in TASK.values())
    if not any_.drop(columns='y').equals(other.drop(columns='y')):
        raise SystemExit('meps_admit and meps_other differ in their predictors or in the order of their rows. Build both again (make data).')
    return any_.assign(target=other.y.to_numpy())


def rows():
    """The rows behind a score file: panels 13 to 23 with both training outcomes, and Panel 24."""
    return both_outcomes(), pd.read_pickle(DATA / 'tasks' / 'meps_p24.pkl')


def stored(what):
    """Scores of panels 22 and 23 followed by Panel 24, checked against both sets of rows."""
    both, new = rows()
    return load(PRED.glob(f'{what}.*.npz'), new, both)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--what', choices=('era', 'noexp'), required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--models', nargs='*', default=list(MODELS))
    a = p.parse_args()
    PRED.mkdir(parents=True, exist_ok=True)
    out = PRED / f'{a.what}.{"-".join(a.models)}.npz'
    both, new = rows()
    panel = panels(both)
    metas = [load_task(task)[1] for task in TASK.values()]
    bind(out, both, new, predictors=[m['feature_sets']['full'] for m in metas], categorical=[m.get('categorical', []) for m in metas])
    store = dict(np.load(out)) if out.exists() else {}
    periods = PERIODS if a.what == 'era' else {'13-21': (13, 21)}
    for period, (lo, hi) in periods.items():
        use = np.flatnonzero((panel >= lo) & (panel <= hi))
        for outcome, task in TASK.items():
            frame, meta = load_task(task)
            cols = [c for c in meta['feature_sets']['full'] if a.what == 'era' or c != EXPENDITURE]
            cat = [c for c in meta.get('categorical', []) if c in cols]
            x = pd.concat([frame.loc[(frame.split == 'test').to_numpy(), cols], new[cols]], ignore_index=True)
            dev = frame.iloc[use].reset_index(drop=True)
            for m in a.models:
                key = f'{period}|{outcome}|{m}'
                if key in store:
                    continue
                t0 = time.time()
                s = FIT[m](dev[cols], dev.y.to_numpy(), x, cat, seed=0, device=a.device, groups=np.arange(len(dev)))
                assert np.isfinite(s).all()
                store[key] = s.astype(np.float32)
                np.savez(out, **store)
                print(a.what, key, len(dev), f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
