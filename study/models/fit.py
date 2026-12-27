"""Fit the fixed model zoo on one task and store evaluation scores.

    python -m study.models.fit --task nacc_dem --device cuda:0

Scores are written to <data>/scores/<task>.<models>.part.npz under keys "<feature set>|<model>|<rep>". The audits read
every part of a task, so models can be fitted in separate processes.
rep 0 uses the development sample as it is. rep r > 0 refits on a bootstrap resample of the development
participants with a new seed. Finished keys are skipped, so the command can be repeated, unless the rows, the
predictors or the configurations have changed (study/models/rows.py).
"""
import argparse
import json
import os
import time

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '4')
import numpy as np

from study.models.rows import bind
from study.models.zoo import FIT, MODELS, REFITS, load_task
from study.paths import DATA

PRED = DATA / 'scores'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--models', nargs='*', default=list(MODELS))
    p.add_argument('--sets', nargs='*')
    p.add_argument('--no-refits', action='store_true')
    p.add_argument('--reps', nargs='*', type=int, help='only these repetitions (for parallel processes)')
    a = p.parse_args()
    frame, meta = load_task(a.task)
    PRED.mkdir(parents=True, exist_ok=True)
    tag = '-'.join(a.models) + ('.r' + '_'.join(map(str, a.reps)) if a.reps else '')
    part = PRED / f'{a.task}.{tag}.part.npz'
    dev = frame[frame.split == 'dev'].reset_index(drop=True)
    test = frame[frame.split == 'test'].reset_index(drop=True)
    bind(part, dev, test, predictors=meta['feature_sets'], categorical=meta.get('categorical', []))
    store = dict(np.load(part)) if part.exists() else {}
    yd = dev.y.to_numpy()
    log = []
    notes_file = PRED / f'{a.task}.{tag}.notes.json'
    notes = json.loads(notes_file.read_text()) if notes_file.exists() else {}
    for fs, cols in meta['feature_sets'].items():
        if a.sets and fs not in a.sets:
            continue
        cat = [c for c in meta.get('categorical', []) if c in cols]
        for model in a.models:
            reps = [0] if a.no_refits else range(REFITS[model] + 1)
            if model == 'boost_cv' and fs != list(meta['feature_sets'])[-1] and fs != 'full':
                continue
            for r in reps:
                if a.reps and r not in a.reps:
                    continue
                key = f'{fs}|{model}|{r}'
                if key in store:
                    continue
                if r == 0:
                    rows = np.arange(len(dev))
                else:
                    rows = np.random.default_rng(3700 + r).integers(0, len(dev), len(dev))
                t0 = time.time()
                info = {}
                s = FIT[model](dev.loc[rows, cols].reset_index(drop=True), yd[rows], test[cols], cat, seed=r,
                               device=a.device, groups=rows, info=info)
                if info:
                    notes[key] = info
                if not np.isfinite(s).all():
                    raise ValueError(f'nonfinite scores for {key}')
                store[key] = s.astype(np.float32)
                log.append((key, round(time.time() - t0, 1)))
                print(a.task, key, f'{time.time() - t0:.1f}s', flush=True)
                np.savez(part, **store)
    np.savez(part, **store)
    (PRED / f'{a.task}.{tag}.log.json').write_text(json.dumps(log))
    if notes:
        notes_file.write_text(json.dumps(notes, indent=1))


if __name__ == '__main__':
    main()
