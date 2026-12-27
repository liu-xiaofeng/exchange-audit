"""Split-sample fits: every method on 2 random halves of the
development participants, 10 times, full predictor set.

    python -m study.models.fit_halves --task nacc_dem --device cuda:0 [--models resnet] [--splits 1 2]

Scores of the evaluation sample go to <data>/scores_halves/<task>.<tag>.part.npz under keys
"<model>|<split>|<half>|<variant>". Variant "main" is the fit of the main analysis. Variant "seed" (splits 1 to 5,
first half) repeats it with a new seed and the same participants held out for early stopping.
With --by-unit the halves share no center, practice, region or sampling unit; scores go to <data>/scores_units and only
the "main" variant is fitted.
Finished keys are skipped, unless the rows, the predictors or the configurations have changed (study/models/rows.py).
"""
import argparse
import json
import os
import sys
import time

# As in the paper: 2 threads for the random halves and 4 for the halves of whole units. The regressions depend on it a little.
for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '4' if '--by-unit' in sys.argv else '2')
import numpy as np

from study.models.rows import bind
from study.models.zoo import FIT, load_task
from study.paths import DATA

PRED = DATA / 'scores_halves'
METHODS = ('logistic', 'logistic_rcs', 'boost', 'resnet', 'transformer', 'tabicl')
SEEDED = ('boost', 'resnet', 'transformer', 'tabicl')
SPLITS = 10
PRED_UNITS = DATA / 'scores_units'
UNIT_TASKS = {'nacc_dem': 'centers', 'nacc_faq': 'centers', 'ideas_amyloid': 'practices', 'gusto_mort': 'regions',
              'nhanes_mort': 'sampling units', 'meps_admit': 'sampling units'}


def halves(y, split):
    """2 halves of the development rows with the same number of events (to within 1)."""
    rng = np.random.default_rng(3800 + split)
    side = np.zeros(len(y), int)
    for value in (0, 1):
        rows = rng.permutation(np.flatnonzero(y == value))
        side[rows[len(rows) // 2:]] = 1
    return np.flatnonzero(side == 0), np.flatnonzero(side == 1)


def units(task, frame):
    """The unit of every development row. The task file of GUSTO-I does not hold the region: read it from the source."""
    dev = (frame.split == 'dev').to_numpy()
    if task != 'gusto_mort':
        return frame.cluster.to_numpy()[dev]
    import pyreadr
    raw = pyreadr.read_r(str(DATA / 'cache' / 'gusto' / 'gusto.rda'))['gusto']
    assert len(raw) == len(frame) and np.array_equal(raw['day30'].astype(int).to_numpy(), frame.y.to_numpy())
    assert np.array_equal(raw['age'].to_numpy(float), frame.x_age.to_numpy(float))
    region = raw['regl'].astype(int).to_numpy()
    assert not set(region[dev]) & set(region[~dev])
    return region[dev]


def unit_halves(y, unit, split):
    """2 halves that share no unit: units in random order, each to the half with fewer cases so far."""
    rng = np.random.default_rng(3900 + split)
    ids, code = np.unique(unit, return_inverse=True)
    cases = np.bincount(code, weights=y)
    side, total = np.zeros(len(ids), int), [0.0, 0.0]
    for u in rng.permutation(len(ids)):
        h = int(rng.integers(2)) if total[0] == total[1] else int(total[1] < total[0])
        side[u] = h
        total[h] += cases[u]
    return np.flatnonzero(side[code] == 0), np.flatnonzero(side[code] == 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--models', nargs='*', default=list(METHODS))
    p.add_argument('--splits', nargs='*', type=int, default=list(range(1, SPLITS + 1)))
    p.add_argument('--by-unit', action='store_true')
    a = p.parse_args()
    PRED = PRED_UNITS if a.by_unit else globals()['PRED']
    frame, meta = load_task(a.task)
    cols = meta['feature_sets']['full']
    cat = [c for c in meta.get('categorical', []) if c in cols]
    PRED.mkdir(parents=True, exist_ok=True)
    tag = '-'.join(a.models) + '.s' + '_'.join(map(str, a.splits))
    part = PRED / f'{a.task}.{tag}.part.npz'
    dev = frame[frame.split == 'dev'].reset_index(drop=True)
    test = frame[frame.split == 'test'].reset_index(drop=True)
    bind(part, dev, test, predictors=cols, categorical=cat)
    store = dict(np.load(part)) if part.exists() else {}
    yd = dev.y.to_numpy()
    unit = units(a.task, frame) if a.by_unit else None
    log = []
    for split in a.splits:
        for h, rows in enumerate(unit_halves(yd, unit, split) if a.by_unit else halves(yd, split)):
            for model in a.models:
                variants = ['main'] + (['seed'] if split <= 5 and h == 0 and model in SEEDED and not a.by_unit else [])
                for variant in variants:
                    key = f'{model}|{split}|{h}|{variant}'
                    if key in store:
                        continue
                    hold = 380000 + 10 * split + h                    # same held-out participants for every method
                    seed = 10 * split + h + (500 if variant == 'seed' else 0)
                    t0 = time.time()
                    s = FIT[model](dev.loc[rows, cols].reset_index(drop=True), yd[rows], test[cols], cat, seed=seed,
                                   device=a.device, groups=None, split_seed=hold)
                    if not np.isfinite(s).all():
                        raise ValueError(f'nonfinite scores for {key}')
                    store[key] = s.astype(np.float32)
                    log.append((key, round(time.time() - t0, 1)))
                    print(a.task, key, f'{time.time() - t0:.1f}s', flush=True)
            np.savez(part, **store)
    np.savez(part, **store)
    (PRED / f'{a.task}.{tag}.log.json').write_text(json.dumps(log))


if __name__ == '__main__':
    main()
