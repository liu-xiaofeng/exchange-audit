"""The four lists among everyone who is eligible in NACC. Aggregate outputs only.

    python -m study.audit.pool_recurrence --fit --device cuda:0 [--worker 0 --workers 10]
    python -m study.audit.pool_recurrence [--draws 2000]

The lists of the main analysis rank the evaluation participants with a diagnosis recorded in the 5-year window. A clinic ranks
everyone who is eligible at baseline. The models of the 10 splits, and those developed on all participants, are fitted again
and score every eligible participant of the evaluation centers. 20% of places are allocated within stage, within center and
stage, or in a single list. Cases are counted among participants with a recorded outcome and nothing is assumed about the
others. How often people with and without a recorded outcome lose their place twice is compared among those on both current
lists, and the places lost twice are divided by the reason for a missing outcome when the baseline file has them (follow_up).
Centers are resampled, fitted models fixed. Scores go to <data>/scores_pool, aggregates to
results/recurrence/all_eligible.csv (four lists) and results/replacement/allocation_rules.csv (full development).
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '4')
import numpy as np
import pandas as pd

from study.audit.candidate_pool import stored
from study.audit.core import Ranked, resampling_weights
from study.audit.intervals import directed
from study.models.fit_halves import SPLITS, halves
from study.models.rows import bind, load as read
from study.models.zoo import FIT, load_task
from study.paths import DATA, NACC, RESULTS

ALPHA = 0.20
METHODS = ('boost', 'resnet', 'transformer', 'tabicl')
PRED = DATA / 'scores_pool'
REASONS = ('died', 'open', 'later', 'none')          # why an outcome is not recorded, see docs/data.md


def sample():
    """Development participants, every eligible participant of the evaluation centers, and who has a recorded outcome."""
    frame, meta = load_task('nacc_dem')
    cols = meta['feature_sets']['full']
    dev = frame[frame.split == 'dev'].reset_index(drop=True)
    ev = frame[frame.split == 'test'].reset_index(drop=True)
    d = pd.read_pickle(NACC)
    pool = d[d.dx0.isin([0, 1]) & d.new_site].reset_index(drop=True)
    x = pool[['age', 'female', 'dx0', 'x', 'education', 'mmse0', 'moca0', 'faq0']].astype(float)
    x.columns = cols
    known = pool.dem60.notna().to_numpy()
    assert np.allclose(ev[cols].to_numpy(float), x[known].to_numpy(float), equal_nan=True) and len(ev) == known.sum()
    y = np.where(known, pool.dem60.to_numpy(float), 0.0)            # counted only where known
    group = {'within stage': pd.factorize(pd.MultiIndex.from_arrays([pool.dx0, pool.x]))[0],
             'within center and stage': pd.factorize(pd.MultiIndex.from_arrays([pool.site, pool.dx0, pool.x]))[0],
             'single list': np.zeros(len(pool), int)}
    reason = np.stack([pool.follow_up == k for k in REASONS], 1).astype(float) if 'follow_up' in pool else np.zeros((len(pool), 0))
    return dev, cols, x, y, known, group, pd.factorize(pool.site)[0], reason


def fit(a):
    dev, cols, x, *_ = sample()
    yd = dev.y.to_numpy()
    PRED.mkdir(parents=True, exist_ok=True)
    out = PRED / f'part{a.worker:02d}of{a.workers:02d}.npz'
    bind(out, dev, x, predictors=cols)
    store = dict(np.load(out)) if out.exists() else {}
    jobs = [(m, k, h) for m in ('logistic', *METHODS) for k in range(1, SPLITS + 1) for h in (0, 1)] + [(m, 0, 0) for m in ('logistic', *METHODS)]
    for m, k, h in jobs[a.worker::a.workers]:
        key, t0 = f'{m}|{k}|{h}', time.time()
        if key in store:
            continue
        if k == 0:
            s = FIT[m](dev[cols], yd, x, [], seed=0, device=a.device, groups=np.arange(len(dev)))
        else:
            rows = halves(yd, k)[h]
            s = FIT[m](dev.loc[rows, cols].reset_index(drop=True), yd[rows], x, [], seed=10 * k + h, device=a.device, groups=None, split_seed=380000 + 10 * k + h)
        assert np.isfinite(s).all()
        store[key] = s.astype(np.float32)
        np.savez(out, **store)
        print('fit', key, f'{time.time() - t0:.0f}s', flush=True)


def load(x):
    s = read(PRED.glob('part*.npz'), x)
    assert len(s) == 5 * (2 * SPLITS + 1)
    return s


def differences(s, known, stage):
    """Largest share of places that differs from the stored lists among the participants with a recorded outcome."""
    frame, _ = load_task('nacc_dem')
    old = read((DATA / 'scores_halves').glob('nacc_dem.*.part.npz'), frame[frame.split == 'test'].reset_index(drop=True))
    gap = {}
    for m in ('logistic', *METHODS):
        v = []
        for k in range(SPLITS + 1):
            for h in (0, 1) if k else (0,):
                ref = old[f'{m}|{k}|{h}|main'] if k else stored(m)
                d = Ranked(s[f'{m}|{k}|{h}'][known], stage[known]).invite(ALPHA) - Ranked(ref, stage[known]).invite(ALPHA)
                v.append(100 * np.clip(d, 0, None).sum() / (ALPHA * known.sum()))
        gap[m] = max(v)
    return gap


def rates(recorded, recorded_lost, unrecorded, unrecorded_lost):
    """Of the people on both current lists, the percentage who lose their place twice, with and without a recorded outcome, and the difference."""
    with np.errstate(invalid='ignore', divide='ignore'):
        a, b = 100 * recorded_lost / recorded, 100 * unrecorded_lost / unrecorded
    return a, b, b - a


def audit(job):
    design, method, draws = job
    _, _, x, y, known, group, center, reason = sample()
    s = load(x)
    use = known if design.startswith('recorded') else np.ones(len(y), bool)
    g, yy, un, cl, why = group[design.split(', ')[1]][use], y[use], (~known[use]).astype(float), center[use], reason[use]
    r = {(m, k, h): Ranked(s[f'{m}|{k}|{h}'][use], g) for m in ('logistic', method) for k in range(SPLITS + 1) for h in ((0, 1) if k else (0,))}
    rng, done, halves_, full = np.random.default_rng(37), 0, [], []
    while done < draws + 1:
        w = np.ones((1, len(yy))) if done == 0 else resampling_weights(len(yy), min(50, draws + 1 - done), rng, cl).astype(float)
        done += len(w)
        total, parts = np.zeros((11, len(w))), np.zeros((len(w), why.shape[1]))
        for k in range(1, SPLITS + 1):
            a1, b1, a2, b2 = (r[m, k, h].invite(ALPHA, w) for h in (0, 1) for m in ('logistic', method))
            up, down, opp = directed(a1, b1, a2, b2)
            total += np.stack([(w * (np.abs(b1 - a1) + np.abs(b2 - a2))).sum(-1) / 4, (w * (up + down)).sum(-1) / 2, (w * opp).sum(-1) / 2,
                               (w * up).sum(-1), (w * down).sum(-1), (w * yy * up).sum(-1), (w * yy * down).sum(-1), (w * un * up).sum(-1), (w * un * down).sum(-1),
                               *((w * v * np.minimum(a1, a2)).sum(-1) for v in (1, un))])
            parts += (w * down) @ why
        places = ALPHA * w.sum(-1) * SPLITS
        moved, same, opposite, gw, lw, gain, loss, gu, lu, cw, cu = total           # cw: places on both current lists, cu: of people without an outcome
        halves_.append(np.stack([100 * moved / places, 100 * same / moved, 100 * opposite / moved, 100 * (same - opposite) / moved, 1000 * (gain - loss) / places,
                                 1000 * gw / places, 1000 * lw / places, 1000 * gain / places, 1000 * loss / places, 100 * gu / gw, 100 * lu / lw,
                                 100 * cu / cw, 100 * lu / lw - 100 * cu / cw, *rates(cw - cu, lw - lu, cu, lu), *(100 * parts.T / lw)]))
        a0, b0 = r['logistic', 0, 0].invite(ALPHA, w), r[method, 0, 0].invite(ALPHA, w)
        d = b0 - a0
        full.append(np.stack([100 * (w * np.clip(d, 0, None)).sum(-1) / (ALPHA * w.sum(-1)), (w * yy * d).sum(-1), 100 * (w * yy * d).sum(-1) / (w * yy).sum(-1),
                              100 * (w * yy * a0).sum(-1) / (w * yy).sum(-1), 100 * (w * un * b0).sum(-1) / (w * b0).sum(-1)]))
    out = []
    for names, z in ((('moved', 'same_share', 'opposite_share', 'difference', 'net_recorded', 'gained_twice', 'lost_twice', 'cases_gained_twice', 'cases_lost_twice',
                       'gained_unrecorded', 'lost_unrecorded', 'current_unrecorded', 'lost_less_current', 'recorded_who_lose', 'unrecorded_who_lose', 'who_lose_difference',
                       *(f'lost_{k}' for k in REASONS[:why.shape[1]])),
                      np.concatenate(halves_, 1)),
                     (('moved', 'net_recorded', 'capture_diff', 'capture_ref', 'to_unrecorded'), np.concatenate(full, 1))):
        row = dict(design=design, model=method, people=int(use.sum()), places=ALPHA * use.sum(), cases_recorded=int(yy.sum()))
        for n, v in zip(names, z):
            row.update({n: v[0], n + '_lo': np.quantile(v[1:], 0.025), n + '_hi': np.quantile(v[1:], 0.975)})
        out.append(row)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fit', action='store_true')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    if a.fit:
        fit(a)
    else:
        _, _, x, _, known, group, *_ = sample()
        gap = differences(load(x), known, group['within stage'])
        print('largest share of places that differ from the stored lists (%)', {k: round(float(v), 3) for k, v in gap.items()})
        jobs = [(f'{who}, {rule}', m, a.draws) for who in ('recorded outcome', 'all eligible') for rule in group for m in METHODS]
        with ProcessPoolExecutor(12) as ex:
            res = list(ex.map(audit, jobs))
        pd.set_option('display.width', 250, 'display.max_columns', 60)
        for k, name in enumerate(('recurrence/all_eligible', 'replacement/allocation_rules')):
            d = pd.DataFrame([r[k] for r in res])
            if k == 0:
                d['differs_from_stored'] = d.model.map(gap)
            d.to_csv(RESULTS / f'{name}.csv', index=False)
            print(d[[c for c in d if not c.endswith(('_lo', '_hi'))]].round(1).to_string(index=False))


if __name__ == '__main__':
    main()
