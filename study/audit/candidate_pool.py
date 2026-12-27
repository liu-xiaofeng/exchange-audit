"""Candidates for places in NACC, and rules of allocation. Aggregate outputs only.

    python -m study.audit.candidate_pool [--device cuda:0] [--draws 2000]

The main analysis ranks the evaluation participants who have a diagnosis in the 5-year window. A clinic
that allocates places at baseline ranks everyone who is eligible then. Here the models of the main
analysis are refitted exactly as before and score every baseline-eligible participant of the evaluation
centers. 20% are invited (a) among participants with a recorded outcome, within stage (the main analysis),
(b) among all eligible participants, within stage, (c) among all eligible participants, within center and
stage. Cases reached are counted among participants with a recorded outcome. Nothing is assumed about the
others. Centers are resampled. Reads <data>/cohorts/nacc_baseline.pkl, described in docs/data.md. Writes results/replacement/candidate_pool.csv.
"""
import argparse
import os

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '4')
import numpy as np
import pandas as pd

from study.audit.core import Ranked, resampling_weights
from study.audit.replacement import scores as stored_scores
from study.models.zoo import FIT, load_task
from study.paths import NACC, RESULTS

ALPHA = 0.20
REFERENCE = 'logistic'
METHODS = ('logistic', 'logistic_rcs', 'boost', 'resnet', 'transformer', 'tabicl')


def stored(model):
    return stored_scores('nacc_dem')[f'full|{model}|0']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    frame, meta = load_task('nacc_dem')
    cols = meta['feature_sets']['full']
    dev = frame[frame.split == 'dev'].reset_index(drop=True)
    ev = frame[frame.split == 'test'].reset_index(drop=True)
    d = pd.read_pickle(NACC)
    pool = d[d.dx0.isin([0, 1]) & d.new_site].reset_index(drop=True)
    x = pool[['age', 'female', 'dx0', 'x', 'education', 'mmse0', 'moca0', 'faq0']].astype(float)
    x.columns = cols
    known = pool.dem60.notna().to_numpy()
    y = np.where(known, pool.dem60.to_numpy(float), 0.0)            # used only where known
    assert np.allclose(ev[cols].to_numpy(float), x[known].to_numpy(float), equal_nan=True) and len(ev) == known.sum()
    stage = pd.factorize(pd.MultiIndex.from_arrays([pool.dx0, pool.x]))[0]
    center = pd.factorize(pool.site)[0]
    center_stage = pd.factorize(pd.MultiIndex.from_arrays([pool.site, pool.dx0, pool.x]))[0]
    scores, check = {}, {}
    for m in METHODS:
        s = FIT[m](dev[cols], dev.y.to_numpy(), x, [], seed=0, device=a.device, groups=np.arange(len(dev)))
        scores[m] = s.astype(np.float32)
        old = stored(m)
        gap = Ranked(scores[m][known], stage[known]).invite(ALPHA) - Ranked(old, stage[known]).invite(ALPHA)
        check[m] = float(np.clip(gap, 0, None).sum() / (ALPHA * known.sum()))
        print(m, 'share of places that differ from the stored fit', round(check[m], 6),
              'largest score difference', float(np.abs(scores[m][known] - old).max()), flush=True)
    designs = {'recorded outcome, within stage': (known, stage),
               'all eligible, within stage': (np.ones(len(pool), bool), stage),
               'all eligible, within center and stage': (np.ones(len(pool), bool), center_stage)}
    rows = []
    for design, (use, group) in designs.items():
        r = {m: Ranked(scores[m][use], group[use]) for m in METHODS}
        yy, kk, cl = y[use], known[use].astype(float), center[use]
        inv = {m: r[m].invite(ALPHA) for m in METHODS}
        rng = np.random.default_rng(37)
        boot = {m: [] for m in METHODS[1:]}
        done = 0
        while done < a.draws:
            b = min(50, a.draws - done)
            w = resampling_weights(len(yy), b, rng, cl).astype(float)
            iw = {m: r[m].invite(ALPHA, w) for m in METHODS}
            cases = (w * yy * kk).sum(1)
            for m, store in boot.items():
                dd = iw[m] - iw[REFERENCE]
                store.append(np.column_stack([(w * yy * kk * dd).sum(1) / cases,
                                              (w * np.clip(dd, 0, None)).sum(1) / (ALPHA * w.sum(1))]))
            done += b
        for m, store in boot.items():
            v = np.concatenate(store)
            dd = inv[m] - inv[REFERENCE]
            up = np.clip(dd, 0, None)
            places = float(inv[m].sum())
            rows.append(dict(
                design=design, model=m, reference=REFERENCE, eligible=int(use.sum()), centers=int(len(np.unique(cl))), recorded=int(kk.sum()),
                cases_recorded=int((yy * kk).sum()), strata=int(len(np.unique(group[use]))), places=places,
                places_to_unrecorded_new=float((inv[m] * (1 - kk)).sum()),
                places_to_unrecorded_ref=float((inv[REFERENCE] * (1 - kk)).sum()),
                share=float(up.sum() / places), share_lo=float(np.quantile(v[:, 1], 0.025)),
                share_hi=float(np.quantile(v[:, 1], 0.975)),
                gain_recorded=float((yy * kk * up).sum()), loss_recorded=float((yy * kk * np.clip(-dd, 0, None)).sum()),
                net_recorded=float((yy * kk * dd).sum()),
                capture_new=float((yy * kk * inv[m]).sum() / (yy * kk).sum()),
                capture_ref=float((yy * kk * inv[REFERENCE]).sum() / (yy * kk).sum()),
                capture_diff=float((yy * kk * dd).sum() / (yy * kk).sum()),
                capture_diff_lo=float(np.quantile(v[:, 0], 0.025)), capture_diff_hi=float(np.quantile(v[:, 0], 0.975)),
                # places taken from and given to participants without a recorded outcome
                unrecorded_up=float((up * (1 - kk)).sum()), unrecorded_down=float((np.clip(-dd, 0, None) * (1 - kk)).sum()),
                refit_check=check[m]))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / 'replacement/candidate_pool.csv', index=False)
    show = out[['design', 'model', 'eligible', 'recorded', 'places', 'share', 'net_recorded',
                'capture_diff', 'capture_diff_lo', 'capture_diff_hi']].copy()
    for c in ('share', 'capture_diff', 'capture_diff_lo', 'capture_diff_hi'):
        show[c] = (100 * show[c]).round(2)
    print(show.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
