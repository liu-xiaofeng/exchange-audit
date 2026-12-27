"""Audit of the split-sample fits. Aggregate outputs only.

    python -m study.audit.recurrence [--tasks nacc_dem ...]

For every task, at each capacity under the primary rule and with the evaluation sample fixed:
  algorithm  a method against linear logistic regression fitted on the same half   (20 per task and method)
  sample     the same method fitted on the 2 halves of a split                      (10 per task and method)
  seed       a method refitted on the same half with a new seed, same held-out participants (5)
Writes <data>/intermediate/split.csv and recur.csv (every split), and the summaries results/recurrence/recurrence.csv and
results/recurrence/halves.csv.
"""
import argparse

import numpy as np
import pandas as pd

from study.audit.core import Ranked, audit
from study.models.rows import load
from study.models.zoo import load_task
from study.models.fit_halves import SEEDED, SPLITS
from study.paths import DATA, RESULTS, WORK

PRED = DATA / 'scores_halves'
PARTS = WORK / 'parts'
ALPHAS = (0.05, 0.10, 0.20, 0.30)
REFERENCE = 'logistic'
NEW = ('boost', 'resnet', 'transformer', 'tabicl')
KEYS = ('share', 'gain', 'loss', 'net', 'capture_diff', 'auc_diff')


def run(task):
    frame, _ = load_task(task)
    t = frame[frame.split == 'test'].reset_index(drop=True)
    y, g = t.y.to_numpy(float), t.group.to_numpy()
    s = load(PRED.glob(f'{task}.*.part.npz'), t)
    expected = {f'{m}|{k}|{h}|main' for m in (REFERENCE, *NEW) for k in range(1, SPLITS + 1) for h in (0, 1)}
    expected |= {f'{m}|{k}|0|seed' for m in SEEDED for k in range(1, 6)}
    missing = sorted(expected - set(s))
    if missing:
        raise SystemExit(f'{task}: {len(missing)} fits missing, e.g. {missing[:3]}')
    r = {key: Ranked(v, g) for key, v in s.items()}
    rows, recur = [], []

    def add(kind, new, ref, split, half, model, reference):
        for a in ALPHAS:
            p = audit(y, r[new], r[ref], a)
            rows.append(dict(task=task, kind=kind, model=model, reference=reference, split=split, half=half, alpha=a,
                             capture_new=float(p['capture_new']), capture_ref=float(p['capture_ref']),
                             places=float(p['places']), **{k: float(p[k]) for k in KEYS}))

    for k in range(1, SPLITS + 1):
        for m in (REFERENCE, *NEW):
            add('sample', f'{m}|{k}|1|main', f'{m}|{k}|0|main', k, -1, m, m)
            if m in SEEDED and k <= 5:
                add('seed', f'{m}|{k}|0|seed', f'{m}|{k}|0|main', k, 0, m, m)
            if m == REFERENCE:
                continue
            for h in (0, 1):
                add('algorithm', f'{m}|{k}|{h}|main', f'{REFERENCE}|{k}|{h}|main', k, h, m, REFERENCE)
            for a in ALPHAS:
                recur.append(dict(task=task, model=m, reference=REFERENCE, split=k, alpha=a,
                                  **recurrence(y, *(r[f'{x}|{k}|{h}|main'].invite(a) for h in (0, 1) for x in (REFERENCE, m)), a)))
    return pd.DataFrame(rows), pd.DataFrame(recur)


def recurrence(y, a1, b1, a2, b2, alpha):
    """Moves that the change of method makes on both halves of a split.

    a and b are the invitation probabilities under the reference and the new method, developed on half 1 and on
    half 2. On each half the change of method moves a person's probability over an interval. The recurrence is
    the length shared by the 2 intervals, counted as same-direction when both halves raise or both lower it.
    """
    places = alpha * len(y)
    u, v = b1 - a1, b2 - a2
    shared = np.clip(np.minimum(np.maximum(a1, b1), np.maximum(a2, b2)) - np.maximum(np.minimum(a1, b1), np.minimum(a2, b2)), 0, None)
    same, opposite = shared * (u * v > 0), shared * (u * v < 0)
    dist = lambda p, q: float(np.abs(p - q).sum() / (2 * places))
    change = (dist(a1, b1) + dist(a2, b2)) / 2
    excess = (dist(b1, a2) + dist(b2, a1)) / 2 - (dist(b1, b2) + dist(a1, a2)) / 2
    up, down = same * (u > 0), same * (u < 0)
    out = dict(change=change, same=float(same.sum() / (2 * places)), opposite=float(opposite.sum() / (2 * places)),
               excess=excess, cross=(dist(b1, a2) + dist(b2, a1)) / 2, again_new=dist(b1, b2), again_ref=dist(a1, a2),
               gain_recurring=float((y * up).sum()), loss_recurring=float((y * down).sum()),
               # the 2 recurring weights need not be equal; the product form checks the role of ties
               gain_weight=float(up.sum()), loss_weight=float(down.sum()), product=float((u * v).sum() / (2 * places)),
               net_mean=float((y * (u + v)).sum() / 2), places=float(places))
    assert abs(out['same'] - out['opposite'] - excess) < 1e-9, 'the 2 contrasts of the places moved have to agree'
    return out


TIE = 1e-9                 # expected cases; a difference below this is a tie


def summarize_recurrence(d):
    """One row per task, method, reference and capacity: ratios of sums over the 10 splits."""
    out = []
    for (task, a, m, ref), x in d.groupby(['task', 'alpha', 'model', 'reference']):
        out.append(dict(task=task, alpha=a, model=m, reference=ref, splits=len(x), change=float(x.change.mean()),
                        same=float(x.same.mean()), opposite=float(x.opposite.mean()),
                        same_share=float(x.same.sum() / x.change.sum()), opposite_share=float(x.opposite.sum() / x.change.sum()),
                        excess=float(x.excess.mean()), excess_min=float(x.excess.min()), excess_max=float(x.excess.max()),
                        excess_positive=int((x.excess > 1e-10).sum()), excess_negative=int((x.excess < -1e-10).sum()),
                        gain_recurring=float(x.gain_recurring.mean()), loss_recurring=float(x.loss_recurring.mean()),
                        gain_weight=float(x.gain_weight.mean()), loss_weight=float(x.loss_weight.mean()),
                        gain_rate=float(x.gain_recurring.sum() / x.gain_weight.sum()) if x.gain_weight.sum() > 0 else np.nan,
                        loss_rate=float(x.loss_recurring.sum() / x.loss_weight.sum()) if x.loss_weight.sum() > 0 else np.nan,
                        product=float(x['product'].mean()), product_positive=int((x['product'] > 1e-10).sum()),
                        net_mean=float(x.net_mean.mean()), places=float(x.places.iloc[0])))
    return pd.DataFrame(out)


def summarize(d):
    """One row per task, method, reference and capacity."""
    out = []
    med = lambda v: float(np.median(v))
    for (task, a), dd in d.groupby(['task', 'alpha']):
        sample = {m: x for m, x in dd[dd.kind == 'sample'].groupby('model')}
        for (m, ref), x in dd[dd.kind == 'algorithm'].groupby(['model', 'reference']):
            out.append(dict(
                task=task, alpha=a, model=m, reference=ref,
                algorithm=med(x.share), algorithm_lo=float(x.share.min()), algorithm_hi=float(x.share.max()),
                sample_new=med(sample[m].share), sample_new_lo=float(sample[m].share.min()),
                sample_new_hi=float(sample[m].share.max()), sample_ref=med(sample[ref].share), halves=len(x),
                capture_mean=float(x.capture_diff.mean()), capture_sd=float(x.capture_diff.std(ddof=1)),
                net_mean=float(x.net.mean()), places=float(x.places.iloc[0])))
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tasks', nargs='*')
    p.add_argument('--combine-only', action='store_true')
    p.add_argument('--no-combine', action='store_true', help='write the per-task files only (for parallel processes)')
    a = p.parse_args()
    PARTS.mkdir(parents=True, exist_ok=True)
    tasks = a.tasks or sorted({f.name.split('.')[0] for f in PRED.glob('*.part.npz')})
    for task in ([] if a.combine_only else tasks):
        d, rec = run(task)
        d.to_csv(PARTS / f'{task}__split.csv', index=False)
        rec.to_csv(PARTS / f'{task}__recur.csv', index=False)
        print(task, len(d), len(rec), flush=True)
    if a.no_combine:
        return
    files = sorted(PARTS.glob('*__split.csv'))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d.to_csv(WORK / 'split.csv', index=False)
    summarize(d).to_csv(RESULTS / 'recurrence/halves.csv', index=False)
    rec = pd.concat([pd.read_csv(f) for f in sorted(PARTS.glob('*__recur.csv'))], ignore_index=True)
    rec.to_csv(WORK / 'recur.csv', index=False)
    summarize_recurrence(rec).to_csv(RESULTS / 'recurrence/recurrence.csv', index=False)


if __name__ == '__main__':
    main()
