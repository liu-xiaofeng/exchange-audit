"""MEPS: training target against algorithm, in panels 22 and 23 and in Panel 24.

    python -m study.meps.panel24 --fit [--device cuda:0]      scores for Panel 24 (models as in the analysis)
    python -m study.meps.panel24                              the comparisons; aggregate outputs only

Two training outcomes: any inpatient stay in the outcome year ("any"), and at least 1 stay that was not reported as
a stay to give birth ("other", the target of the example). Every list invites 20% of the same participants.
Samples: the evaluation panels 22 and 23, and Panel 24, which contributed to no model.
Writes results/meps/cases_reached.csv (cases reached) and meps/gain_by_reason_panels.csv (paired contrasts with intervals).
"""
import argparse
import os

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '4')
import numpy as np
import pandas as pd

from study.audit.replacement import scores
from study.audit.core import Ranked, resampling_weights
from study.meps.refit import both_outcomes
from study.models.rows import bind, load
from study.models.zoo import FIT, load_task
from study.paths import DATA, RESULTS

ALPHA = 0.20
TASK = {'any': 'meps_admit', 'other': 'meps_other'}
METHODS = ('boost', 'resnet', 'transformer', 'tabicl')
MODELS = ('logistic', 'logistic_rcs', *METHODS)
PRED = DATA / 'scores_panel24'
T = RESULTS


def fit(device):
    new = pd.read_pickle(DATA / 'tasks' / 'meps_p24.pkl')
    PRED.mkdir(parents=True, exist_ok=True)
    out = PRED / 'meps_p24.npz'
    metas = [load_task(task)[1] for task in TASK.values()]
    bind(out, both_outcomes(), new, predictors=[m['feature_sets']['full'] for m in metas],
         categorical=[m.get('categorical', []) for m in metas])
    store = dict(np.load(out)) if out.exists() else {}
    notes = []
    for target, task in TASK.items():
        frame, meta = load_task(task)
        cols = meta['feature_sets']['full']
        cat = [c for c in meta.get('categorical', []) if c in cols]
        dev = frame[frame.split == 'dev'].reset_index(drop=True)
        test = frame[frame.split == 'test'].reset_index(drop=True)
        x = pd.concat([test[cols], new[cols]], ignore_index=True)
        old = scores(task)
        g = np.zeros(len(test), int)
        for m in MODELS:
            key = f'{target}|{m}'
            if key in store:
                continue
            s = FIT[m](dev[cols], dev.y.to_numpy(), x, cat, seed=0, device=device, groups=np.arange(len(dev)))
            gap = Ranked(s[:len(test)], g).invite(ALPHA) - Ranked(old[f'full|{m}|0'], g).invite(ALPHA)
            notes.append(dict(target=target, model=m, places_that_differ_from_the_stored_list=float(np.clip(gap, 0, None).sum() / (ALPHA * len(test))),
                              largest_score_difference=float(np.abs(s[:len(test)] - old[f'full|{m}|0']).max())))
            print(notes[-1], flush=True)
            store[key] = s[len(test):].astype(np.float32)
            np.savez(out, **store)
    if notes:
        pd.DataFrame(notes).to_csv(T / 'meps/panel24_refit_check.csv', index=False)


def analyze(sample, y_any, y_other, only, cluster, score, draws, rng):
    """Cases reached and paired contrasts for one sample. score[target, model] are scores of its participants."""
    n = len(y_any)
    g = np.zeros(n, int)
    r = {k: Ranked(v, g) for k, v in score.items()}
    inv = {k: v.invite(ALPHA) for k, v in r.items()}
    reached = [dict(sample=sample, trained_on=t, model=m, n=n, places=float(inv[t, m].sum()), cases_any=float(y_any.sum()),
                    cases_other=float(y_other.sum()), cases_birth_only=float(only.sum()), reached_any=float((y_any * inv[t, m]).sum()),
                    reached_other=float((y_other * inv[t, m]).sum()), reached_birth_only=float((only * inv[t, m]).sum()))
               for (t, m) in inv]
    # contrasts: (name, new list, reference list)
    pairs = [(f'any|{m} - any|logistic', ('any', m), ('any', 'logistic')) for m in METHODS]
    pairs += [(f'other|{m} - other|logistic', ('other', m), ('other', 'logistic')) for m in METHODS]
    pairs += [('other|logistic - any|logistic', ('other', 'logistic'), ('any', 'logistic'))]
    pairs += [(f'other|logistic - any|{m}', ('other', 'logistic'), ('any', m)) for m in METHODS]
    f = lambda d, w=None: dict(
        net_any=(d * y_any if w is None else w * d * y_any).sum(-1), net_other=(d * y_other if w is None else w * d * y_other).sum(-1),
        net_birth=(d * only if w is None else w * d * only).sum(-1))
    point = {name: f(inv[a] - inv[b]) for name, a, b in pairs}
    boot = {name: {k: [] for k in ('capture_any', 'capture_other', 'net_birth_minus_rest')} for name, _, _ in pairs}
    mean4 = {k: [] for k in ('any', 'other')}
    done = 0
    while done < draws:
        b = min(50, draws - done)
        w = resampling_weights(n, b, rng, cluster).astype(float)
        iw = {k: v.invite(ALPHA, w) for k, v in r.items()}
        ca, co = (w * y_any).sum(1), (w * y_other).sum(1)
        for name, a, b_ in pairs:
            q = f(iw[a] - iw[b_], w)
            boot[name]['capture_any'].append(q['net_any'] / ca)
            boot[name]['capture_other'].append(q['net_other'] / co)
            boot[name]['net_birth_minus_rest'].append(q['net_birth'] - q['net_other'])
        for t, c in (('any', ca), ('other', co)):
            yy = y_any if t == 'any' else y_other
            mean4[t].append(np.mean([(w * yy * (iw[t, m] - iw[t, 'logistic'])).sum(1) / c for m in METHODS], axis=0))
        done += b
    rows = []
    q = lambda v: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)))
    for name, a, b_ in pairs:
        p = point[name]
        d = inv[a] - inv[b_]
        only_new, only_ref = np.clip(d, 0, None), np.clip(-d, 0, None)
        row = dict(sample=sample, contrast=name, places_that_differ=float(only_new.sum()),
                   net_any=float(p['net_any']), net_other=float(p['net_other']), net_birth_only=float(p['net_birth']),
                   capture_any=float(p['net_any'] / y_any.sum()), capture_other=float(p['net_other'] / y_other.sum()),
                   new_only_other=float((only_new * y_other).sum()), new_only_birth=float((only_new * only).sum()),
                   new_only_none=float((only_new * (1 - y_any)).sum()), ref_only_other=float((only_ref * y_other).sum()),
                   ref_only_birth=float((only_ref * only).sum()), ref_only_none=float((only_ref * (1 - y_any)).sum()))
        for k in ('capture_any', 'capture_other', 'net_birth_minus_rest'):
            row[k + '_lo'], row[k + '_hi'] = q(np.concatenate(boot[name][k]))
        row['net_birth_minus_rest'] = float(p['net_birth'] - p['net_other'])
        rows.append(row)
    for t in ('any', 'other'):
        yy = y_any if t == 'any' else y_other
        v = np.concatenate(mean4[t])
        est = float(np.mean([(yy * (inv[t, m] - inv[t, 'logistic'])).sum() / yy.sum() for m in METHODS]))
        rows.append(dict(sample=sample, contrast=f'mean of 4, {t}|method - {t}|logistic, outcome {t}',
                         **{f'capture_{t}': est, f'capture_{t}_lo': q(v)[0], f'capture_{t}_hi': q(v)[1]}))
    return reached, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fit', action='store_true')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    if a.fit:
        fit(a.device)
        return
    reached, contrasts = [], []
    # ---- evaluation panels 22 and 23
    frame, _ = load_task('meps_admit')
    test = (frame.split == 'test').to_numpy()
    t = frame[test].reset_index(drop=True)
    aux = pd.read_pickle(DATA / 'aux' / 'meps_reason.pkl')[test].reset_index(drop=True)
    stored = {tg: scores(task) for tg, task in TASK.items()}
    sc = {(tg, m): stored[tg][f'full|{m}|0'] for tg in TASK for m in MODELS}
    y_any, y_other, only = t.y.to_numpy(float), aux.y_other.to_numpy(float), aux.birth_only.to_numpy(float)
    r_, c_ = analyze('panels 22 and 23', y_any, y_other, only, t.cluster.to_numpy(), sc, a.draws, np.random.default_rng(37))
    reached += r_
    contrasts += c_
    # ---- Panel 24
    new = pd.read_pickle(DATA / 'tasks' / 'meps_p24.pkl')
    z = load([PRED / 'meps_p24.npz'], new)
    sc = {(tg, m): z[f'{tg}|{m}'] for tg in TASK for m in MODELS}
    r_, c_ = analyze('panel 24', new.y.to_numpy(float), new.y_other.to_numpy(float), new.birth_only.to_numpy(float),
                     new.cluster.to_numpy(), sc, a.draws, np.random.default_rng(37))
    reached += r_
    contrasts += c_
    reached, contrasts = pd.DataFrame(reached), pd.DataFrame(contrasts)
    reached.to_csv(T / 'meps/cases_reached.csv', index=False)
    contrasts.to_csv(T / 'meps/gain_by_reason_panels.csv', index=False)
    pd.set_option('display.width', 250)
    r24 = reached[reached['sample'] == 'panel 24']
    print(r24[['trained_on', 'model', 'places', 'reached_any', 'reached_other', 'reached_birth_only']].round(1).to_string(index=False))


if __name__ == '__main__':
    main()
