"""Exchange audits for every task with stored scores. Aggregate outputs only.

    python -m study.audit.replacement [--tasks nacc_dem ...] [--draws 2000]

The 4 capacities are audited within the strata of each task, and 20% also with a single list for every task.
Writes results/replacement/{models,pairs}.csv. The comparisons on pairs of refits and the transfers between groups go to
<data>/intermediate: the former are large, and some groups of the latter are too small to release.
"""
import argparse

import numpy as np
import pandas as pd

from study.audit.attributes import nacc_race
from study.audit.core import Ranked, audit, resampling_weights
from study.models.rows import load
from study.models.zoo import MODELS, load_task
from study.paths import DATA, NACC, RESULTS, WORK

PRED = DATA / 'scores'
ALPHAS = (0.05, 0.10, 0.20, 0.30)
SINGLE = 0.20                      # capacity of the audit with a single list, and of the transfers between groups
# logistic_rcs: spline regression; boost_cv: tuned boosting
ZOO = ('logistic', 'logistic_rcs', 'boost', 'resnet', 'transformer', 'tabicl', 'boost_cv')
# tasks whose intervals resample clusters (centers, sampling units, practices); True = within survey strata
CLUSTERED = {'nacc_dem': False, 'nacc_faq': False, 'nhanes_mort': True, 'meps_admit': False,
             'ideas_amyloid': False}
TASKS = ('nacc_dem', 'nacc_faq', 'a4_amyloid', 'ideas_amyloid', 'habshd_amyloid', 'nhanes_mort', 'support_mort',
         'gusto_mort', 'diab_readmit', 'meps_admit')
KEYS = ('share', 'gain', 'loss', 'net', 'capture_diff', 'auc_diff', 'exchange')
DRAWN = KEYS + ('net_per_1000',)                 # with the rate formed within each resample
RELEASED = ('models', 'pairs')
NAMES = ('models', 'pairs', 'transfer', 'paired')
PARTS = WORK / 'parts'             # one file per task, so tasks can be audited in parallel


def scores(task):
    frame, _ = load_task(task)
    return load(PRED.glob(f'{task}.*.part.npz'), frame[frame.split == 'test'].reset_index(drop=True))


def thirds(age):
    cut = np.nanquantile(age, [1 / 3, 2 / 3])
    return np.where(np.isnan(age), 'unknown', np.select([age <= cut[0], age <= cut[1]], ['youngest third', 'middle third'],
                                                         'oldest third'))


def run(task, draws):
    frame, meta = load_task(task)
    t = frame[frame.split == 'test'].reset_index(drop=True)
    y = t.y.to_numpy(float)
    s = scores(task)
    sets = [k for k in meta['feature_sets'] if any(key.startswith(k + '|') for key in s)]
    rules = {'primary': t.group.to_numpy(), 'single': np.zeros(len(t), int)}
    if t.group.nunique() == 1:
        rules = {'primary': rules['single']}
    cluster = t.cluster.to_numpy() if task in CLUSTERED else None
    stratum = t.stratum.to_numpy() if CLUSTERED.get(task) else None
    race = nacc_race(task, frame, pd.read_pickle(NACC)) if task.startswith('nacc') else frame.attr_race
    attrs = {'sex': t.attr_sex.fillna('unknown').astype(str).to_numpy(), 'age': thirds(t.attr_age.to_numpy(float)),
             'race': race[(frame.split == 'test').to_numpy()].fillna('unknown').astype(str).to_numpy()}
    models, pairs, transfer, paired = [], [], [], []
    for rule, g in rules.items():
        alphas = ALPHAS if rule == 'primary' else (SINGLE,)
        ranked = {key: Ranked(v, g) for key, v in s.items()}
        main = {key: r for key, r in ranked.items() if key.endswith('|0') and key.split('|')[1] in ZOO}
        for key, r in main.items() if rule == 'primary' else ():
            fs, m, _ = key.split('|')
            if m == 'boost_cv':
                continue
            u = r.invite(SINGLE)
            models.append(dict(task=task, rule=rule, set=fs, model=m, alpha=SINGLE, n=len(y), cases=int(y.sum()),
                               strata=len(np.unique(g)), auc_within=float(r.auc(y)),
                               auc_pooled=float(Ranked(s[key], np.zeros(len(y), int)).auc(y)),
                               capture=float((y * u).sum() / y.sum())))
        # ---- comparisons: algorithm (same predictors) and information (same algorithm)
        four = MODELS[1:]
        todo = [('algorithm', f'full|{m}|0', 'full|logistic|0') for m in ('logistic_rcs', *four, 'boost_cv')]
        todo += [('algorithm', f'full|{m}|0', 'full|logistic_rcs|0') for m in four]
        if rule == 'primary':
            todo += [('algorithm', f'base|{m}|0', 'base|logistic|0') for m in four]
        steps = [('base', 'full'), ('full', 'plasma')] if 'plasma' in sets else [('base', 'full')]
        todo += [('information', f'{b}|{m}|0', f'{a}|{m}|0') for m in ('logistic', 'boost') for a, b in steps]
        point = {(kind, new, ref, a): audit(y, main[new], main[ref], a) for kind, new, ref in todo for a in alphas}
        boot = {k: {q: [] for q in DRAWN} for k in point}
        moved = {}
        rng = np.random.default_rng(37)
        done = 0
        while done < draws:
            b = min(50, draws - done)
            w = resampling_weights(len(y), b, rng, cluster, stratum).astype(float)
            cases = (w * y).sum(1)
            aucs = {key: r.auc(y, w) for key, r in main.items()}
            for a in alphas:
                inv = {key: r.invite(a, w) for key, r in main.items()}
                places = a * w.sum(1)
                for kind, new, ref in todo:
                    d = inv[new] - inv[ref]
                    up = np.clip(d, 0, None)
                    mv = (w * up).sum(1)
                    gain = (w * y * up).sum(1)
                    loss = (w * y * np.clip(-d, 0, None)).sum(1)
                    st = boot[kind, new, ref, a]
                    st['share'].append(mv / places)
                    st['gain'].append(gain)
                    st['loss'].append(loss)
                    st['net'].append(gain - loss)
                    st['net_per_1000'].append(1000 * (gain - loss) / places)
                    st['capture_diff'].append((gain - loss) / cases)
                    st['auc_diff'].append(aucs[new] - aucs[ref])
                    with np.errstate(divide='ignore', invalid='ignore'):
                        st['exchange'].append(np.where(mv > 0, (gain - loss) / mv, 0.0))
                    if a == SINGLE and rule == list(rules)[-1]:
                        for attr, lab in attrs.items():
                            for level in np.unique(lab):
                                moved.setdefault((kind, new, ref, attr, level), []).append(
                                    (w * d * (lab == level)).sum(1) / places)
            done += b
        for (kind, new, ref, a), p in point.items():
            p = p | dict(net_per_1000=1000 * p['net'] / p['places'])
            fs_new, m_new, _ = new.split('|')
            fs_ref, m_ref, _ = ref.split('|')
            row = dict(task=task, rule=rule, kind=kind, alpha=a, set_new=fs_new, model_new=m_new, set_ref=fs_ref,
                       model_ref=m_ref, n=len(y), cases=int(y.sum()), places=float(p['places']),
                       capture_new=float(p['capture_new']), capture_ref=float(p['capture_ref']),
                       people_up=float(p['people_up']), people_down=float(p['people_down']),
                       cases_changed=float(p['cases_changed']),
                       auc_new=float(p['auc_new']), auc_ref=float(p['auc_ref']))
            for q in DRAWN:
                v = np.concatenate(boot[kind, new, ref, a][q])
                row[q] = float(p[q])
                row[q + '_lo'], row[q + '_hi'] = np.quantile(v, [0.025, 0.975])
                row[q + '_se'] = float(v.std(ddof=1))
            pairs.append(row)
        # ---- mean of the 4 algorithm replacements, computed within each draw of the evaluation sample
        for fs in ('full',):
            for ref in ('logistic', 'logistic_rcs'):
                four = [('algorithm', f'{fs}|{m}|0', f'{fs}|{ref}|0') for m in MODELS[1:]]
                for a in alphas:
                    row = dict(task=task, rule=rule, kind='algorithm_mean', alpha=a, set_new=fs, model_new='mean4',
                               set_ref=fs, model_ref=ref, n=len(y), cases=int(y.sum()),
                               places=float(point[(*four[0], a)]['places']))
                    for q in ('share', 'net', 'capture_diff', 'auc_diff'):
                        v = np.mean([np.concatenate(boot[(*c, a)][q]) for c in four], axis=0)
                        row[q] = float(np.mean([point[(*c, a)][q] for c in four]))
                        row[q + '_lo'], row[q + '_hi'] = np.quantile(v, [0.025, 0.975])
                        row[q + '_se'] = float(v.std(ddof=1))
                    pairs.append(row)
        for (kind, new, ref, attr, level), v in moved.items():
            v = np.concatenate(v)
            d = main[new].invite(0.20) - main[ref].invite(0.20)
            lab = attrs[attr]
            fs_new, m_new, _ = new.split('|')
            fs_ref, m_ref, _ = ref.split('|')
            transfer.append(dict(task=task, rule=rule, kind=kind, set_new=fs_new, model_new=m_new, set_ref=fs_ref,
                                 model_ref=m_ref, attribute=attr, level=level, people=int((lab == level).sum()),
                                 places_ref=float(main[ref].invite(0.20)[lab == level].sum()),
                                 transfer=float(d[lab == level].sum() / (0.20 * len(y))),
                                 transfer_lo=float(np.quantile(v, 0.025)), transfer_hi=float(np.quantile(v, 0.975))))
        # ---- the same comparison on pairs of refits that share resampled development participants
        for fs in ('full',) if rule == 'primary' else ():
            for ref in ('logistic', 'logistic_rcs'):
                for m in ('logistic_rcs', *MODELS[1:]):
                    if m == ref:
                        continue
                    reps = [r for r in range(1, 11) if f'{fs}|{m}|{r}' in ranked and f'{fs}|{ref}|{r}' in ranked]
                    for r in reps:
                        for a in ALPHAS:
                            p = audit(y, ranked[f'{fs}|{m}|{r}'], ranked[f'{fs}|{ref}|{r}'], a)
                            paired.append(dict(task=task, rule=rule, set=fs, model_new=m, model_ref=ref, rep=r, alpha=a,
                                               **{k: float(p[k]) for k in KEYS}))
    return [pd.DataFrame(x) for x in (models, pairs, transfer, paired)]


def combine():
    """Join the per-task files."""
    for name in NAMES:
        files = sorted(PARTS.glob(f'*__{name}.csv'))
        if files:
            pd.concat([pd.read_csv(f) for f in files], ignore_index=True).to_csv(
                (RESULTS / 'replacement' if name in RELEASED else WORK) / f'{name}.csv', index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tasks', nargs='*')
    p.add_argument('--draws', type=int, default=2000)
    p.add_argument('--combine-only', action='store_true')
    p.add_argument('--no-combine', action='store_true', help='write the per-task files only (for parallel processes)')
    a = p.parse_args()
    PARTS.mkdir(parents=True, exist_ok=True)
    tasks = a.tasks or TASKS
    for task in ([] if a.combine_only else tasks):
        parts = run(task, a.draws)
        for name, d in zip(NAMES, parts):
            d.to_csv(PARTS / f'{task}__{name}.csv', index=False)
        print(task, 'comparisons', len(parts[1]), flush=True)
    if not a.no_combine:
        combine()


if __name__ == '__main__':
    main()
