"""Summaries across tasks. Reads and writes aggregate tables.

    python -m study.audit.pooling

Writes results/replacement/primary.csv (one row per task and main comparison, with the variability of model development),
replacement/pooled.csv (all tasks, new tasks only and without each source in turn), replacement/primary_single_list.csv,
replacement/pooled_single_list.csv and replacement/auc_slope.csv.
"""

import numpy as np
import pandas as pd
from scipy import stats

from study.paths import RESULTS, WORK

T = RESULTS
NEW = ('boost', 'resnet', 'transformer', 'tabicl')
SHARED = {'nacc_dem': 'nacc', 'nacc_faq': 'nacc'}      # tasks on the same participants count once
EARLIER = ('nacc_dem', 'nacc_faq', 'nhanes_mort')       # examined in earlier analyses
REPORTED = ('algorithm, logistic reference', 'algorithm, logistic reference, without MEPS', 'all')


def random_effects(theta, se):
    """DerSimonian and Laird mean with Hartung-Knapp interval, prediction interval and between-task SD."""
    theta, se = np.asarray(theta, float), np.asarray(se, float)
    k = len(theta)
    w = 1 / se ** 2
    fixed = (w * theta).sum() / w.sum()
    q = (w * (theta - fixed) ** 2).sum()
    c = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (q - (k - 1)) / c) if k > 1 and c > 0 else 0.0
    ws = 1 / (se ** 2 + tau2)
    mean = (ws * theta).sum() / ws.sum()
    var = 1 / ws.sum()
    scale = max(1.0, (ws * (theta - mean) ** 2).sum() / (k - 1)) if k > 1 else 1.0   # never narrower than DL
    half = stats.t.ppf(0.975, k - 1) * np.sqrt(scale * var) if k > 1 else np.nan
    pred = stats.t.ppf(0.975, k - 2) * np.sqrt(tau2 + scale * var) if k > 2 else np.nan
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    return dict(mean=mean, lo=mean - half, hi=mean + half, pred_lo=mean - pred, pred_hi=mean + pred,
                tau=np.sqrt(tau2), i2=i2)


def once(d):
    """Average the rows of tasks that share participants, keeping the larger uncertainty."""
    d = d.assign(unit=d.task.map(lambda t: SHARED.get(t, t)))
    cols = ['capture_diff', 'capture_diff_se', 'share', 'auc_diff', 'auc_diff_se', 'net', 'cases']
    return d.groupby('unit')[cols].mean().reset_index()


def primary_pairs(pairs, rule):
    """Main comparisons under a rule; tasks with 1 stratum have the single list as their only rule."""
    has = pairs.groupby('task').rule.transform(lambda r: rule if rule in set(r) else 'primary')
    p = pairs[pairs.rule == has].copy()
    out = []
    for ref in ('logistic', 'logistic_rcs'):
        new = [*NEW, 'boost_cv', 'logistic_rcs']
        a = p[(p.kind == 'algorithm') & (p.model_ref == ref) & p.model_new.isin(new) & (p.set_new == 'full')]
        out.append(a.assign(pair=a.model_new + ' for ' + ref))
        # mean of the 4 algorithm replacements, computed within each draw of the evaluation sample
        a = p[(p.kind == 'algorithm_mean') & (p.model_ref == ref) & (p.set_new == 'full')]
        out.append(a.assign(pair='mean of 4 for ' + ref))
    for m in ('logistic', 'boost'):
        i = p[(p.kind == 'information') & (p.model_new == m) & (p.set_ref == 'base') & (p.set_new == 'full')]
        out.append(i.assign(pair=m + ', base to full'))
        e = p[(p.kind == 'information') & (p.model_new == m) & (p.set_ref == 'full') & (p.set_new != 'full')]
        out.append(e.assign(pair=m + ', full to ' + e.set_new))
    out = pd.concat(out, ignore_index=True)
    # a common denominator of 1,000 expected places
    out['moved_per_1000'] = 1000 * out.share
    out['net_per_1000'] = 1000 * out.net / out.places
    return out


def add_development(primary, paired):
    """Spread of the capture difference over pairs of refits, and an interval with both sources."""
    q = paired[(paired.set == 'full')]
    g = q.groupby(['task', 'rule', 'alpha', 'model_new', 'model_ref']).capture_diff.agg(
        dev_sd=lambda v: v.std(ddof=1), dev_n='size').reset_index()
    out = primary.merge(g, on=['task', 'rule', 'alpha', 'model_new', 'model_ref'], how='left')
    alg = out.kind == 'algorithm'
    total = np.sqrt(out.capture_diff_se ** 2 + out.dev_sd ** 2)
    out['capture_diff_total_se'] = np.where(alg, total, np.nan)
    out['capture_diff_total_lo'] = out.capture_diff - 1.96 * out.capture_diff_total_se
    out['capture_diff_total_hi'] = out.capture_diff + 1.96 * out.capture_diff_total_se
    return out


def pool(primary, subset='all'):
    rows = []
    for alpha in sorted(primary.alpha.unique()):
        for (kind, pair), d in primary[primary.alpha == alpha].groupby(['kind', 'pair']):
            u = once(d)
            if len(u) < 3 or (u.capture_diff_se <= 0).any():      # identical models in some task
                continue
            c = random_effects(u.capture_diff, u.capture_diff_se)
            a = random_effects(u.auc_diff, u.auc_diff_se)
            rows.append(dict(subset=subset, kind=kind, pair=pair, alpha=alpha, tasks=len(u),
                             share_median=u.share.median(), share_min=u.share.min(), share_max=u.share.max(),
                             capture_mean=c['mean'], capture_lo=c['lo'], capture_hi=c['hi'],
                             capture_pred_lo=c['pred_lo'], capture_pred_hi=c['pred_hi'], capture_tau=c['tau'],
                             capture_i2=c['i2'], auc_mean=a['mean'], auc_lo=a['lo'], auc_hi=a['hi'],
                             intervals_excluding_zero=int(((d.capture_diff_lo > 0) | (d.capture_diff_hi < 0)).sum()),
                             comparisons=len(d)))
    return pd.DataFrame(rows)


def slopes(primary, draws=4000, seed=37):
    """Capture difference per unit of AUC difference across the main comparisons (description only).

    Least squares through the origin with percentile limits from resampled sources. The 5 sets share one random stream,
    in this order. The slopes of the paper are written.
    """
    p = primary[np.isclose(primary.alpha, 0.20) & ~primary.model_new.isin(['boost_cv'])]
    alg = p[(p.kind == 'algorithm') & (p.model_ref == 'logistic') & p.model_new.isin(NEW)]
    sets = {'algorithm, logistic reference': alg,
            'algorithm, logistic reference, without MEPS': alg[alg.task != 'meps_admit'],
            'algorithm, spline reference': p[(p.kind == 'algorithm') & (p.model_ref == 'logistic_rcs') & p.model_new.isin(NEW)],
            'information': p[(p.kind == 'information') & (p.set_ref == 'base') & p.model_new.isin(['logistic', 'boost'])]}
    sets['all'] = pd.concat([sets['algorithm, logistic reference'], sets['information']])
    rng = np.random.default_rng(seed)
    rows = []
    fit = lambda q: float((q.auc_diff * q.capture_diff).sum() / (q.auc_diff ** 2).sum())
    for name, d in sets.items():
        d = d.assign(unit=d.task.map(lambda t: SHARED.get(t, t)))
        units = d.unit.unique()
        groups = {u: d[d.unit == u] for u in units}
        boot = [fit(pd.concat([groups[u] for u in rng.choice(units, len(units))])) for _ in range(draws)]
        if name in REPORTED:
            rows.append(dict(pairs=name, n=len(d), units=len(units), slope=fit(d), slope_lo=np.quantile(boot, 0.025),
                             slope_hi=np.quantile(boot, 0.975)))
    return pd.DataFrame(rows)


def main():
    pairs = pd.read_csv(T / 'replacement/pairs.csv')
    paired = pd.read_csv(WORK / 'paired.csv')
    primary = add_development(primary_pairs(pairs, 'primary'), paired[paired.rule == 'primary'])
    primary.to_csv(T / 'replacement/primary.csv', index=False)
    at20 = primary[np.isclose(primary.alpha, 0.20)]
    brief = [f'{m} for logistic' for m in NEW] + ['mean of 4 for logistic', 'mean of 4 for logistic_rcs', 'logistic, base to full',
                                                  'boost, base to full']
    parts = [pool(primary), pool(at20[~at20.task.isin(EARLIER) & at20.pair.isin(brief)], 'new tasks')]
    units = sorted({SHARED.get(t, t) for t in primary.task.unique()})
    for u in units:
        parts.append(pool(at20[(at20.task.map(lambda t: SHARED.get(t, t)) != u) & (at20.pair == 'mean of 4 for logistic')], 'without ' + u))
    pooled = pd.concat(parts, ignore_index=True)
    pooled.to_csv(T / 'replacement/pooled.csv', index=False)
    single = primary_pairs(pairs, 'single')
    single = single[np.isclose(single.alpha, 0.20)]
    single.to_csv(T / 'replacement/primary_single_list.csv', index=False)
    pool(single).to_csv(T / 'replacement/pooled_single_list.csv', index=False)
    slopes(primary).to_csv(T / 'replacement/auc_slope.csv', index=False)
    pd.set_option('display.width', 250)
    show = pooled[np.isclose(pooled.alpha, 0.20) & (pooled.subset == 'all')]
    cols = ['kind', 'pair', 'tasks', 'share_median', 'capture_mean', 'capture_lo', 'capture_hi', 'capture_pred_lo',
            'capture_pred_hi', 'capture_i2', 'auc_mean', 'intervals_excluding_zero', 'comparisons']
    print(show[cols].round(4).to_string(index=False))
    print(pd.read_csv(T / 'replacement/auc_slope.csv').round(3).to_string(index=False))


if __name__ == '__main__':
    main()
