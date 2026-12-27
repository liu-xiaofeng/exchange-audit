"""LaTeX tables of the paper from results/, one file per topic. Written to output/tables/.

    python -m study.report.tables
"""
import json
import re

import numpy as np
import pandas as pd

from study.paths import RESULTS, ROOT, TASKS, WORK

OUT = ROOT / 'output' / 'tables'
T = RESULTS

# order, decision under limited capacity, source, outcome, split, strata
INFO = [
    ('nacc_dem', 'Follow-up in a memory clinic', 'NACC', 'Dementia at 5 years', 'Centers', 'Diagnosis and CDR-SB'),
    ('nacc_faq', 'Follow-up in a memory clinic', 'NACC', 'Functional impairment at 5 years', 'Centers',
     'Diagnosis and CDR-SB'),
    ('a4_amyloid', 'Amyloid PET in trial screening', 'A4 and LEARN', 'Elevated amyloid', 'Random', 'Single list'),
    ('ideas_amyloid', 'Amyloid PET in clinical practice', 'IDEAS', 'Positive amyloid PET', 'Practices',
     'MCI or dementia'),
    ('habshd_amyloid', 'Amyloid PET in a community cohort', 'HABS-HD', 'Positive amyloid PET', 'Random',
     'Single list'),
    ('nhanes_mort', 'Preventive review of adults', 'NHANES', 'Death within 5 years', 'Calendar period',
     'Age band, sex, diabetes'),
    ('support_mort', 'Supportive care of inpatients', 'SUPPORT2', 'Death by day 180', 'Random',
     'Diagnosis and age decade'),
    ('gusto_mort', 'Monitoring after myocardial infarction', 'GUSTO-I', 'Death by day 30', 'Regions',
     'Single list'),
    ('diab_readmit', 'Transitional care of inpatients with diabetes', 'Diabetes 130-US',
     'Readmission within 30 days', 'Random', 'Single list'),
    ('meps_admit', 'Care management of adults', 'MEPS', 'Hospital discharge in the next year',
     'Calendar period', 'Single list'),
]
LABEL = {k: f'{src}: {out.lower()}' for k, _, src, out, _, _ in INFO}
SHORT = {'nacc_dem': 'NACC dementia', 'nacc_faq': 'NACC function', 'a4_amyloid': 'A4 amyloid',
         'ideas_amyloid': 'IDEAS amyloid', 'habshd_amyloid': 'HABS-HD amyloid', 'nhanes_mort': 'NHANES mortality',
         'support_mort': 'SUPPORT2 mortality', 'gusto_mort': 'GUSTO-I mortality',
         'diab_readmit': 'Diabetes readmission', 'meps_admit': 'MEPS admission'}


def tasks():
    """One row per task. Counted from the task files when they are at hand, otherwise read from results/tasks.csv."""
    if not all((TASKS / f'{k}.pkl').exists() for k, *_ in INFO):
        return pd.read_csv(T / 'tasks.csv')
    rows = []
    for task, decision, source, outcome, split, strata in INFO:
        d = pd.read_pickle(TASKS / f'{task}.pkl')
        meta = json.loads((TASKS / f'{task}.json').read_text())
        dev, test = d[d.split == 'dev'], d[d.split == 'test']
        sets = {k: len(v) for k, v in meta['feature_sets'].items()}
        rows.append(dict(task=task, decision=decision, source=source, outcome=outcome, split=split, strata=strata,
                         groups=int(test.group.nunique()), dev_n=len(dev), dev_cases=int(dev.y.sum()),
                         test_n=len(test), test_cases=int(test.y.sum()),
                         predictors='/'.join(str(v) for v in sets.values()), sets='/'.join(sets)))
    return pd.DataFrame(rows)


MODELS = ['logistic', 'boost', 'resnet', 'transformer', 'tabicl']
MNAME = {'logistic': 'Logistic regression', 'logistic_rcs': 'Spline regression', 'boost': 'Gradient boosting',
         'resnet': 'Residual network', 'transformer': 'Transformer', 'tabicl': 'TabICLv2', 'boost_cv': 'Tuned boosting'}
ORDER = [k for k, *_ in INFO]


def sg(x, d):
    """A number that can be negative, with a true minus sign."""
    v = round(x, d)
    return f'{v if v != 0 else 0:.{d}f}'.replace('-', '\u2212')


def n_(x, d=0):
    """A count with commas in thousands."""
    return f'{x:,.{d}f}'


def ci(lo, hi, d, scale=1.0):
    return f'{sg(scale * lo, d)} to {sg(scale * hi, d)}'


# font size in points; every table is as wide as the text
SIZE = {'algorithm': 6.8, 'recur': 6.6, 'cross': 6.4, 'eras': 6.3, 'meps': 6.5, 'retarget': 6.2, 'decompose': 6.6, 'pool': 6.9, 'poolrecur': 7.0, 'models': 7.6,
        'capacity': 7.4, 'sensitivity': 7.0, 'moved': 7.3, 'units': 6.9, 'target': 7.8, 'who': 6.4, 'twice': 7.2, 'grouppairs': 6.9, 'panel': 7.2, 'method': 7.4, 'redraw': 7.6, 'reason': 6.9, 'window': 6.9, 'sides': 7.4, 'converged': 7.4, 'convgroups': 7.0, 'poolshare': 6.6,
        'people': 6.7, 'recorded': 8, 'calibration': 7.8, 'displaced': 8, 'seven': 7.8, 'records': 8, 'bounds': 7.4}
PAIR = 'r@{\\extracolsep{0pt}\\hspace{3pt}}c@{\\extracolsep{\\fill}}'          # an estimate and its interval stay together


def rules(line):
    """Thin rules under the headings of the first header line that span several columns."""
    out, col = '', 1
    for cell in line.split(' & '):
        span = re.match(r'\s*\\multicolumn\{(\d+)\}\{\w\}\{(.*)\}', cell)
        n = int(span[1]) if span else 1
        if n > 1:
            out += f'\\cmidrule(lr){{{col}-{col + n - 1}}}'
        col += n
    return out


def longtable(spec, head, rows, name):
    gap = '\\\\[-2pt]'
    rows = [r_[:-len(gap)] + '\\\\\\addlinespace[2.5pt]' if r_.endswith(gap) else r_ + '\\\\*' for r_ in rows]      # no page break inside a block
    rows[-1] = rows[-1].removesuffix('*')
    rows[-1] = rows[-1].replace('\\addlinespace[2.5pt]', '')
    if spec.startswith('@{}>'):                          # labels of the first column run over the rows of their block
        first = [k for k, r_ in enumerate(rows) if r_.split(' & ')[0].strip()] + [len(rows)]
        for a, b in zip(first, first[1:]):
            if b - a > 1:
                label, rest = rows[a].split(' & ', 1)
                rows[a] = f'\\multirow[t]{{{b - a}}}{{=}}{{\\raggedright {label}}} & {rest}'
    spec = '@{\\extracolsep{\\fill}}' + spec.removeprefix('@{}').replace('rc', PAIR)
    if '\\\\\n' in head:
        top, low = head.split('\\\\\n', 1)
        head = f'{top}\\\\\n{rules(top)}\n{low}'
    size = SIZE[name]
    s = (f'{{\\fontsize{{{size}}}{{{1.18 * size:.1f}}}\\selectfont\\setlength{{\\tabcolsep}}{{1.2pt}}\\renewcommand{{\\arraystretch}}{{1.08}}\\setlength{{\\LTleft}}{{0pt}}\\setlength{{\\LTright}}{{0pt}}\n'
         f'\\begin{{longtable}}{{{spec}}}\n\\toprule\n{head}\\\\\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n')
    s += ''.join(r_ + '\n' for r_ in rows)
    s += '\\end{longtable}}\n'
    (OUT / f'T_{name}.tex').write_text(s)


def who_moves():
    """Net transfer of places between groups for each change of method.

    The full table holds groups of a few people and is not released. It is reduced here to the comparisons of the paper when
    study.audit.replacement has just been run, and otherwise the released part is read."""
    out = T / 'replacement/places_by_group.csv'
    if not (WORK / 'transfer.csv').exists():
        return pd.read_csv(out)
    transfer = pd.read_csv(WORK / 'transfer.csv')
    tr = transfer[(transfer.kind == 'algorithm') & (transfer.model_ref == 'logistic') & (transfer.set_new == 'full')
                  & transfer.model_new.isin(MODELS[1:]) & (transfer.level != 'unknown')]
    keep = tr.groupby('task').rule.transform(lambda s: 'single' if 'single' in set(s) else 'primary')
    tr = tr[tr.rule == keep].assign(sig=lambda d: (d.transfer_lo > 0) | (d.transfer_hi < 0), size=lambda d: d.transfer.abs())
    tr.to_csv(out, index=False)
    return tr


def supplementary():
    primary = pd.read_csv(T / 'replacement/primary.csv')
    models = pd.read_csv(T / 'replacement/models.csv')
    pooled = pd.read_csv(T / 'replacement/pooled.csv')
    have = [t for t in ORDER if t in set(primary.task)]
    A = primary[np.isclose(primary.alpha, 0.20)]
    ZOO = ['logistic', 'logistic_rcs', 'boost', 'resnet', 'transformer', 'tabicl']
    # ---- models: AUC and capture of every model and predictor set
    m = models[(models.rule == 'primary') & np.isclose(models.alpha, 0.20)]
    rows = []
    for t in have:
        present = set(m[m.task == t].set)
        for n, fs in enumerate([k for k in ('base', 'full', 'plasma') if k in present]):
            cells = []
            for k in ZOO:
                q = m[(m.task == t) & (m.set == fs) & (m.model == k)]
                cells.append(f'{q.auc_within.iloc[0]:.3f} / {100 * q.capture.iloc[0]:.1f}' if len(q) else '')
            rows.append(' & '.join([SHORT[t] if n == 0 else '', fs.capitalize(), *cells]))
        rows[-1] += '\\\\[-2pt]'
    longtable('@{}llrrrrrr@{}', 'Task & Predictors & ' + ' & '.join(MNAME[k] for k in ZOO), rows, 'models')
    # ---- algorithm replacements, full predictors
    rows = []
    new = ['logistic_rcs', 'boost', 'resnet', 'transformer', 'tabicl', 'boost_cv']
    for t in have:
        for n, k in enumerate(new):
            q = A[(A.task == t) & (A.kind == 'algorithm') & (A.model_ref == 'logistic') & (A.model_new == k)]
            if not len(q):
                continue
            q = q.iloc[0]
            both = (ci(q.capture_diff_total_lo, q.capture_diff_total_hi, 2, 100)
                    if np.isfinite(q.capture_diff_total_lo) else '--')
            rows.append(' & '.join([SHORT[t] if n == 0 else '', MNAME[k], sg(q.auc_diff, 3),
                                    ci(q.auc_diff_lo, q.auc_diff_hi, 3), f'{100 * q.share:.1f}',
                                    f'{q.gain:.1f}', f'{q.loss:.1f}', sg(q.net, 1), sg(100 * q.capture_diff, 2),
                                    ci(q.capture_diff_lo, q.capture_diff_hi, 2, 100), both]))
        rows[-1] += '\\\\[-2pt]'
    longtable('@{}llrcrrrrrcc@{}',
              'Task & New model & \\multicolumn{2}{c}{AUC difference (95\\% CI)} & Moved (\\%) & Gained & Lost & '
              'Net & \\multicolumn{2}{c}{Capture difference (95\\% CI)} & With development', rows, 'algorithm')
    # ---- pooled results: by capacity and with a single list, sensitivity of pooling
    four = ['boost', 'resnet', 'transformer', 'tabicl']
    order = ([f'{k} for logistic' for k in ['logistic_rcs', *four]] + ['mean of 4 for logistic', 'boost_cv for logistic']
             + [f'{k} for logistic_rcs' for k in four] + ['mean of 4 for logistic_rcs']
             + ['logistic, base to full', 'boost, base to full'])
    brief = [f'{k} for logistic' for k in four] + ['mean of 4 for logistic', 'mean of 4 for logistic_rcs', 'logistic, base to full',
                                                   'boost, base to full']
    low = lambda k: MNAME[k] if k in ('tabicl', 'transformer') else MNAME[k].lower()
    short = {'logistic_rcs': 'spline', 'boost': 'boosting', 'resnet': 'residual network', 'transformer': 'Transformer',
             'tabicl': 'TabICLv2', 'boost_cv': 'tuned boosting'}
    label = {**{f'{k} for logistic': f'Logistic to {v}' for k, v in short.items()},
             **{f'{k} for logistic_rcs': f'Spline to {v}' for k, v in short.items()},
             'mean of 4 for logistic': 'Logistic to the four methods, mean', 'mean of 4 for logistic_rcs': 'Spline to the four methods, mean',
             'logistic, base to full': 'Logistic, base to full', 'boost, base to full': 'Boosting, base to full'}

    def pooled_rows(pl, first, order=order):
        out = []
        for j, pair in enumerate(order):
            q = pl[pl.pair == pair]
            if not len(q):
                continue
            q = q.iloc[0]
            out.append(' & '.join([first if not out else '', label[pair], str(int(q.tasks)),
                                   f'{100 * q.share_median:.1f}', f'{100 * q.share_min:.1f} to {100 * q.share_max:.1f}',
                                   sg(100 * q.capture_mean, 2), ci(q.capture_lo, q.capture_hi, 2, 100),
                                   ci(q.capture_pred_lo, q.capture_pred_hi, 1, 100), sg(q.auc_mean, 3),
                                   f'{int(q.intervals_excluding_zero)} of {int(q.comparisons)}']))
        out[-1] += '\\\\[-2pt]'
        return out

    head = ('{} & Replacement & Units & \\multicolumn{{2}}{{c}}{{Moved, median (range)}} & '
            '\\multicolumn{{2}}{{c}}{{Capture, mean (95\\% CI)}} & Prediction interval & AUC & Excl. 0')
    spec = '@{}llrrcrccrr@{}'
    allp = pooled[pooled.subset == 'all']
    rows = []
    for a in sorted(allp.alpha.unique()):
        rows += pooled_rows(allp[np.isclose(allp.alpha, a)], f'{100 * a:.0f}\\%')
    single = pd.read_csv(T / 'replacement/pooled_single_list.csv')
    rows += pooled_rows(single[np.isclose(single.alpha, 0.20)], '20\\%, one list')
    longtable(spec, head.format('Capacity'), rows, 'capacity')
    p20 = pooled[np.isclose(pooled.alpha, 0.20)]
    rows = pooled_rows(p20[p20.subset == 'new tasks'], 'New tasks', brief)
    for sub in sorted(k for k in p20.subset.unique() if k.startswith('without')):
        rows += pooled_rows(p20[p20.subset == sub], 'Without ' + {'nacc': 'NACC'}.get(sub[8:], SHORT.get(sub[8:], sub[8:])), ['mean of 4 for logistic'])
    longtable(spec, head.format('Tasks'), rows, 'sensitivity')
    # ---- who is moved: net transfer of places under a single list, logistic regression replaced on full predictors
    tr = who_moves()
    PROPER = ('white', 'black', 'hispanic', 'asian', 'african', 'american', 'mexican')
    group = lambda v: '-'.join(' '.join(w.capitalize() if w in PROPER else w for w in part.split(' ')) for part in v.lower().replace('caucasian', 'white').split('-'))
    rows = []
    for t in have:
        cells = []
        for attr in ['sex', 'age', 'race']:
            q = tr[(tr.task == t) & (tr.attribute == attr)]
            if not len(q):
                cells += ['--', '--']
                continue
            n = q.groupby('model_new').sig.any()
            top = q.sort_values('size').iloc[-1]
            largest = sg(100 * top.transfer, 1)
            largest = f'\\textbf{{{largest}}}' if top.sig else largest
            cells += [f'{int(n.sum())} of {len(n)}', f'{largest} ({group(top.level)}, {low(top.model_new).replace('gradient ', '')})']
        rows.append(' & '.join([SHORT[t], *cells]))
    longtable('@{}lrlrlrl@{}',
              'Task & \\multicolumn{2}{c}{Sex or gender} & \\multicolumn{2}{c}{Third of age} & '
              '\\multicolumn{2}{c}{Race or ethnicity}', rows, 'moved')


def recurrence_and_meps(have):
    """Recurrence, the admissions gained in MEPS, added variables and the candidate pool."""
    sn = pd.read_csv(T / 'recurrence/paired_results.csv')
    sn = sn[np.isclose(sn.alpha, 0.20)].set_index(['task', 'model'])
    pc = lambda v: f'{100 * v:.1f}'
    # ---- recurrence of the exchange
    rc = pd.read_csv(T / 'recurrence/recurrence.csv')
    rc = rc[np.isclose(rc.alpha, 0.20) & (rc.reference == 'logistic')]
    rows = []
    for t in [k for k in have if k in set(rc.task)]:
        for n, k in enumerate(['boost', 'resnet', 'transformer', 'tabicl']):
            q, z = rc[(rc.task == t) & (rc.model == k)].iloc[0], sn.loc[(t, k)]
            per = 1000 / q.places
            rows.append(' & '.join([SHORT[t] if n == 0 else '', MNAME[k], pc(q.change), pc(q.same_share), pc(q.opposite_share),
                                    f'{per * q.gain_weight:.0f}', f'{per * q.gain_recurring:.1f}', pc(q.gain_rate),
                                    f'{per * q.loss_weight:.0f}', f'{per * q.loss_recurring:.1f}', pc(q.loss_rate),
                                    sg(per * (q.gain_recurring - q.loss_recurring), 1), sg(per * q.net_mean, 1),
                                    f'{int(z.both_ahead)} / {int(z.both_behind)} / {int(z.signs_differ)} / {int(z.tie)}']))
        rows[-1] += '\\\\[-2pt]'
    longtable('@{}llrrrrrrrrrrrr@{}',
              ' &  & \\multicolumn{3}{c}{Places moved (\\%)} & '
              '\\multicolumn{3}{c}{Recurring gains} & \\multicolumn{3}{c}{Recurring losses} & \\multicolumn{2}{c}{Net cases} & \\\\\n'
              'Task & New model & All & Recurred & Reversed & Places & Cases & \\% cases & Places & Cases & '
              '\\% cases & Recurring & All & Splits', rows, 'recur')
    # ---- training target against algorithm, in both samples
    tg = pd.read_csv(T / 'meps/cases_reached.csv').set_index(['sample', 'trained_on', 'model'])
    rows = []
    for smp, lab in (('panels 22 and 23', 'Panels 22 and 23'), ('panel 24', 'Panel 24')):
        for n, k in enumerate(['logistic', 'logistic_rcs', 'boost', 'resnet', 'transformer', 'tabicl']):
            a_, b_ = tg.loc[(smp, 'any', k)], tg.loc[(smp, 'other', k)]
            head = f'{lab}: {a_.places:,.0f} places, {a_.cases_any:,.0f} cases, {a_.cases_other:,.0f} target cases' if n == 0 else ''
            rows.append(' & '.join([head, MNAME[k]] + [f'{v:,.0f}' for v in (a_.reached_any, a_.reached_other, a_.reached_birth_only,
                                                                           b_.reached_any, b_.reached_other, b_.reached_birth_only)]))
        rows[-1] += '\\\\[-2pt]'
    longtable('@{}>{\\raggedright\\arraybackslash}p{44mm}lrrrrrr@{}',
              ' &  & \\multicolumn{3}{c}{Trained on any stay} & \\multicolumn{3}{c}{Trained on the target}\\\\\n'
              'Sample & Method & Any stay & Target & Birth only & Any stay & Target & Birth only', rows, 'target')
    ct = pd.read_csv(T / 'meps/gain_by_reason_panels.csv').set_index(['sample', 'contrast'])
    # the new methods trained on any stay against the regression trained on the target
    rows = []
    for smp, lab in (('panels 22 and 23', 'Panels 22 and 23'), ('panel 24', 'Panel 24')):
        base = tg.loc[(smp, 'other', 'logistic')]
        for n, k in enumerate(['boost', 'resnet', 'transformer', 'tabicl']):
            a_, z = tg.loc[(smp, 'any', k)], ct.loc[(smp, f'other|logistic - any|{k}')]
            cells = [lab if n == 0 else '', MNAME[k]]
            for g in ('any', 'other'):
                got, lost = a_[f'reached_{g}'], base[f'reached_{g}']
                assert abs((got - lost) / a_[f'cases_{g}'] + z[f'capture_{g}']) < 1e-9
                cells += [f'{got:,.0f}', f'{lost:,.0f}', sg(-100 * z[f'capture_{g}'], 2), ci(-z[f'capture_{g}_hi'], -z[f'capture_{g}_lo'], 2, 100)]
            rows.append(' & '.join(cells))
        rows[-1] += '\\\\[-2pt]'
    head = 'New model & Regression & \\multicolumn{2}{c}{Difference (95\\% CI)}'
    longtable('@{}llrrrcrrrc@{}', ' &  & \\multicolumn{4}{c}{Any stay} & \\multicolumn{4}{c}{Target}\\\\\n'
              f'Sample & Method & {head} & {head}', rows, 'panel')
    # ---- which admissions carry the gain in MEPS, gross and net, against both regressions
    sp = pd.read_csv(T / 'meps/against_spline.csv').set_index(['reference', 'sample', 'model'])
    rows = []
    f = lambda v: f'{v:,.1f}'                             # expected numbers: tied scores share places
    for ref, words in (('logistic', 'Against logistic regression'), ('logistic_rcs', 'Against the spline regression')):
        rows.append(f'\\multicolumn{{15}}{{@{{}}l}}{{\\textit{{{words}}}}}')
        for smp, lab in (('panels 22 and 23', 'Panels 22 and 23'), ('panel 24', 'Panel 24')):
            for n, k in enumerate(['boost', 'resnet', 'transformer', 'tabicl']):
                q = sp.loc[(ref, smp, k)]
                rows.append(' & '.join([lab if n == 0 else '', MNAME[k], f(q.moved), f(q.new_birth), f(q.new_target), f(q.old_birth), f(q.old_target), sg(q.net_birth, 1),
                                        sg(q.net_target, 1), sg(q.birth_minus_target, 1), ci(q.birth_minus_target_lo, q.birth_minus_target_hi, 1),
                                        sg(q.capture_any, 2), ci(q.capture_any_lo, q.capture_any_hi, 2), sg(q.capture_target, 2), ci(q.capture_target_lo, q.capture_target_hi, 2)]))
            rows[-1] += '\\\\[-2pt]'
    longtable('@{}llrrrrrrrrcrcrc@{}',
              ' &  &  & \\multicolumn{2}{c}{Newly reached} & \\multicolumn{2}{c}{No longer reached} & \\multicolumn{4}{c}{Net} & \\multicolumn{4}{c}{Capture difference (95\\% CI)}\\\\\n'
              'Sample & New model & Moved & Birth & Target & Birth & Target & Birth & Target & \\multicolumn{2}{c}{Birth minus target} & \\multicolumn{2}{c}{Any stay} & '
              '\\multicolumn{2}{c}{Target}', rows, 'meps')
    # ---- target cases of women and men
    wh = pd.read_csv(T / 'meps/women_and_men.csv')
    wh = wh.set_index(['sample', 'who', 'change'])
    age = pd.read_csv(T / 'meps/sex_and_age.csv').set_index(['sample', 'reference', 'part', 'group'])
    rows = []
    for smp, lab in (('panels 22 and 23', 'Panels 22 and 23'), ('panel 24', 'Panel 24')):
        for n, w in enumerate(['all', 'men', 'women', 'women 18-44', 'women 45+']):
            v = [age.loc[(smp, k, what, w)] for k, what in (('regression trained on any stay', 'full'), ('regression trained on any stay', 'recurring'),
                                                            ('mean of the 4 methods trained on any stay', 'full'), ('mean of the 4 methods trained on any stay', 'recurring'))]
            if w in ('all', 'women', 'men'):               # the same numbers as in women_and_men.csv
                old = [wh.loc[(smp, w, k)] for k in ('training outcome', 'difference')]
                assert max(abs(x_.net - o.cases_estimate) for x_, o in zip((v[0], v[2]), old)) < 1e-6
            cells = [f'{sg(q.net, 0)} & {ci(q.net_lo, q.net_hi, 0)}' for q in v]
            name = {'women 18-44': '\\quad aged 18 to 44', 'women 45+': '\\quad aged 45 or older'}.get(w, w.capitalize())
            rows.append(' & '.join([lab if n == 0 else '', name, f'{v[0].cases:,.0f}', f'{v[0].places_new:,.0f}', f'{v[0].reached_new:.0f}', f'{v[0].places_ref:,.0f}', f'{v[0].reached_ref:.0f}',
                                    *cells[:2], f'{v[2].places_ref:,.0f}', f'{v[2].reached_ref:.0f}', *cells[2:]]))
        rows[-1] += '\\\\[-2pt]'
    longtable('@{}llrrrrrrcrcrrrcrc@{}',
              ' &  &  & \\multicolumn{2}{c}{On the target} & \\multicolumn{6}{c}{Regression trained on any stay} & \\multicolumn{6}{c}{Four methods trained on any stay, mean}\\\\\n'
              'Sample & Group & Cases & Places & Reached & Places & Reached & \\multicolumn{2}{c}{Change (95\\% CI)} & \\multicolumn{2}{c}{Recurring} & Places & Reached & '
              '\\multicolumn{2}{c}{Change (95\\% CI)} & \\multicolumn{2}{c}{Recurring}',
              rows, 'who')
    # ---- the same people with the models of both periods
    tw = pd.read_csv(T / 'meps/same_people.csv').set_index(['sample', 'group'])
    rows = []
    for smp, lab in (('panels 22 and 23', 'Panels 22 and 23'), ('panel 24', 'Panel 24')):
        for n, w in enumerate(['all', 'men', 'women', 'women 18-44', 'women 45+']):
            q = tw.loc[(smp, w)]
            twice = [f'{q[c]:.0f} & ' + (f'{q[c + "_lo"]:.0f} to {q[c + "_hi"]:.0f}' if q[c + '_hi'] > 0 else '--') for c in ('lost_both', 'gained_both')]
            name = {'women 18-44': '\\quad aged 18 to 44', 'women 45+': '\\quad aged 45 or older'}.get(w, w.capitalize())
            rows.append(' & '.join([lab if n == 0 else '', name, f'{q.cases:,.0f}', f'{q.on_both:.0f}', f'{q.lost_first:.0f}', f'{q.lost_second:.0f}', twice[0],
                                    f'{q.on_neither:.0f}', f'{q.gained_first:.0f}', f'{q.gained_second:.0f}', twice[1]]))
        rows[-1] += '\\\\[-2pt]'
    longtable('@{}llrrrrrcrrrrc@{}',
              ' &  &  & \\multicolumn{5}{c}{On both original lists} & \\multicolumn{5}{c}{On neither original list}\\\\\n'
              'Sample & Group & Cases & All & Lost, first & Lost, second & \\multicolumn{2}{c}{Lost twice (95\\% CI)} & All & Gained, first & Gained, second & '
              '\\multicolumn{2}{c}{Gained twice (95\\% CI)}', rows, 'twice')
    # ---- what pairs of lists leave open in single groups
    gp = pd.read_csv(T / 'meps/group_pairs.csv').set_index(['window', 'sample', 'group'])
    rows = []
    for w_, window in (('year', 'Whole year'), ('late', 'July to December')):
        for smp, lab in (('panels 22 and 23', 'panels 22 and 23'), ('panel 24', 'Panel 24')):
            rows.append('\\multicolumn{17}{@{}l}{\\textit{' + f'{window}, {lab}' + '}}')
            for group, name in (('all', 'All'), ('men', 'Men'), ('women 18-44', 'Women aged 18 to 44'), ('women 45+', 'Women aged 45 or older')):
                q = gp.loc[(w_, smp, group)]
                span = lambda c, z: z(q[c + '_min'], 0) if round(q[c + '_min']) == round(q[c + '_max']) else f"{z(q[c + '_min'], 0)} to {z(q[c + '_max'], 0)}"
                plain = lambda v, _: f'{v:.0f}'
                rows.append(' & '.join([name, f'{q.cases:,.0f}', f'{q.before:.0f}', f'{q.after:.0f}', sg(q.net, 0), ci(q.net_lo, q.net_hi, 0), f'{q.gained:.0f}', f'{q.lost:.0f}',
                                        f'{q.on_neither:.0f}', f'{q.gained_twice:.0f}', span('gained_twice', plain), f'{q.on_both:.0f}', f'{q.lost_twice:.0f}', span('lost_twice', plain),
                                        f"{sg(q.net_twice, 0)} & {ci(q.net_twice_lo, q.net_twice_hi, 0)} & {span('net_twice', sg)}"]))
            rows[-1] += '\\\\[-2pt]'
    longtable('@{}lrrrrcrrrrcrrcrcc@{}',
              ' &  & \\multicolumn{6}{c}{Models of all panels} & \\multicolumn{9}{c}{Models of both periods}\\\\\n'
              'Group & Cases & Before & After & \\multicolumn{2}{c}{Change (95\\% CI)} & Gained & Lost & On neither & \\multicolumn{2}{c}{Gained (pairs)} & On both & \\multicolumn{2}{c}{Lost (pairs)} & '
              '\\multicolumn{2}{c}{Net (95\\% CI)} & Pairs', rows, 'grouppairs')
    # ---- the same for every method
    bm = pd.read_csv(T / 'meps/by_method.csv').set_index(['sample', 'group', 'model'])
    rows = []
    for smp, lab in (('panels 22 and 23', 'Panels 22 and 23'), ('panel 24', 'Panel 24')):
        for n, k in enumerate(['logistic', 'logistic_rcs', 'boost', 'resnet', 'transformer', 'tabicl']):
            q = {g: bm.loc[(smp, g, k)] for g in ('all', 'women', 'women 18-44', 'men')}
            rows.append(' & '.join([lab if n == 0 else '', MNAME[k], *(f'{q[g].on_both:.0f}' for g in ('women', 'women 18-44', 'men')),
                                    *(f'{q[g].lost_both:.0f}' for g in ('women', 'women 18-44', 'men')), *(f'{q[g].gained_both:.0f}' for g in ('women', 'women 18-44', 'men')),
                                    f"{q['all'].lost_full:.0f}", f"{q['all'].lost_both_and_full:.0f}"]))
        rows[-1] += '\\\\[-2pt]'
    three = 'Women & 18 to 44 & Men'
    longtable('@{}llrrrrrrrrrrr@{}',
              ' &  & \\multicolumn{3}{c}{On both original lists} & \\multicolumn{3}{c}{Lost a place twice} & \\multicolumn{3}{c}{Gained a place twice} & \\multicolumn{2}{c}{All panels}\\\\\n'
              f'Sample & Method trained on both outcomes & {three} & {three} & {three} & Lost & Also twice', rows, 'method')
    # ---- dementia at 5 years with redrawn development centers
    rd = pd.read_csv(T / 'recurrence/redrawn_centers.csv').set_index(['task', 'evaluation', 'model'])
    rows, four = [], ['boost', 'resnet', 'transformer', 'tabicl']
    for task, e, lab, methods in (('nacc_dem', 'unchanged', 'Development', four), ('nacc_dem', 'redrawn', 'Development and evaluation', four),
                                  ('nacc_faq', 'unchanged', 'Development', ['tabicl']), ('nacc_faq', 'redrawn', 'Development and evaluation', ['tabicl'])):
        if e == 'unchanged':
            rows.append('\\multicolumn{10}{@{}l}{\\textit{' + {'nacc_dem': 'Dementia at 5 years', 'nacc_faq': 'Functional impairment'}[task] + '}}')
        for n, k in enumerate(methods):
            q = rd.loc[(task, e, k)]
            rows.append(' & '.join([lab if n == 0 else '', MNAME[k], f'{q.moved:.0f}', f'{q.same_share:.0f}', f'{q.opposite_share:.0f}', sg(q.difference, 0),
                                    ci(q.difference_lo, q.difference_hi, 0), f'{q.same_larger:.0f}', sg(q.net_recurring, 1), ci(q.net_recurring_lo, q.net_recurring_hi, 1)]))
        rows[-1] += '\\\\[-2pt]'
    longtable('@{}llrrrrcrrc@{}',
              ' &  &  & \\multicolumn{4}{c}{Of the places moved (\\%)} &  & \\multicolumn{2}{c}{Recurring moves}\\\\\n'
              'Centers redrawn & New model & Moved (\\%) & Recurred & Reversed & \\multicolumn{2}{c}{Difference (95\\% range)} & Draws & \\multicolumn{2}{c}{Net cases (95\\% range)}', rows, 'redraw')
    # ---- the recurring cases of MEPS by the reason for the stay
    wd = pd.read_csv(T / 'meps/recurring_by_reason.csv').set_index(['rule', 'reference', 'model']).sort_index()
    rows = []
    for rule, ref, lab in (('one list', 'logistic', 'Against logistic regression'), ('one list', 'logistic_rcs', 'Against the spline regression'),
                           ('one list per panel', 'logistic', 'Against logistic regression, 20\\% of places in each panel')):
        rows.append('\\multicolumn{14}{@{}l}{\\textit{' + lab + '}}')
        for k in four:
            q = wd.loc[(rule, ref, k)]
            rows.append(' & '.join([MNAME[k], *(f'{q[c]:.1f}' for c in ('birth_gained', 'target_gained', 'birth_lost', 'target_lost')),
                                    *(v for c in ('birth_net', 'target_net', 'all_net', 'birth_less_target') for v in (sg(q[c], 1), ci(q[c + '_lo'], q[c + '_hi'], 1))),
                                    f'{q.birth_share_net:.0f}']))
        rows[-1] += '\\\\[-2pt]'
    longtable('@{}lrrrrrcrcrcrcr@{}',
              ' & \\multicolumn{2}{c}{Gained twice} & \\multicolumn{2}{c}{Lost twice} & \\multicolumn{8}{c}{Net (95\\% CI)} & Birth,\\\\\n'
              'New model & Birth & Target & Birth & Target & \\multicolumn{2}{c}{Birth} & \\multicolumn{2}{c}{Target} & \\multicolumn{2}{c}{All} & \\multicolumn{2}{c}{Birth minus target} & \\% of net', rows, 'reason')
    # ---- the same when only later stays count
    wh = pd.read_csv(T / 'meps/later_window.csv').set_index(['sample', 'trained', 'counted']).sort_index()
    wc = pd.read_csv(T / 'meps/later_window_contrasts.csv').set_index(['sample', 'counted'])
    wo = pd.read_csv(T / 'meps/later_window_pairs_pooled.csv').set_index(['sample', 'counted', 'difference_in'])      # what the tables of every 2 lists allow
    WIN, rows = {'year': 'Whole year', 'after': 'After the interview', 'late': 'July to December'}, []
    for smp, lab in (('panels 22 and 23', 'Panels 22 and 23'), ('panel 24', 'Panel 24')):
        rows.append('\\multicolumn{12}{@{}l}{\\textit{' + lab + '}}')
        for tr_, co in (('year', 'year'), ('year', 'after'), ('after', 'after'), ('year', 'late'), ('late', 'late')):
            q = wh.loc[(smp, tr_, co)]
            rows.append(' & '.join([WIN[tr_], WIN[co], f'{int(q.birth_cases)}', f'{int(q.target_cases):,}',
                                    *(v for c in ('birth_net', 'target_net', 'all_net', 'birth_less_target') for v in (sg(q[c], 1), ci(q[c + '_lo'], q[c + '_hi'], 1)))]))
        rows[-1] += '\\\\[-2pt]'
    longtable('@{}llrrrcrcrcrc@{}',
              ' &  & \\multicolumn{2}{c}{Cases} & \\multicolumn{8}{c}{Net among the recurring moves, per 1,000 places (95\\% CI)}\\\\\n'
              'Trained on stays & Stays counted & Birth & Target & \\multicolumn{2}{c}{Birth} & \\multicolumn{2}{c}{Target} & \\multicolumn{2}{c}{All} & \\multicolumn{2}{c}{Birth minus target}', rows, 'window')
    # ---- the same people, stays and resamples: models trained on the whole year or on the months counted
    rows = []
    for smp, lab in (('panels 22 and 23', 'Panels 22 and 23, one list'), ('panels 22 and 23, a list for each', 'Panels 22 and 23, a list for each panel'), ('panel 24', 'Panel 24')):
        rows.append('\\multicolumn{11}{@{}l}{\\textit{' + lab + '}}')
        for c, name, k in (('moved', 'Places moved on a half', 0), ('target_share_gained_half', '\\quad gained by target cases, \\%', 1),
                           ('places_gained', 'Places gained twice', 0), ('target_gained', '\\quad by target cases', 1), ('target_share_gained', '\\quad by target cases, \\%', 1),
                           ('places_lost', 'Places lost twice', 0), ('target_lost', '\\quad by target cases', 1), ('target_share_lost', '\\quad by target cases, \\%', 1),
                           ('target', 'Target cases, net', 1), ('birth', 'Births, net', 1), ('all', 'All cases, net', 1)):
            show = (lambda v: sg(v, k)) if c in ('target', 'birth', 'all') else (lambda v: f'{v:.{k}f}')
            cells = [name]
            for w in ('late', 'after'):
                q = wc.loc[(smp, w)]
                cells += [show(q[f'{c}_year']), show(q[f'{c}_window']), sg(q[f'{c}_difference'], k), ci(q[f'{c}_difference_lo'], q[f'{c}_difference_hi'], k),
                          ci(*wo.loc[(smp, w, c), ['low', 'high']], k) if (smp, w, c) in wo.index else '']
            rows.append(' & '.join(cells))
        rows[-1] += '\\\\[-2pt]'
    longtable('@{}lrrrccrrrcc@{}',
              ' & \\multicolumn{5}{c}{Stays from July to December} & \\multicolumn{5}{c}{Stays after the interview}\\\\\n'
              ' & Whole & Months & \\multicolumn{2}{c}{Difference} & Pairs of & Whole & Months & \\multicolumn{2}{c}{Difference} & Pairs of\\\\\n'
              'Per 1,000 places & year & counted & \\multicolumn{2}{c}{(95\\% CI)} & lists & year & counted & \\multicolumn{2}{c}{(95\\% CI)} & lists', rows, 'sides')
    # ---- which added variables carry the gain
    d = pd.read_csv(T / 'replacement/added_predictors.csv')
    name = {'a4_amyloid': 'A4 amyloid', 'habshd_amyloid': 'HABS-HD amyloid'}
    gene = lambda v: v.replace('which assays were run', 'assay indicators').capitalize().replace('apoe', '\\textit{APOE}')
    rows, last = [], None
    for q in d[d.task != 'ideas_amyloid'].itertuples():
        key = (q.task, q.sample)
        head = (f'{name[q.task]}' + ('' if q.sample == 'all' else ', ' + q.sample) + f': {q.n:,} scanned, {q.cases:,} positive') if key != last else ''
        if key != last and rows:
            rows[-1] += '\\\\[-2pt]'
        last = key
        rows.append(' & '.join([head, MNAME[q.model].replace(' regression', '').replace('Gradient b', 'B'), gene(q.set_ref),
                                gene(q.set_new), pc(q.share), sg(q.net, 1),
                                sg(100 * q.capture_diff, 2), ci(q.capture_diff_lo, q.capture_diff_hi, 2, 100),
                                f'{100 * q.yield_ref:.1f} to {100 * q.yield_new:.1f}']))
    longtable('@{}>{\\raggedright\\arraybackslash}p{27mm}lllrrrcc@{}',
              'Task and sample & Method & Current predictors & New predictors & Moved (\\%) & '
              'Net cases & \\multicolumn{2}{c}{Capture difference (95\\% CI)} & Cases per 100 places', rows, 'decompose')
    # ---- who competes for places in NACC
    n = pd.read_csv(T / 'replacement/candidate_pool.csv')
    n = n[n.reference == 'logistic']
    extra = pd.read_csv(T / 'replacement/allocation_rules.csv')          # the rules that are not in the first table, for the 4 methods
    extra = extra[~extra.design.isin(n.design)]
    extra = extra.assign(eligible=extra.people, places_to_unrecorded_new=extra.to_unrecorded * extra.places / 100, share=extra.moved / 100, share_lo=extra.moved_lo / 100,
                         share_hi=extra.moved_hi / 100, capture_diff=extra.capture_diff / 100, capture_diff_lo=extra.capture_diff_lo / 100,
                         capture_diff_hi=extra.capture_diff_hi / 100)
    rank = {d: k for k, d in enumerate(['recorded outcome, within stage', 'recorded outcome, within center and stage', 'recorded outcome, single list',
                                        'all eligible, within stage', 'all eligible, within center and stage', 'all eligible, single list'])}
    n = pd.concat([n, extra[[c for c in n.columns if c in extra.columns]]], ignore_index=True)
    n = n.iloc[np.argsort(n.design.map(rank).to_numpy(), kind='stable')]
    assert n.design.nunique() == 6
    rows, last = [], None
    for q in n.itertuples():
        head = q.design.capitalize() if q.design != last else ''
        if q.design != last and rows:
            rows[-1] += '\\\\[-2pt]'
        last = q.design
        rows.append(' & '.join([head, MNAME[q.model], f'{q.eligible:,}', f'{q.places:,.1f}',
                                f'{100 * q.places_to_unrecorded_new / q.places:.1f}', pc(q.share),
                                f'{pc(q.share_lo)} to {pc(q.share_hi)}', sg(q.net_recorded, 1),
                                sg(100 * q.capture_diff, 2), ci(q.capture_diff_lo, q.capture_diff_hi, 2, 100)]))
    longtable('@{}>{\\raggedright\\arraybackslash}p{40mm}lrrrrcrrc@{}',
              'Candidates and allocation of places & New model & People & Places & To unrecorded (\\%) & '
              '\\multicolumn{2}{c}{Moved, \\% (95\\% CI)} & Net cases & \\multicolumn{2}{c}{Capture difference (95\\% CI)}',
              rows, 'pool')
    # ---- the four lists among everyone who is eligible in NACC
    h = pd.read_csv(T / 'recurrence/all_eligible.csv')
    rows, last = [], None
    for q in h.itertuples():
        head = q.design.capitalize() if q.design != last else ''
        if q.design != last and rows:
            rows[-1] += '\\\\[-2pt]'
        last = q.design
        lost = f'{q.lost_unrecorded:.0f}' if q.people > 2993 else '--'
        gained = f'{q.gained_unrecorded:.0f}' if q.people > 2993 else '--'
        rows.append(' & '.join([head, MNAME[q.model], f'{q.moved:.1f}', f'{q.same_share:.1f}', f'{q.opposite_share:.1f}', f'{q.difference:.1f}',
                                f'{q.difference_lo:.1f} to {q.difference_hi:.1f}', gained, lost, sg(q.net_recorded, 1), ci(q.net_recorded_lo, q.net_recorded_hi, 1)]))
    longtable('@{}>{\\raggedright\\arraybackslash}p{38mm}lrrrrcrrrc@{}',
              '{} & {} & {} & {} & {} & {} & {} & \\multicolumn{2}{c}{Without outcome (\\%)} & {} & {}\\\\\n'
              'Candidates and allocation of places & New model & Moved (\\%) & Recurred & Reversed & \\multicolumn{2}{c}{Difference (95\\% CI)} & '
              'Gained & Lost & \\multicolumn{2}{c}{Net cases (95\\% CI)}', rows, 'poolrecur')
    # ---- the same people among all who were on both lists of the regression
    h = h[h.design.str.startswith('all eligible')]
    assert len(h) == 12
    rows, last = [], None
    for q in h.itertuples():
        if q.design != last and rows:
            rows[-1] += '\\\\[-2pt]'
        rows.append(' & '.join([q.design.split(', ')[1].capitalize() if q.design != last else '', MNAME[q.model], f'{q.current_unrecorded:.1f}', f'{q.lost_unrecorded:.1f}',
                                sg(q.lost_less_current, 1), ci(q.lost_less_current_lo, q.lost_less_current_hi, 1), f'{q.recorded_who_lose:.1f}', f'{q.unrecorded_who_lose:.1f}',
                                sg(q.who_lose_difference, 1), ci(q.who_lose_difference_lo, q.who_lose_difference_hi, 1),
                                *(f'{v:.0f}' for v in (q.lost_died, q.lost_open, q.lost_later, q.lost_none))]))
        last = q.design
    longtable('@{}>{\\raggedright\\arraybackslash}p{22mm}lrrrcrrrcrrrr@{}',
              ' &  & \\multicolumn{4}{c}{Without a recorded outcome (\\%)} & \\multicolumn{4}{c}{Lose their place twice (\\%)} & \\multicolumn{4}{c}{Follow-up (\\%)}\\\\\n'
              'Allocation of places & New model & On both lists & Lost twice & \\multicolumn{2}{c}{Difference (95\\% CI)} & Recorded & Not recorded & '
              '\\multicolumn{2}{c}{Difference (95\\% CI)} & Died & Open & Later & None', rows, 'poolshare')


def scope_and_periods(have):
    """Halves that share no unit, development periods, and training outcomes by capacity."""
    four = ['boost', 'resnet', 'transformer', 'tabicl']
    pc = lambda v: f'{100 * v:.1f}'
    EV, NEW = 'panels 22 and 23', 'panel 24'
    # ---- halves that share no unit
    u = pd.read_csv(T / 'recurrence/separate_units.csv')
    u = u[np.isclose(u.alpha, 0.20)].set_index(['task', 'model'])
    old = pd.read_csv(T / 'recurrence/intervals.csv').set_index(['task', 'model'])
    rows = []
    for t in [k for k in have if k in set(u.reset_index().task)]:
        for n, m in enumerate(four):
            q = u.loc[(t, m)]
            rows.append(' & '.join([f'{SHORT[t]} ({int(q.units)} {q.unit})' if n == 0 else '', MNAME[m], pc(q.change_random), pc(q.same_share_random),
                                    pc(q.opposite_share_random), sg(old.loc[(t, m)].net_per1000, 1), pc(q.change), pc(q['again']), pc(q.same_share), pc(q.opposite_share),
                                    sg(1000 * (q.gain_recurring - q.loss_recurring) / q.places, 1),
                                    f'{int(q.excess_positive)} of {int(q.splits)}',
                                    f'{int(q.both_ahead)} / {int(q.both_behind)} / {int(q.signs_differ)} / {int(q.tie)}']))
        rows[-1] += '\\\\[-2pt]'
    longtable('@{}>{\\raggedright\\arraybackslash}p{33mm}lrrrrrrrrrrr@{}',
              ' &  & \\multicolumn{4}{c}{Random halves} & \\multicolumn{7}{c}{Halves that share no unit}\\\\\n'
              'Task (units) & New model & Moved & Recurred & Reversed & Net & Moved & Again & Recurred & Reversed & Net & Splits & Signs', rows, 'units')
    # ---- 2 development periods in MEPS
    e = pd.read_csv(T / 'meps/periods.csv')
    e = e.set_index(['first', 'second', 'sample', 'change'])
    rows = []
    for smp, lab in ((EV, 'Panels 22 and 23'), (NEW, 'Panel 24')):
        for n, m in enumerate([*four, 'mean of 4']):
            q = e.loc[('13-16', '18-21', smp, f'any|logistic -> any|{m}')]
            one = lambda v: '' if m == 'mean of 4' else f'{v:,.0f}'
            rows.append(' & '.join([f'{lab}, method changed' if n == 0 else '', MNAME.get(m, 'Mean of the four'), one(q.moved), f'{q.same_share:.1f}',
                                    f'{q.same_share_lo:.1f} to {q.same_share_hi:.1f}', f'{q.opposite_share:.1f}', one(q.gain_weight), one(q.loss_weight),
                                    sg(q.net_birth, 1), ci(q.net_birth_lo, q.net_birth_hi, 1), sg(q.net_target, 1), ci(q.net_target_lo, q.net_target_hi, 1)]))
        q = e.loc[('13-16', '18-21', smp, 'any|logistic -> other|logistic')]
        rows.append(' & '.join([f'{lab}, training outcome changed', 'Logistic regression', f'{q.moved:,.0f}', f'{q.same_share:.1f}',
                                f'{q.same_share_lo:.1f} to {q.same_share_hi:.1f}', f'{q.opposite_share:.1f}', f'{q.gain_weight:.0f}', f'{q.loss_weight:.0f}',
                                sg(q.net_birth, 1), ci(q.net_birth_lo, q.net_birth_hi, 1), sg(q.net_target, 1), ci(q.net_target_lo, q.net_target_hi, 1)]) + '\\\\[-2pt]')
    longtable('@{}>{\\raggedright\\arraybackslash}p{29mm}lrrcrrrrcrc@{}',
              ' &  &  & \\multicolumn{3}{c}{Moved again (\\%)} & \\multicolumn{2}{c}{Recurring places} & \\multicolumn{4}{c}{Net cases among recurring changes (95\\% CI)}\\\\\n'
              'Sample and change & New model & Moved & \\multicolumn{2}{c}{Recurred (95\\% CI)} & Reversed & Gained & Lost & \\multicolumn{2}{c}{Only stays to give birth} & '
              '\\multicolumn{2}{c}{Target}', rows, 'eras')
    # ---- training outcome against method, by capacity and starting regression
    r = pd.read_csv(T / 'meps/training_outcome.csv')
    jo = pd.read_csv(T / 'meps/time_limits.csv')
    ju = pd.read_csv(T / 'meps/july_contrasts.csv').set_index(['sample', 'contrast']).sort_index()

    def cell(smp, models, a, contrast, model):
        q = r[(r['sample'] == smp) & (r.models == models) & np.isclose(r.alpha, a) & (r.contrast == contrast) & (r.model == model)]
        assert len(q) == 1, (smp, models, a, contrast, model)
        return f'{sg(q.estimate.iloc[0], 2)} & {ci(q.lo.iloc[0], q.hi.iloc[0], 2)}'

    rows = []
    for ref, name in (('logistic', 'logistic'), ('logistic_rcs', 'spline')):
        for smp, lab in ((EV, 'Panels 22 and 23'), (NEW, 'Panel 24')):
            lines = [('as analyzed', a, f'{100 * a:.0f}\\%') for a in (0.05, 0.10, 0.20, 0.30)] + [('without total expenditure', 0.20, '20\\%, no expenditure')]
            for n, (models, a, what) in enumerate(lines):
                rows.append(' & '.join([f'{lab}, {name} regression' if n == 0 else '', what, cell(smp, models, a, 'training on the target', ref),
                                        cell(smp, models, a, f'change of method, any stay, from {ref}', 'mean of 4'),
                                        cell(smp, models, a, f'training on the target minus change of method, from {ref}', 'mean of 4'),
                                        cell(smp, models, a, f'change of method, target, from {ref}', 'mean of 4')]))
            z = jo[(jo['sample'] == smp) & (jo.models == 'noexp') & (jo.reference == ref) & (jo.outcome == 'after3_target')].set_index('change')
            rows.append(' & '.join(['', '20\\%, no expenditure, later stays'] + [f'{sg(z.loc[k].estimate, 2)} & {ci(z.loc[k].lo, z.loc[k].hi, 2)}' for k in
                                                                             ('training outcome', 'method, mean of 4', 'difference', 'all on the target')]))
            if ref == 'logistic':
                rows.append(' & '.join(['', '20\\%, no expenditure, July to December'] + [f'{sg(ju.loc[(smp, k)].points, 2)} & {ci(ju.loc[(smp, k)].lo, ju.loc[(smp, k)].hi, 2)}' for k in
                                        ('another training outcome', 'another algorithm', 'outcome minus algorithm', 'all on the target')]))
            rows[-1] += '\\\\[-2pt]'
    longtable('@{}>{\\raggedright\\arraybackslash}p{30mm}lrcrcrcrc@{}',
              ' &  & \\multicolumn{6}{c}{From a regression trained on any stay} & \\multicolumn{2}{c}{All trained on the target}\\\\\n'
              'Sample and regression & Capacity & \\multicolumn{2}{c}{Trained on the target} & \\multicolumn{2}{c}{Replaced by a method} & \\multicolumn{2}{c}{Difference} & '
              '\\multicolumn{2}{c}{Methods against regression}', rows, 'retarget')


def different_methods(have):
    """Moves that recur between different methods."""
    four = ['boost', 'resnet', 'transformer', 'tabicl']
    x = pd.read_csv(T / 'recurrence/different_methods.csv')
    x = x[np.isclose(x.alpha, 0.20)].set_index(['task', 'first', 'second'])
    pairs = [(m, n) for i, m in enumerate(four) for n in four[i + 1:]]
    two = lambda s, o: f'{100 * s:.0f} / {100 * o:.0f}'
    rows, own_all, cross_all = [], [], []
    for t in have:
        own = [x.loc[(t, m, m)] for m in four]
        cross = [x.loc[(t, *p)] for p in pairs]
        own_all += own
        cross_all += cross
        rows.append(' & '.join([SHORT[t]] + [two(q.same_share, q.opposite_share) for q in own + cross]))
    med = lambda qs: two(float(np.median([q.same_share for q in qs])), float(np.median([q.opposite_share for q in qs])))
    rows[-1] += '\\\\[-2pt]'
    rows.append(' & '.join(['Median over tasks'] + [med(own_all[i::4]) for i in range(4)] + [med(cross_all[i::6]) for i in range(6)]))
    s = pd.read_csv(T / 'recurrence/different_methods_spline.csv').set_index(['task', 'first', 'second'])
    med_ = lambda f, g: two(s.xs((f, g), level=[1, 2]).same_share.median(), s.xs((f, g), level=[1, 2]).opposite_share.median())
    rows.append(' & '.join(['Median, spline reference'] + [med_(m, m) for m in four] + [med_(*p) for p in pairs]))
    B, R, F, I = 'Boosting', 'Residual', 'Transf.', 'TabICL'
    longtable('@{}lrrrrrrrrrr@{}',
              ' & \\multicolumn{4}{c}{The same method on both halves} & \\multicolumn{6}{c}{Different methods on the two halves}\\\\\n'
              f'Task & {B} & {R} & {F} & {I} & {B}, {R} & {B}, {F} & {B}, {I} & {R}, {F} & {R}, {I} & {F}, {I}', rows, 'cross')


def converged():
    """The main results with the regression of the paper and with the one solved to convergence."""
    d = pd.read_csv(T / 'replacement/converged_regression.csv')
    TITLE = {'40 replacements of the regression': 'Forty replacements of the linear regression', 'recurrence on two halves': 'Recurrence on two halves',
             'cases of the recurring moves': 'Cases of the recurring moves', 'hospital stays, panels 22 and 23': 'MEPS, panels 22 and 23',
             'hospital stays, panel 24': 'MEPS, Panel 24'}
    rows = []
    for part, block in d.groupby('part', sort=False):
        rows.append(f'\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{TITLE[part]}}}}}')
        for q in block.itertuples():
            name = q.quantity[0].upper() + q.quantity[1:]
            m = re.fullmatch('(.*), July to December, trained on these months minus on the whole year, (.*)', q.quantity)
            name = (f'July to December, training period changed: {m[1]}, {m[2]}' if m else name).replace('%', '\\%').replace('panel 24', 'Panel 24')
            signed = 'points' in name or 'net cases per 1,000 places' in name.lower() or 'only stays to give birth' in name or bool(m)
            digits = 2 if 'points' in name else 1 if signed or 'median' in name and 'Places moved' not in name else 0
            show = (lambda v: sg(v, digits)) if signed else (lambda v: f'{v:,.{digits}f}')
            limits = lambda lo, hi: ci(lo, hi, digits) if np.isfinite(lo) else ''
            rows.append(' & '.join([name, show(q.value), limits(q.lo, q.hi), show(q.solved_value), limits(q.solved_lo, q.solved_hi)]))
        rows[-1] += '\\\\[-2pt]'
    longtable('@{}lrcrc@{}', 'Result & \\multicolumn{2}{c}{Main analysis} & \\multicolumn{2}{c}{Solved}', rows, 'converged')
    g, rows = pd.read_csv(T / 'replacement/converged_regression_groups.csv').set_index(['window', 'sample', 'group']), []
    for w, window in (('year', 'Whole year'), ('late', 'July to December')):
        for smp, lab in (('panels 22 and 23', 'panels 22 and 23'), ('panel 24', 'Panel 24')):
            rows.append(f'\\multicolumn{{14}}{{@{{}}l}}{{\\textit{{{window}, {lab}}}}}')
            for group, name in (('all', 'All'), ('men', 'Men'), ('women 18-44', 'Women aged 18 to 44'), ('women 45+', 'Women aged 45 or older')):
                q = g.loc[(w, smp, group)]
                rows.append(' & '.join([name, f'{q.cases:,.0f}'] + [v for s in ('', 'solved_') for v in (f"{q[s + 'before']:.0f}", f"{q[s + 'after']:.0f}", sg(q[s + 'net'], 0),
                                       ci(q[s + 'net_lo'], q[s + 'net_hi'], 0), f"{q[s + 'gained_twice']:.0f}", f"{q[s + 'lost_twice']:.0f}")]))
            rows[-1] += '\\\\[-2pt]'
    one = 'Before & After & \\multicolumn{2}{c}{Change (95\\% CI)} & Gained & Lost'
    longtable('@{}lrrrrcrrrrrcrr@{}', ' &  & \\multicolumn{6}{c}{Main analysis} & \\multicolumn{6}{c}{Solved}\\\\\n' + f'Group & Cases & {one} & {one}', rows, 'convgroups')


def described():
    """The participants, calibration, and the cases who lose their place."""
    races = ['Asian', 'Black', 'Hispanic', 'White']
    with_percent = lambda v, n: f'{n_(v)} ({100 * v / n:.1f})'
    p = pd.read_csv(T / 'participants.csv').set_index(['sample', 'task'])
    rows = []
    for sample, title in (('evaluation', 'Evaluation samples'), ('development', 'Development samples')):
        rows.append(f'\\multicolumn{{10}}{{@{{}}l}}{{\\textit{{{title}}}}}')
        for t in ORDER:
            q = p.loc[(sample, t)]
            cells = [SHORT[t], n_(q.n), with_percent(q.cases, q.n), f'{q.age_mean:.1f} ({q.age_sd:.1f})', with_percent(q.female, q.n)]
            if t == 'gusto_mort':                        # not in the public file
                cells += ['--'] * 5
            else:                                        # two sources have no separate category for Asian participants
                none = ['Asian'] if t in ('habshd_amyloid', 'nhanes_mort') else []
                assert all(q[k] == 0 for k in none)
                cells += ['--' if k in none else with_percent(q[k], q.n) for k in races] + [with_percent(q['Other or multiple'] + q['Not recorded'], q.n)]
            rows.append(' & '.join(cells))
        q = p.loc[(sample, 'all, NACC once')]
        rows.append(' & '.join(['All, NACC counted once', n_(q.n), '--', f'{q.age_mean:.1f} ({q.age_sd:.1f})', with_percent(q.female, q.n)] + ['--'] * 5) + '\\\\[-2pt]')
    longtable('@{}lrrrrrrrrr@{}', 'Task & People & Cases (\\%) & Age, y, mean (SD) & Women (\\%) & Asian (\\%) & Black (\\%) & Hispanic (\\%) & White (\\%) & \\multicolumn{1}{r}{Other, multiple,}\\\\\n'
              ' &  &  &  &  &  &  &  &  & \\multicolumn{1}{r}{or not recorded (\\%)}', rows, 'people')
    # ---- NACC, outcome recorded or not
    d = pd.read_csv(T / 'nacc_recorded.csv')
    rows = []
    for q in d.itertuples():
        mean = q.values == 'mean and SD'
        k = 2 if q.characteristic.startswith(('CDR', 'FAQ')) else 1
        cell = (lambda v, s, n: f'{v:.{k}f} ({s:.{k}f})') if mean else (lambda v, s, n: with_percent(v, n))
        rows.append(' & '.join([q.characteristic + (', mean (SD)' if mean else ', No. (\\%)'), cell(q.recorded, q.recorded_sd_or_percent, q.known_recorded), n_(q.known_recorded),
                                cell(q.not_recorded, q.not_recorded_sd_or_percent, q.known_not_recorded), n_(q.known_not_recorded), sg(q.standardized_difference, 2)]))
    a, b = d.known_recorded.max(), d.known_not_recorded.max()
    longtable('@{}lrrrrr@{}', f' & \\multicolumn{{2}}{{c}}{{Recorded at 5 years ({n_(a)})}} & \\multicolumn{{2}}{{c}}{{Not recorded ({n_(b)})}} & Standardized\\\\\n'
              'Characteristic at baseline & Value & Known for & Value & Known for & difference', rows, 'recorded')
    # ---- calibration of the models fitted on all development participants
    d = pd.read_csv(T / 'replacement/calibration.csv').set_index(['task', 'model'])
    zoo = ['logistic', 'logistic_rcs', 'boost', 'resnet', 'transformer', 'tabicl']
    longtable('@{}lrrrrrr@{}', 'Task & ' + ' & '.join(MNAME[k] for k in zoo),
              [' & '.join([SHORT[t]] + [f"{d.loc[(t, k)].ratio:.2f} / {d.loc[(t, k)].slope:.2f}" for k in zoo]) for t in ORDER], 'calibration')
    # ---- cases who lose their place
    d = pd.read_csv(T / 'replacement/displaced_cases.csv').set_index(['task', 'model_new'])
    longtable('@{}lrrrrrr@{}', ' &  & Reached by & \\multicolumn{4}{c}{Lose their place when it is replaced (\\%)}\\\\\nTask & Cases & the regression & ' + ' & '.join(MNAME[k] for k in MODELS[1:]),
              [' & '.join([SHORT[t], n_(d.loc[t].cases.iloc[0]), n_(d.loc[t].reached_ref.iloc[0], 1)] + [f'{d.loc[(t, k)].percent_displaced:.1f}' for k in MODELS[1:]]) for t in ORDER], 'displaced')


def four_lists():
    """Information about the recurring moves in the counts of cases on several lists."""
    # ---- the seven counts, split by split
    d, m = pd.read_csv(T / 'recurrence/seven_counts_splits.csv'), pd.read_csv(T / 'recurrence/seven_counts.csv')
    m = m[m.model == 'tabicl'].set_index('task')
    cols = ['both current', 'both new', 'both new, current 1', 'both new, current 2', 'both current, new 1', 'both current, new 2', 'all four', 'gained twice', 'lost twice', 'net']
    rows = []
    for t, title in (('nacc_dem', 'NACC, dementia at 5 years'), ('meps_admit', 'MEPS, any hospital stay')):
        q = d[(d.task == t) & (d.model == 'tabicl')]
        rows.append(f'\\multicolumn{{11}}{{@{{}}l}}{{\\textit{{{title}}}}}')
        rows += [' & '.join([str(s)] + [n_(q[c][i], 1) if q[c][i] >= 0 else sg(q[c][i], 1) for c in cols]) for i, s in q.split.items()]
        mean = q[cols].mean()
        assert len(q) == 10 and all(abs(1000 * mean[c] / q.places.iloc[0] - m.loc[t, c]) < 1e-9 for c in cols)
        rows.append(' & '.join(['Mean'] + [n_(mean[c], 1) if mean[c] >= 0 else sg(mean[c], 1) for c in cols]) + '\\\\[-2pt]')
    longtable('@{}lrrrrrrrrrr@{}', 'Split & C1, C2 & N1, N2 & N1, N2, C1 & N1, N2, C2 & C1, C2, N1 & C1, C2, N2 & All four & Gained twice & Lost twice & Net', rows, 'seven')
    # ---- in how many of the 40 replacements each record leaves something open
    b, x = pd.read_csv(T / 'recurrence/pairs_of_lists.csv'), pd.read_csv(T / 'recurrence/three_lists.csv')
    assert len(b) == len(x) == 40
    number = lambda e: int((b['high' + e] - b['low' + e] > 1e-6).sum())
    rows = [f"Tables of every two lists & {number('_free')} & {int(b.both_signs_free.sum())} & {number('_free')} & Not shown",
            f"\\hspace{{2.5mm}}and how many people have each pattern & {number('')} & {int(b.both_signs.sum())} & {number('')} & Not shown",
            f'Tables of every three lists & 0 & 0 & {int((x.open_splits_free > 0).sum())} & Not shown', f'\\hspace{{2.5mm}}and how many people have each pattern & 0 & 0 & {int((x.open_splits > 0).sum())} & Not shown',
            'Table of the 16 patterns & 0 & 0 & 0 & Not shown', 'Lists joined person by person & 0 & 0 & 0 & Shown']
    longtable('@{}lcccc@{}', ' & \\multicolumn{2}{c}{Net cases of the recurring moves} & Cases gained twice and cases lost twice & People\\\\\n'
              'Record of the four lists & Number open & Direction open & Numbers open & moved', rows, 'records')
    # ---- the limits that pairs of lists leave
    b, c = b.set_index(['task', 'model']), pd.read_csv(T / 'recurrence/intervals.csv').set_index(['task', 'model'])
    rows = []
    for t in ORDER:
        for n, k in enumerate(MODELS[1:]):
            q, z = b.loc[(t, k)], c.loc[(t, k)]
            assert abs(q.net - z.net_per1000) < 1e-6
            rows.append(' & '.join([SHORT[t] if n == 0 else '', MNAME[k], sg(q.net, 1), ci(z.net_per1000_lo, z.net_per1000_hi, 1),
                                    *(ci(q['low' + e], q['high' + e], 1) for e in ('_free', '_free_sex', '_free_sex_age', ''))]))
        rows[-1] += '\\\\[-2pt]'
    longtable('@{}llrccccc@{}', ' &  & \\multicolumn{2}{c}{Four lists} & \\multicolumn{4}{c}{Limits from pairs of lists}\\\\\n'
              'Task & New model & Net & (95\\% CI) & Pairs of lists & by sex or gender & and third of age & with pattern sizes', rows, 'bounds')


def main():
    t = tasks()
    t.to_csv(T / 'tasks.csv', index=False)
    OUT.mkdir(parents=True, exist_ok=True)
    s = r'''{\footnotesize\setlength{\tabcolsep}{2.2pt}\renewcommand{\arraystretch}{1.16}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}>{\raggedright\arraybackslash}p{29.5mm}>{\raggedright\arraybackslash}p{16mm}>{\raggedright\arraybackslash}p{22.5mm}rr>{\raggedright\arraybackslash}p{13mm}>{\raggedright\arraybackslash}p{19mm}r@{}}
\toprule
Decision under limited capacity & Source & Outcome & \multicolumn{1}{c}{Development} & \multicolumn{1}{c}{Evaluation} & Split & Strata & Predictors\\
\midrule
'''
    for r in t.itertuples():
        s += (f'{r.decision} & {r.source} & {r.outcome} & {r.dev_n:,} ({r.dev_cases:,}) & '
              f'{r.test_n:,} ({r.test_cases:,}) & {r.split} & {r.strata} & {r.predictors}\\\\\n')
    s += r'''\bottomrule
\end{tabular*}\par}
'''
    (OUT / 'T_tasks.tex').write_text(s)
    print(t[['task', 'dev_n', 'dev_cases', 'test_n', 'test_cases', 'groups', 'predictors']].to_string(index=False))
    supplementary()
    recurrence_and_meps([k for k in ORDER if k in set(t.task)])
    scope_and_periods([k for k in ORDER if k in set(t.task)])
    different_methods([k for k in ORDER if k in set(t.task)])
    converged()
    described()
    four_lists()
    independent = t[t.task != 'nacc_faq']
    print('evaluation participants (NACC counted once):', int(independent.test_n.sum()),
          'development:', int(independent.dev_n.sum()))


if __name__ == '__main__':
    main()
