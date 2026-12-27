"""The participants, calibration, cases who lose their place, and the seven counts. Aggregate outputs only.

    python -m study.audit.describe

Writes in results/:
  participants.csv                        age, sex, race and ethnicity in the development and the evaluation sample of every task
  nacc_recorded.csv                       everyone eligible at the evaluation centers of NACC, with and without a recorded outcome
  replacement/calibration.csv             observed over expected cases, calibration slope and intercept of every model
  replacement/displaced_cases.csv         the cases on the current list who lose their place in each of the 40 replacements
  recurrence/seven_counts_splits.csv      cases on both current lists, on both new lists, on every three lists and on all four, for
  recurrence/seven_counts.csv             each of the 40 replacements: every split, and per 1,000 places on average
Race and ethnicity are never predictors. A person of Hispanic ethnicity is counted as Hispanic, where the source records it.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from study.audit.attributes import nacc_race
from study.audit.intervals import ALPHA, SPLITS, T, TASKS, load
from study.audit.replacement import scores
from study.models.zoo import load_task
from study.paths import NACC

LEVELS = ('White', 'Black', 'Hispanic', 'Asian', 'Other or multiple')
MISSING = 'Not recorded'
RACE = {'white': 'White', 'caucasian': 'White', 'non-hispanic white': 'White', 'black': 'Black', 'africanamerican': 'Black',
        'non-hispanic black': 'Black', 'hispanic': 'Hispanic', 'mexican american': 'Hispanic', 'other hispanic': 'Hispanic',
        'asian': 'Asian', 'non-hispanic asian': 'Asian', 'other': 'Other or multiple', 'non-hispanic other or multiple': 'Other or multiple'}
METHODS = ('logistic', 'logistic_rcs', 'boost', 'resnet', 'transformer', 'tabicl')


def checked(race):
    assert set(race.dropna()) <= set(LEVELS), set(race.dropna()) - set(LEVELS)
    return race.fillna(MISSING)


def describe(age, sex, race):
    row = dict(n=len(age), age_mean=age.mean(), age_sd=age.std(ddof=1), age_missing=int(age.isna().sum()), female=int((sex == 'female').sum()),
               male=int((sex == 'male').sum()), sex_missing=int((~sex.isin(['female', 'male'])).sum()))
    row |= {k: int((race == k).sum()) for k in (*LEVELS, MISSING)}
    assert row['female'] + row['male'] + row['sex_missing'] == sum(row[k] for k in (*LEVELS, MISSING)) == len(age)
    return row


def race_of(task, t, cohort):
    """The levels of the source in the 5 groups of the table."""
    if not task.startswith('nacc'):
        level = t.attr_race.astype(object).where(t.attr_race.notna(), None).map(lambda v: None if v is None else str(v).lower())
        assert set(level.dropna()) <= set(RACE), set(level.dropna()) - set(RACE)
        return checked(level.map(RACE))
    return checked(nacc_race(task, t, cohort))


def participants(cohort):
    rows, once = [], {'development': [], 'evaluation': []}
    for task in TASKS:
        t, _ = load_task(task)
        t = t.assign(race=race_of(task, t, cohort))
        for sample, split in (('development', 'dev'), ('evaluation', 'test')):
            q = t[t.split == split]
            rows.append(dict(task=task, sample=sample, cases=int(q.y.sum())) | describe(q.attr_age, q.attr_sex, q.race))
            if task != 'nacc_faq':                       # the same people as in the other NACC task
                once[sample].append(q[['attr_age', 'attr_sex', 'race']])
    for sample, parts in once.items():
        q = pd.concat(parts)
        rows.append(dict(task='all, NACC once', sample=sample, cases=np.nan) | describe(q.attr_age, q.attr_sex, q.race))
    pd.DataFrame(rows).to_csv(T / 'participants.csv', index=False)
    print(pd.DataFrame(rows)[['task', 'sample', 'n', 'cases']].to_string(index=False))


def recorded(cohort):
    """Means, or numbers and percent, by whether a diagnosis is recorded in the 5-year window."""
    p = cohort[cohort.dx0.isin([0, 1]) & cohort.new_site]
    known, race = p.dem60.notna(), checked(p.race)
    rows = []
    for name, v in (('Age, y', p.age), ('Education, y', p.education), ('CDR-SB', p.x), ('MMSE', p.mmse0), ('MoCA', p.moca0), ('FAQ', p.faq0)):
        a, b = (v[k].astype(float).dropna() for k in (known, ~known))
        rows.append((name, 'mean and SD', len(a), a.mean(), a.std(ddof=1), len(b), b.mean(), b.std(ddof=1), (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)))
    for name, v in (('Women', p.female == 1), ('Impaired without dementia at baseline', p.dx0 == 1), *((k, race == k) for k in (*LEVELS, MISSING))):
        a, b = v[known], v[~known]
        rows.append((name, 'number and percent', len(a), a.sum(), 100 * a.mean(), len(b), b.sum(), 100 * b.mean(),
                     (a.mean() - b.mean()) / np.sqrt((a.mean() * (1 - a.mean()) + b.mean() * (1 - b.mean())) / 2)))
    names = ('characteristic', 'values', 'known_recorded', 'recorded', 'recorded_sd_or_percent', 'known_not_recorded', 'not_recorded', 'not_recorded_sd_or_percent', 'standardized_difference')
    pd.DataFrame(rows, columns=names).to_csv(T / 'nacc_recorded.csv', index=False)
    print('NACC: outcome recorded', int(known.sum()), 'not recorded', int((~known).sum()))


def recalibrate(y, s, slope=True):
    """Maximum likelihood of logit P = a + b s, with b = 1 when no slope is fitted."""
    logit = lambda q: q[0] + (q[1] if slope else 1.0) * s
    loss = lambda q: float(np.logaddexp(0, logit(q)).sum() - (y * logit(q)).sum())

    def gradient(q):
        e = expit(logit(q)) - y
        return np.array([e.sum(), (e * s).sum()])[:1 + slope]
    return minimize(loss, np.array([0.0, 1.0])[:1 + slope], jac=gradient, method='BFGS', options=dict(gtol=1e-6 * len(y))).x


def calibration(task):
    t, _ = load_task(task)
    y, stored, rows = t.y[t.split == 'test'].to_numpy(float), scores(task), []
    for m in METHODS:
        s = stored[f'full|{m}|0'].astype(float)
        a, b = recalibrate(y, s)
        rows.append(dict(task=task, model=m, observed=y.mean(), expected=expit(s).mean(), ratio=y.mean() / expit(s).mean(), slope=b, intercept=a,
                         intercept_slope_1=recalibrate(y, s, slope=False)[0]))
    return rows


def seven(job):
    """Cases on several lists of a split. The differences of these counts are the cases who gain, or lose, a place twice."""
    task, method = job
    _, y, _, r = load(task, ('logistic', method))
    rows = []
    for k in range(1, SPLITS + 1):
        u = {f'{name} {h + 1}': r[m, k, h].invite(ALPHA) for h in (0, 1) for name, m in (('current', 'logistic'), ('new', method))}
        on = lambda *lists: np.minimum.reduce([u[n] for n in lists]) @ y
        c = {'both current': on('current 1', 'current 2'), 'both new': on('new 1', 'new 2')}
        c |= {f'both new, current {h}': on('new 1', 'new 2', f'current {h}') for h in (1, 2)}
        c |= {f'both current, new {h}': on('current 1', 'current 2', f'new {h}') for h in (1, 2)}
        c['all four'] = on(*u)
        c['gained twice'] = c['both new'] - c['both new, current 1'] - c['both new, current 2'] + c['all four']
        c['lost twice'] = c['both current'] - c['both current, new 1'] - c['both current, new 2'] + c['all four']
        c['net'] = c['gained twice'] - c['lost twice']
        rows.append(dict(task=task, model=method, split=k, places=ALPHA * len(y), cases=y.sum()) | c)
    return rows


def displaced():
    """The cases that the current model reached and that lose their place, from the stored comparisons."""
    p = pd.read_csv(T / 'replacement/primary.csv')
    p = p[np.isclose(p.alpha, ALPHA) & (p.kind == 'algorithm') & (p.model_ref == 'logistic') & p.model_new.isin(METHODS[2:])]
    assert len(p) == 40
    d = p[['task', 'model_new', 'n', 'cases', 'places', 'gain', 'loss', 'net']].assign(reached_ref=p.capture_ref * p.cases, reached_new=p.capture_new * p.cases)
    np.testing.assert_allclose(d.reached_new - d.reached_ref, d.net, atol=1e-6)
    d = d.assign(percent_displaced=100 * d.loss / d.reached_ref, percent_gained=100 * d.gain / d.reached_ref,
                 **{f'{c}_per_1000': 1000 * d[c] / d.places for c in ('reached_ref', 'reached_new', 'gain', 'loss')})
    d.to_csv(T / 'replacement/displaced_cases.csv', index=False)
    print('percent of the cases reached who lose their place, median and range:', d.percent_displaced.median().round(1), d.percent_displaced.min().round(1), d.percent_displaced.max().round(1))


def main():
    cohort = pd.read_pickle(NACC)
    participants(cohort)
    recorded(cohort)
    with ProcessPoolExecutor(10) as ex:
        c = pd.DataFrame(sum(ex.map(calibration, TASKS), []))
        each = pd.DataFrame(sum(ex.map(seven, [(t, m) for t in TASKS for m in METHODS[2:]]), []))
    c.to_csv(T / 'replacement/calibration.csv', index=False)
    each.to_csv(T / 'recurrence/seven_counts_splits.csv', index=False)
    assert len(each) == 40 * SPLITS
    mean = each[list(each.columns[5:])].mul(1000 / each.places, axis=0).assign(task=each.task, model=each.model).groupby(['task', 'model'], sort=False).mean().reset_index()
    r = pd.read_csv(T / 'recurrence/recurrence.csv')
    r = r[np.isclose(r.alpha, ALPHA) & (r.reference == 'logistic')].set_index(['task', 'model']).loc[list(zip(mean.task, mean.model))]
    np.testing.assert_allclose(mean[['gained twice', 'lost twice']], r[['gain_recurring', 'loss_recurring']].mul(1000 / r.places, axis=0), atol=1e-6)
    mean.to_csv(T / 'recurrence/seven_counts.csv', index=False)
    print(mean.round(1).to_string(index=False))
    displaced()


if __name__ == '__main__':
    main()
