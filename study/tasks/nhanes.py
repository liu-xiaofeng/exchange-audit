"""Task file for death within 5 years in NHANES.

Development 1999-2004, evaluation 2005-2014. Downloads the public files from NCHS. Prints counts only.
"""
import json

import numpy as np
import pandas as pd

from study.tasks import nhanes_cohort as nhanes, nhanes_sources as sources
from study.tasks.nhanes_extra import EXTRA, fetch_extra
from study.paths import DATA

OUT = DATA / 'tasks'
HISTORY = ['health', 'diabetes', 'smoke_current', 'smoke_former', 'hypertension', 'heart_failure', 'coronary',
           'angina', 'infarction', 'stroke', 'cancer']
EXAM = ['bmi', 'bmi_sq', 'waist', 'sbp', 'sbp_sq', 'dbp', 'dbp_sq', 'pulse', 'hba1c', 'albumin', 'log_bun',
        'log_ggt', 'log_wbc', 'hemoglobin', 'hemoglobin_sq', 'log_platelets', 'rdw']
DEMO = ['age', 'age_s40', 'age_s50', 'age_s60', 'female']
RACE = {1: 'Mexican American', 2: 'Other Hispanic', 3: 'Non-Hispanic White', 4: 'Non-Hispanic Black', 5: 'Other'}


def main():
    cache = DATA / 'cache' / 'nhanes'
    paths = {**sources.fetch(cache), **fetch_extra(cache)}
    years = (*nhanes.DEVELOPMENT, *EXTRA, *nhanes.TEST)
    parts, flow = [], {}
    for year in years:
        visit = nhanes.baseline(paths, year)
        linked = nhanes.link(visit, paths[year, 'LMF'])
        race = pd.read_sas(paths[year, 'DEMO'], format='xport')[['SEQN', 'RIDRETH1']]
        race['SEQN'] = race.SEQN.astype(int)
        linked = linked.merge(race, on='SEQN', how='left', validate='1:1')
        flow[f'{year}: examined adults aged 40 or more'] = int(len(linked))
        flow[f'{year}: 5-year status evaluable'] = int(linked.y.notna().sum())
        parts.append(linked)
    d = pd.concat(parts, ignore_index=True).dropna(subset=['y']).reset_index(drop=True)
    group, design = nhanes.design(d)
    full = design['logistic']
    names = DEMO + HISTORY + EXAM
    assert full.shape[1] == len(names) == 33
    assert np.allclose(np.nan_to_num(design['second']), np.nan_to_num(full[:, :16]))
    t = pd.DataFrame({'y': d.y.astype(int), 'split': np.where(d.year.isin(nhanes.DEVELOPMENT), 'dev', 'test'),
                      'group': pd.factorize(pd.MultiIndex.from_arrays(group.T))[0],
                      'cluster': pd.factorize(pd.MultiIndex.from_arrays([d.year, d.SDMVSTRA, d.SDMVPSU]))[0],
                      'stratum': pd.factorize(pd.MultiIndex.from_arrays([d.year, d.SDMVSTRA]))[0],
                      'period': d.year, 'attr_age': d.RIDAGEYR.astype(float),
                      'attr_sex': np.where(d.RIAGENDR == 2, 'female', 'male'), 'attr_race': d.RIDRETH1.map(RACE)})
    for j, k in enumerate(names):
        t['x_' + k] = full[:, j]
    dev, test = t[t.split == 'dev'], t[t.split == 'test']
    assert (len(dev), int(dev.y.sum())) == (9132, 1056), (len(dev), dev.y.sum())
    assert (len(test), int(test.y.sum())) == (17921, 1691), (len(test), test.y.sum())
    base = ['x_' + k for k in DEMO + HISTORY]
    meta = {'task': 'nhanes_mort', 'feature_sets': {'base': base, 'full': ['x_' + k for k in names]},
            'categorical': [], 'flow': flow,
            'sources': ['96 public NHANES files listed in study/tasks/nhanes_sources.sha256 and '
                        'study/tasks/nhanes_extra.csv; 2019 public-use linked mortality files'],
            'outcome': 'death within 60 months of the examination, public-use linked mortality file',
            'split': 'development cycles 1999-2004, evaluation cycles 2005-2014; resampling of primary sampling '
                     'units within survey strata',
            'strata': '5-year age band (80 or more pooled), sex, self-reported diabetes (yes, no or borderline, unknown)'}
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_pickle(OUT / 'nhanes_mort.pkl')
    (OUT / 'nhanes_mort.json').write_text(json.dumps(meta, indent=1))
    print('nhanes_mort dev n/cases', len(dev), int(dev.y.sum()), 'test n/cases', len(test), int(test.y.sum()),
          'strata', t.group.nunique(), 'test units', test.cluster.nunique())


if __name__ == '__main__':
    main()
