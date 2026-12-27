"""MEPS Panel 24 as an evaluation sample that was not used before. Aggregate output only.

    python -m study.tasks.meps_panel24

Applies the eligibility rules, predictors and outcome definitions of the meps_admit task to the Panel 24
longitudinal file (HC-225, first year 2019, outcome year 2020) and links the 2020 inpatient event file (HC-220D).
The same function is first run on Panel 23 and compared with the rows of the task file, so that the processing
is known to be the one of the analysis. Writes <data>/tasks/meps_p24.pkl and
results/meps/panel24_flow.csv.
"""

import numpy as np
import pandas as pd

from study.tasks import meps as base
from study.tasks import common as util
from study.paths import RESULTS, TASKS

FILES = {'h225': ('h225/h225dta.zip', 'ba631f332f096dc1f36213be15101814a1e035fbdac0ff89086b147187b4bc9f'),      # longitudinal file
         'h220d': ('h220d/h220ddta.zip', '58beb458ac25f6ad0b4cb921da7383d8d646a708cf2f935c804efbcc563056e1')}    # inpatient events
BIRTH = 4


def archive_of(name):
    url, digest = FILES[name]
    folder = util.CACHE / 'meps' / 'panel24'
    return util.DATA / util.fetch(base.SITE + url, folder / url.rsplit('/', 1)[-1], digest)['file']


def panel_frame(name, archive, panel, year):
    """Rows of one panel, built as in study.tasks.meps."""
    data, labels = base.read_panel(name, 'dta', archive)
    assert set(data['PANEL'].unique()) == {float(panel)}
    assert base.year_in(labels['AGEY1X']) == year and base.year_in(labels['AGEY2X']) == year + 1
    assert not data['DUPERSID'].duplicated().any()
    counts = [len(data)]
    data = data[data['YEARIND'] == 1]
    counts.append(len(data))
    data = data[(data['INSCPYR1'] == 1) & (data['INSCPYR2'] == 1)]
    counts.append(len(data))
    data = data[data['AGEY1X'] >= 0]
    counts.append(len(data))
    data = data[data['AGEY1X'] >= 18]
    counts.append(len(data))
    data = data[data['IPDISY2'] >= 0]
    counts.append(len(data))
    part = pd.DataFrame({
        'person': data['DUPERSID'].to_numpy(),
        'discharges': data['IPDISY2'].to_numpy(),
        'y': (data['IPDISY2'] > 0).astype(int).to_numpy(),
        'stratum': data['VARSTR'].to_numpy(), 'unit': data['VARPSU'].to_numpy(),
        'x_age': data['AGEY1X'].to_numpy(),
        'x_female': data['SEX'].map({1.0: 0.0, 2.0: 1.0}).to_numpy(),
        'x_health_r1': data['RTHLTH1'].where(data['RTHLTH1'].between(1, 5), np.nan).to_numpy(),
        'x_mental_health_r1': data['MNHLTH1'].where(data['MNHLTH1'].between(1, 5), np.nan).to_numpy(),
    })
    for column, variable in base.DIAGNOSES.items():
        if not column.startswith('x_dx_'):
            part[column] = base.yes_no(data[variable]).to_numpy()
    part['x_insurance'] = data['INSCOVY1'].map({1.0: 0.0, 2.0: 1.0, 3.0: 2.0}).to_numpy()
    part['x_poverty_category'] = data['POVCATY1'].where(data['POVCATY1'].between(1, 5), np.nan).to_numpy()
    part['x_region'] = data['REGIONY1'].map({1.0: 0.0, 2.0: 1.0, 3.0: 2.0, 4.0: 3.0}).to_numpy()
    for column, variable in base.UTILIZATION.items():
        part[column] = base.positive(data[variable]).to_numpy()
    part['x_log1p_total_expenditure'] = np.log1p(base.positive(data['TOTEXPY1'])).to_numpy()
    return part.sort_values('person', kind='stable').reset_index(drop=True), counts


def main():
    import json
    task = pd.read_pickle(TASKS / 'meps_admit.pkl')
    cols = json.loads((TASKS / 'meps_admit.json').read_text())['feature_sets']['full']
    # the same function reproduces the Panel 23 rows of the task file
    check, _ = panel_frame('h217', util.CACHE / 'meps' / 'h217dta.zip', 23, 2018)
    old = task.tail(len(check)).reset_index(drop=True)
    assert np.array_equal(check.y.to_numpy(), old.y.to_numpy())
    for c in cols:
        assert np.allclose(check[c].to_numpy(float), old[c].to_numpy(float), equal_nan=True), c
    print('Panel 23 rebuilt with this function equals the task file in', len(cols), 'predictors and the outcome')

    new, counts = panel_frame('h225', archive_of('h225'), 24, 2019)
    ev = pd.read_stata(util.unzip(archive_of('h220d'), util.CACHE / 'meps' / 'extracted'), convert_categoricals=False)
    ev.columns = [c.upper() for c in ev.columns]
    ev = ev[(ev.PANEL == 24) & ev.DUPERSID.astype(str).str.strip().isin(set(new.person))]
    assert (ev.IPENDYR == 2020).all()
    person = ev.DUPERSID.astype(str).str.strip()
    count = lambda mask: person[mask].groupby(person[mask]).size().reindex(new.person, fill_value=0).to_numpy()
    stays, birth = count(ev.RSNINHOS.notna()), count(ev.RSNINHOS == BIRTH)
    same = int((stays == new.discharges.to_numpy()).sum())
    unit = new.stratum.astype(int).astype(str) + '-' + new.unit.astype(int).astype(str)
    out = new[cols].copy()
    out.insert(0, 'y', new.y.to_numpy())
    out.insert(1, 'y_other', (new.discharges.to_numpy() > birth).astype(int))
    out.insert(2, 'birth_only', ((new.discharges.to_numpy() > 0) & (new.discharges.to_numpy() <= birth)).astype(int))
    out.insert(3, 'cluster', pd.factorize(unit)[0])
    out.insert(4, 'group', 0)
    out.to_pickle(TASKS / 'meps_p24.pkl')
    steps = ['records in file', 'in both years (YEARIND = 1)', 'in scope in both years', 'age at end of year 1 recorded',
             'aged 18 or more at end of year 1', 'year-2 discharges recorded']
    flow = pd.DataFrame({'step': steps + ['people whose event records equal their discharges', 'cases, any stay',
                                          'cases with only stays to give birth', 'cases, another stay', 'sampling units'],
                         'n': counts + [same, int(out.y.sum()), int(out.birth_only.sum()), int(out.y_other.sum()),
                                        int(out.cluster.nunique())]})
    flow.to_csv(RESULTS / 'meps/panel24_flow.csv', index=False)
    print(flow.to_string(index=False))


if __name__ == '__main__':
    main()
