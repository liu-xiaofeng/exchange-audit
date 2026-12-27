"""MEPS: reasons for the admissions behind the outcome. Aggregate outputs only.

    python -m study.tasks.meps_reasons

Links the household-reported reason for each inpatient stay of the outcome year (RSNINHOS in the AHRQ
inpatient event files) to the people of the meps_admit task. Code 4 is a stay "to give birth to a baby".
Writes
  <data>/aux/meps_reason.pkl   per row of the task file: stays, stays reported as childbirth
  <data>/tasks/meps_other.pkl/.json   the same task with the outcome "at least 1 stay that was
                                                   not reported as a stay to give birth" (the target outcome)
  results/meps/stays_by_reason.csv        counts by panel
Nobody is removed from the task. Person identifiers stay in memory.
"""
import json
import zipfile

import numpy as np
import pandas as pd

from study.tasks import meps as base
from study.tasks import common as util
from study.paths import DATA, RESULTS, TASKS

# inpatient event file of each outcome year
EVENTS = {2009: 'h126d', 2010: 'h135d', 2011: 'h144d', 2012: 'h152d', 2013: 'h160d', 2014: 'h168d', 2015: 'h178d',
          2016: 'h188d', 2017: 'h197d', 2018: 'h206d', 2019: 'h213d'}
BIRTH = 4          # RSNINHOS: entered the hospital to give birth to a baby
AUX = DATA / 'aux'


def read_events(year):
    name = EVENTS[year]
    folder = util.CACHE / 'meps' / 'events'
    source = None
    for kind, url in (('dta', f'{base.SITE}{name}/{name}dta.zip'), ('ssp', f'{base.SITE}{name}ssp.zip')):
        dest = folder / f'{name}{kind}.zip'
        try:
            source = util.fetch(url, dest)
            with zipfile.ZipFile(dest) as bundle:
                (member,) = bundle.namelist()
                target = folder / 'extracted' / member
                if not target.exists():
                    bundle.extract(member, folder / 'extracted')
            break
        except Exception:                                       # not offered in this format
            for f in (dest, dest.with_name(dest.name + '.part')):
                if f.exists():
                    f.unlink()
            source = None
    if source is None:
        raise FileNotFoundError(f'no inpatient event file for {year}')
    if kind == 'dta':
        d = pd.read_stata(target, convert_categoricals=False)
    else:
        d = pd.read_sas(target, format='xport')
    d.columns = [c.upper() for c in d.columns]
    person = d['DUPERSID'].map(lambda v: v.decode() if isinstance(v, bytes) else str(v)).str.strip()
    reason = pd.to_numeric(d['RSNINHOS'], errors='coerce')
    reason = reason.where(reason.abs() > 1e-50, 0.0)
    years = set(pd.to_numeric(d['IPENDYR'], errors='coerce').dropna().astype(int)) if 'IPENDYR' in d else set()
    out = pd.DataFrame({'person': person, 'reason': reason, 'panel': pd.to_numeric(d['PANEL'], errors='coerce')})
    source.update(year=year, records=int(len(out)), end_years=sorted(y for y in years if y > 0))
    return out, source


def main():
    frame = pd.read_pickle(TASKS / 'meps_admit.pkl')
    meta = json.loads((TASKS / 'meps_admit.json').read_text())
    parts, sources, rows = [], [], []
    for name, panel, year, kind, digest in base.PANELS:
        data, _ = base.read_panel(name, kind, util.CACHE / 'meps' / f'{name}{kind}.zip')
        data = data[(data['YEARIND'] == 1) & (data['INSCPYR1'] == 1) & (data['INSCPYR2'] == 1) & (data['AGEY1X'] >= 18)
                    & (data['IPDISY2'] >= 0)]
        ev, source = read_events(year + 1)
        sources.append(source)
        ev = ev[(ev.panel == panel) & ev.person.isin(set(data['DUPERSID']))]
        count = lambda mask: ev[mask].groupby('person').size().reindex(data['DUPERSID'], fill_value=0).to_numpy()
        stays, birth = count(ev.reason.notna()), count(ev.reason == BIRTH)
        part = pd.DataFrame({'panel': panel, 'person': data['DUPERSID'].to_numpy(), 'discharges': data['IPDISY2'].to_numpy(),
                             'stays': stays, 'birth': birth, 'age': data['AGEY1X'].to_numpy(),
                             'female': (data['SEX'] == 2).to_numpy()})
        parts.append(part)
        y = part.discharges > 0
        rows.append(dict(panel=panel, outcome_year=year + 1, people=len(part), cases=int(y.sum()),
                         event_records=int(len(ev)), people_whose_stays_equal_discharges=int((part.stays == part.discharges).sum()),
                         stays_reported_as_childbirth=int(part.birth.sum()),
                         cases_with_a_childbirth_stay=int((part.birth > 0).sum()),
                         cases_with_only_childbirth_stays=int((y & (part.discharges <= part.birth)).sum()),
                         cases_with_another_stay=int((part.discharges > part.birth).sum()),
                         childbirth_only_women_18_to_44=int((y & (part.discharges <= part.birth) & part.female
                                                             & part.age.between(18, 44)).sum())))
        print(rows[-1], flush=True)
    link = pd.concat(parts, ignore_index=True).sort_values(['panel', 'person'], kind='stable').reset_index(drop=True)
    # the task file is ordered by panel and person; check that the rows are the same people
    assert len(link) == len(frame)
    assert np.array_equal((link.discharges > 0).to_numpy().astype(int), frame.y.to_numpy())
    assert np.array_equal(link.age.to_numpy(), frame.x_age.to_numpy()) and np.array_equal(link.female.to_numpy(), frame.x_female.to_numpy() == 1)
    other = (link.discharges > link.birth).to_numpy()
    AUX.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'stays': link.stays.to_numpy(), 'birth': link.birth.to_numpy(), 'y_other': other.astype(int),
                  'birth_only': ((link.discharges > 0) & ~other).to_numpy().astype(int)}).to_pickle(AUX / 'meps_reason.pkl')
    out = frame.copy()
    out['y'] = other.astype('int8')
    out.to_pickle(TASKS / 'meps_other.pkl')
    meta = dict(meta)
    meta['task'] = 'meps_other'
    meta['outcome'] = ('y = 1 if the person had at least 1 inpatient discharge in the second panel year that was not '
                       'reported as a stay to give birth (IPDISY2 greater than the number of event records with '
                       'RSNINHOS = 4), else 0. Predictors, split and people as meps_admit.')
    meta['counts'] = {s: dict(n=int((out.split == s).sum()), cases=int(out.y[out.split == s].sum())) for s in ('dev', 'test')}
    meta['event_sources'] = sources
    (TASKS / 'meps_other.json').write_text(json.dumps(meta, indent=1) + '\n')
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / 'meps/stays_by_reason.csv', index=False)
    print(table.to_string(index=False))
    print('meps_other', meta['counts'])


if __name__ == '__main__':
    main()
