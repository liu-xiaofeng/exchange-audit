"""Readmission task: predictor selection in the development participants alone. No model is fitted.

    python -m study.tasks.diabetes_selection

The task file was built with 3 rules that use frequencies and not the outcome: a drug is kept if at least 1% of the cohort
received it, the 10 most frequent specialties keep their own level, and levels of the admission and discharge codes held by fewer
than 100 people are pooled. The rules were applied to the whole cohort. Here they are applied to the development participants.
Writes results/diabetes_selection.csv: for each rule the levels kept both ways and the participants whose value would change. Aggregate outputs only.
"""
import io
import zipfile

import numpy as np
import pandas as pd

from study.paths import RESULTS, TASKS
from study.tasks import common as util
from study.tasks import diabetes as task


def main():
    with zipfile.ZipFile(util.CACHE / 'uci296' / 'diabetes130.zip') as z:
        names = {n.lower(): n for n in z.namelist()}
        raw = pd.read_csv(io.BytesIO(z.read(names['diabetic_data.csv'])), dtype=str, keep_default_na=False)
        mapping = task.read_mapping(z.read(names['ids_mapping.csv']).decode())
    raw = raw.assign(e=raw.encounter_id.astype('int64'), p=raw.patient_nbr.astype('int64')).sort_values(['p', 'e']).drop_duplicates('p')
    raw = raw[~raw.discharge_disposition_id.isin(task.DEATH_OR_HOSPICE)].reset_index(drop=True)
    stored = pd.read_pickle(TASKS / 'diab_readmit.pkl')
    assert len(raw) == len(stored) and np.array_equal(raw.readmitted.eq('<30'), stored.y == 1)
    dev, rows = (stored.split == 'dev').to_numpy(), []

    def add(rule, both, changed, levels=()):
        rows.append(dict(rule=rule, participants=len(raw), development=int(dev.sum()), kept=len(both[0]), kept_development=len(both[1]),
                         same=set(both[0]) == set(both[1]), changed=int(changed.sum()), changed_development=int((changed & dev).sum()),
                         levels='; '.join(sorted(levels))))

    columns = list(raw.columns)
    drugs = columns[columns.index('metformin'):columns.index('metformin-pioglitazone') + 1]
    both = [[d for d in drugs if raw.loc[m, d].ne('No').mean() >= task.DRUG_SHARE] for m in (np.ones(len(raw), bool), dev)]
    assert sorted('x_drug_' + d.replace('-', '_') for d in both[0]) == sorted(c for c in stored if c.startswith('x_drug_'))
    differ = set(both[0]) ^ set(both[1])
    add('drug kept if used in at least 1%', both, raw[list(differ)].ne('No').any(axis=1).to_numpy() if differ else np.zeros(len(raw), bool), differ)
    s = raw.medical_specialty.where(raw.medical_specialty.ne('?'))
    both = [set(s[m].value_counts().sort_index().sort_values(ascending=False, kind='stable').index[:task.SPECIALTIES]) for m in (np.ones(len(raw), bool), dev)]
    add('10 most frequent specialties', both, s.isin(both[0] ^ both[1]).to_numpy(), both[0] ^ both[1])
    for column in ('admission_type_id', 'admission_source_id', 'discharge_disposition_id'):
        lab = raw[column].map(lambda k: np.nan if mapping[column][k].lower() in task.UNKNOWN else mapping[column][k])
        both = [{k for k, n in lab[m].value_counts().items() if n >= task.RARE} for m in (np.ones(len(raw), bool), dev)]
        add(f'{column}: levels of at least 100 people', both, lab.isin(both[0] ^ both[1]).to_numpy(), both[0] ^ both[1])
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / 'diabetes_selection.csv', index=False)
    print(d.to_string(index=False))


if __name__ == '__main__':
    main()
