"""Task a4_amyloid: elevated amyloid at A4/LEARN screening from pre-scan information.

Run from the repository root:  python -m study.tasks.a4
Reads the tables of the A4 and LEARN pre-randomization release from <data>/controlled/a4 (docs/data.md).

One row per screened person with a florbetapir eligibility result (the first scan when a
re-screened person was scanned twice). All predictors come from screening visit 1, which
precedes the PET visit (visit 2). Only aggregate counts are printed.
"""
import numpy as np
import pandas as pd

from study.tasks import common as util

TASK = 'a4_amyloid'
FOLDER = util.DATA / 'controlled' / 'a4'
TABLES = ['SUBJINFO', 'REGISTRY', 'PTDEMOG', 'PETVADATA', 'MMSE', 'COGLOGIC', 'COGDIGIT', 'COGFCSR16',
          'SPPACC', 'CFI', 'CFISP', 'FAMHXPAR', 'FAMHXSIB']
CFI_ITEMS = ['MEMORY', 'REPEAT', 'MISPLA', 'WRITTN', 'HELP', 'RECALL', 'DRIVE', 'MONEY', 'SOCIAL', 'WORK', 'FOLLOW',
             'ACTIV', 'LOST', 'APPLIA']


def load(table):
    return pd.read_csv(util.only(FOLDER, f'A4_{table}_PRV2_*.csv'), low_memory=False)


def cfi_total(table, items, concern):
    """FAQ scoring: No 0, Maybe 0.5, Yes 1, 'does not apply' missing; prorated when at most 30% is missing."""
    score = table[items].replace({2: 0.5, -2: np.nan}).where(lambda v: v.isin([0, 0.5, 1]))
    score[concern] = table[concern].where(table[concern].isin([0, 1]))
    answered = score.notna().sum(axis=1)
    total = score.mean(axis=1) * score.shape[1]
    return total.where(answered >= np.ceil(0.7 * score.shape[1]))


def main():
    t = {k: load(k) for k in TABLES}
    flow = {}
    subj = t['SUBJINFO'].set_index('BID')
    flow['screening records (BID) in SUBJINFO'] = int(len(subj))

    # Re-screened people hold 2 BIDs. REGISTRY.PREBID maps the second to the first.
    re = t['REGISTRY'].dropna(subset=['PREBID']).drop_duplicates('BID')
    first_of = dict(zip(re.BID, re.PREBID))
    person = pd.Series(subj.index.map(lambda b: first_of.get(b, b)), index=subj.index)
    flow['persons after linking re-screens'] = int(person.nunique())

    pet = t['PETVADATA']
    pet = pet[pet.SCORE.isin(['positive', 'negative']) & pet.LIGAND.eq('Florbetapir')].drop_duplicates('BID')
    pet = pet.assign(person=pet.BID.map(person), second=pet.BID.isin(first_of).astype(int))
    flow['screening records with a florbetapir eligibility result'] = int(len(pet))
    pet = pet.sort_values(['person', 'second']).drop_duplicates('person')   # first scan of the person
    flow['persons with a florbetapir eligibility result (first scan)'] = int(len(pet))

    # Screening cognition must be dated before the PET visit (registry visit 2).
    cog_day = t['SPPACC'].groupby('BID').PACCASMDY.max()
    reg = t['REGISTRY']
    pet_day = reg[reg.VISCODE.eq(2)].drop_duplicates('BID').set_index('BID').EXAMDAY
    late = (pet.BID.map(cog_day) >= pet.BID.map(pet_day)).to_numpy()
    pet = pet[~late]
    flow['after excluding screening cognition dated on or after the PET visit'] = int(len(pet))

    f = pd.DataFrame({'BID': pet.BID.to_numpy(), 'person': pet.person.to_numpy()})
    f['y'] = pet.SCORE.eq('positive').astype(int).to_numpy()

    demog = t['PTDEMOG'].drop_duplicates('BID').set_index('BID')
    f['x_age'] = f.BID.map(demog.PTAGE)
    f['x_female'] = f.BID.map(demog.PTGENDER).map({1: 0.0, 2: 1.0})
    f['x_education'] = f.BID.map(demog.PTEDUCAT)
    mmse = t['MMSE'].drop_duplicates('BID').set_index('BID').MMSCORE
    f['x_mmse'] = f.BID.map(mmse.where(mmse.between(0, 30)))

    # APOE genotype is fixed for a person: taken from either screening record.
    e4 = subj.APOEGN.dropna().str.count('E4').astype(float)
    e4_person = e4.groupby(person.reindex(e4.index)).first()
    f['x_apoe4_count'] = f.BID.map(e4).fillna(f.person.map(e4_person))

    # Family history: any parent or sibling with dementia or significant memory impairment (study FAQ).
    par = t['FAMHXPAR'].drop_duplicates('BID').set_index('BID')
    sib = t['FAMHXSIB'].groupby('BID').SIBDEMENT.max()
    rel = pd.concat([par.MOTHER, par.FATHER, sib], axis=1)
    any_yes, asked = rel.eq(1).any(axis=1), rel.isin([0, 1]).any(axis=1)
    fam = any_yes.astype(float).where(asked)
    f['x_famhx_dementia'] = f.BID.map(fam)

    # Components of the screening cognitive composite other than the MMSE, as raw scores.
    lm = t['COGLOGIC'].drop_duplicates('BID').set_index('BID')
    f['x_lm_delayed'] = f.BID.map(lm.LDELTOTAL)
    f['x_dsst'] = f.BID.map(t['COGDIGIT'].drop_duplicates('BID').set_index('BID').DIGITTOTAL)
    fc = t['COGFCSR16'].drop_duplicates('BID').set_index('BID')
    free = fc[['FCFREET1', 'FCFREET2', 'FCFREET3']].sum(axis=1, min_count=3)
    cued = fc[['FCCUEDT1', 'FCCUEDT2', 'FCCUEDT3']].sum(axis=1, min_count=3)
    f['x_fcsrt'] = f.BID.map(2 * free + cued)
    f['x_fcsrt_free'] = f.BID.map(free)

    cfi = t['CFI'].drop_duplicates('BID').set_index('BID')
    f['x_cfi_participant'] = f.BID.map(cfi_total(cfi, CFI_ITEMS, 'PTCONCERN'))
    cfisp = t['CFISP'].drop_duplicates('BID').set_index('BID')
    f['x_cfi_partner'] = f.BID.map(cfi_total(cfisp, ['SP' + c for c in CFI_ITEMS], 'SPCONCERN'))

    f['attr_age'] = f.x_age
    f['attr_sex'] = f.x_female.map({0.0: 'male', 1.0: 'female'})
    code = f.BID.map(demog.PTRACE).astype(str)
    race = code.map({'5': 'White', '4': 'Black', '2': 'Asian'})
    race = race.where(~(code.isin(['1', '3']) | code.str.contains(':')), 'Other')
    f['attr_race'] = race.where(~f.BID.map(demog.PTETHNIC).eq(1), 'Hispanic')

    f = f.sort_values('BID').reset_index(drop=True)
    f['split'] = util.random_split(f.y)
    f['group'] = 0
    f['cluster'] = -1

    base = ['x_age', 'x_female', 'x_education', 'x_mmse']
    full = base + ['x_apoe4_count', 'x_famhx_dementia', 'x_lm_delayed', 'x_dsst', 'x_fcsrt', 'x_fcsrt_free',
                   'x_cfi_participant', 'x_cfi_partner']
    util.write_task(
        TASK, f[[*util.FIXED, *full]], {'base': base, 'full': full}, [], {}, util.steps(flow), [f'A4_{k}_PRV2' for k in TABLES],
        'y = 1 when PETVADATA.SCORE is "positive": the trial eligibility determination of elevated amyloid on the screening florbetapir scan',
        util.RANDOM_RULE,
        dict(coding=dict(x_female='0 male, 1 female', x_apoe4_count='number of e4 alleles from SUBJINFO.APOEGN',
                         x_famhx_dementia='1 any parent or sibling with dementia or significant memory impairment, 0 none reported',
                         x_fcsrt='2 x free recall + cued recall over 3 trials', x_fcsrt_free='free recall over 3 trials',
                         x_cfi_participant='Cognitive Function Index, participant, 15 items, prorated when at most 30% is missing',
                         x_cfi_partner='Cognitive Function Index, study partner, same scoring'),
             timing='every predictor is from screening visit 1 (VISCODE 1); the PET is at screening visit 2',
             excluded=['LEARN enrollment (it follows a not-elevated result)', 'PET values', 'visit 3 and later forms (disclosure onward)',
                       'volumetric MRI and tau PET', 'race and ethnicity as predictors (kept as attr_race only)']))


if __name__ == '__main__':
    main()
