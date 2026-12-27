"""Task ideas_amyloid: positive amyloid PET in clinical practice (IDEAS) from pre-scan information.

Run from the repository root:  python -m study.tasks.ideas
Reads IDEAS_ORIGINAL_DATA from <data>/controlled/ideas (docs/data.md).

One row per participant with an interpretable scan. Predictors are the registration and pre-PET
case report form items; everything recorded at or after the scan is left out. Only aggregate
counts are printed.
"""
import numpy as np
import pandas as pd

from study.tasks import common as util

TASK = 'ideas_amyloid'
FOLDER = util.DATA / 'controlled' / 'ideas'

BINARY = {  # predictor name -> source column, both 0/1 in the source
    # living situation
    'lives_spouse': 'LIVES_SPOUSE_DP', 'lives_child': 'LIVES_CHILD', 'lives_relative': 'LIVES_RELATIVE',
    'lives_caregiver': 'LIVES_CAREGIVER', 'lives_other': 'LIVES_OTHER', 'fluent_english': 'FLUENT_ENGLISH',
    # work-up before the scan
    'prior_neuropsych': 'PRIOR_NEUROPSYCH', 'prior_serum_labs': 'PRIOR_SERUM_LABS',
    'prior_apoe_test': 'PRIOR_AE_GENE_TEST', 'prior_ad_gene_test': 'PRIOR_AD_GENE_TEST',
    'prior_other_gene_test': 'PRIOR_OTH_GENE_TEST', 'prior_lumbar_puncture': 'PRIOR_LUMBAR_PUNC',
    'prior_fdg_pet': 'PRIOR_FDG_PET', 'prior_datscan': 'PRIOR_DATSCAN', 'prior_perfusion_spect': 'PRIOR_SPECT_CERE_PROF',
    'prior_polysomnogram': 'PRIOR_POLYSOMNOGRAM', 'prior_other_imaging': 'PRIOR_OTHER_BRAIN_IMG',
    'prior_other_test': 'PRIOR_OTHER_TEST',
    # medications at the pre-PET visit
    'on_cholinesterase_inhibitor': 'PRIOR_CHOLINESTERASE', 'on_memantine': 'PRIOR_MEMANTINE',
    # comorbidities
    'hx_any_relevant': 'RELEVANT_MED_HX', 'hx_heart_failure': 'HX_CHF', 'hx_atrial_fibrillation': 'HX_A_FIB',
    'hx_myocardial_infarction': 'HX_ACUTE_MI', 'hx_ischemic_heart': 'HX_ISCHEMIA', 'hx_hypertension': 'HX_HYPERTENSIONB',
    'hx_dyslipidemia': 'HX_DISLIPIDEMIA', 'hx_kidney': 'HX_KIDNEY_DX', 'hx_copd': 'HX_COPD', 'hx_diabetes': 'HX_DIABETES',
    'hx_depression': 'HX_DEPRESSION', 'hx_bipolar': 'HX_BIPOLAR', 'hx_schizophrenia': 'HX_SCHIZOPHRENIA',
    'hx_cerebrovascular': 'HX_CERE_VASCULAR', 'hx_delirium': 'HX_DELIRIUM', 'hx_seizure': 'HX_SEIZURE',
    'hx_parkinson': 'HX_PARKINSONS', 'hx_multiple_sclerosis': 'HX_MS',
    # family history
    'famhx_dementia': 'FAMHX_DEMENTIA', 'famhx_alzheimer': 'FAMHX_ALZ', 'famhx_other_dementia': 'FAMHX_OTHER_COG',
    # management the specialist would recommend if the scan could not be done (pre-PET form)
    'plan_intervention': 'PRE_MGMT_ACTIONS', 'plan_safety_counseling': 'PRE_SAFETY_EDUC',
    'plan_financial_counseling': 'PRE_FINANCE_EDUC', 'plan_support_referral': 'PRE_SUPPORT_REFER',
    'plan_other_counseling': 'PRE_OTHER_COUNSEL', 'plan_neuropsych': 'PRE_NEUROPSYCH_TESTS', 'plan_ct': 'PRE_CT_SCAN',
    'plan_mri': 'PRE_MRI_SCAN', 'plan_fdg_pet': 'PRE_FDG_PET_SCAN', 'plan_datscan': 'PRE_DATSCAN_SCAN',
    'plan_spect': 'PRE_SPECT_SCAN', 'plan_other_imaging': 'PRE_IMAGE_OTHER', 'plan_apoe_test': 'PRE_APOE_GENE',
    'plan_ad_mutation_test': 'PRE_AD_MUTATIONS', 'plan_other_mutation_test': 'PRE_OTHER_MUTATIONS',
    'plan_ad_csf': 'PRE_AD_CSF', 'plan_other_csf': 'PRE_OTHER_CSF', 'plan_serology': 'PRE_SEROLOGY', 'plan_eeg': 'PRE_EEG',
    'plan_polysomnogram': 'PRE_POLYSOMNOGRAM', 'plan_other_test': 'PRE_OTHER_TEST', 'plan_psychiatrist': 'PRE_PSYCHIATRIST',
    'plan_surgery': 'PRE_SURGEON', 'plan_substance_program': 'PRE_DRUG_TX', 'plan_rehabilitation': 'PRE_REHABILITATION',
    'plan_cognitive_rehabilitation': 'PRE_COG_REHAB', 'plan_ad_trial': 'PRE_CLIN_TRIAL_AD',
    'plan_other_trial': 'PRE_CLIN_TRIAL_OTHER', 'plan_drug_therapy': 'PRE_DRUG_RX'}
TIMED = {'hx_stroke_tia': ('HX_STROKE_TIA', 'HX_STROKE_24MN'), 'hx_tbi': ('HX_TBI', 'HX_TBI_24MN'),
         'hx_tobacco': ('HX_TOBACCO', 'HX_TOBACCO_TIME')}   # 0 no, 1 and 2 as the timing item
DRUGS = ['CHOLINESTERASE', 'MEMANTINE', 'MOOD', 'ANTI_PSYCHOTIC', 'SEDATIVE', 'OPIATES_RELAX', 'NON_NEURO', 'PARKINSONS',
         'EPILEPSY', 'IMMUNOSUPPRESS', 'VITAMINS', 'ANTIMICROBIALS']


def main():
    d = pd.read_csv(util.only(FOLDER, 'IDEAS_ORIGINAL_DATA_*.csv'), low_memory=False)
    flow = {'participants in the release (all scanned)': int(len(d))}
    if d.CASEID.duplicated().any():
        raise ValueError('more than 1 row per participant')
    d = d[d.AF_AMYLOID_RESULT.notna()]
    flow['with a scan report'] = int(len(d))
    d = d[d.AF_AMYLOID_RESULT.isin([1, 2])].sort_values('CASEID').reset_index(drop=True)
    flow['with an interpretable read (positive or negative)'] = int(len(d))

    f = {}                                              # columns, assembled into a frame below
    f['y'] = d.AF_AMYLOID_RESULT.eq(1).astype(int)
    f['x_age'] = d.AGE.astype(float)
    f['x_female'] = d.E_GENDER.map({1: 0.0, 2: 1.0})       # 'other' is missing
    f['x_education'] = d.EDUCATION.astype(float)
    f['x_mmse'] = d.MMSE.where(d.MMSE.between(0, 30))
    f['x_moca'] = d.MOCA.where(d.MOCA.between(0, 30))
    f['x_dementia'] = d.IMPAIRMENT_LEVEL.map({1: 0.0, 2: 1.0})
    base = list(f)[1:]

    f['x_mci_type'] = d.MCI_TYPE.where(d.IMPAIRMENT_LEVEL.eq(1), 0.0)
    f['x_onset_year'] = d.ONSET_YEAR.astype(float)
    f['x_marital_status'] = d.MARITAL_STATUS.astype(float)
    f['x_lives_alone'] = d.LIVING_ARRANGE.map({1: 1.0, 2: 0.0})
    f['x_primary_language'] = d.PRIMARY_LANG.map({1: 0.0, 2: 1.0, 9: 2.0})
    f['x_consent_by_proxy'] = d.E_CONSENT_BY.map({1: 0.0, 2: 1.0})
    for name, col in BINARY.items():
        f['x_' + name] = d[col].where(d[col].isin([0, 1])).astype(float)
    for name, (flag, when) in TIMED.items():
        f['x_' + name] = d[when].where(d[flag].eq(1), 0.0).where(d[flag].isin([0, 1])).astype(float)
    for k in (1, 2, 3, 4):
        f[f'x_pre_dx{k}'] = d[f'PRE_DIFF_DX{k}'].astype(float)
    f['x_pre_dx3'] = f['x_pre_dx3'].fillna(0.0)       # no third or fourth differential entered
    f['x_pre_dx4'] = f['x_pre_dx4'].fillna(0.0)
    f['x_pre_dx1_confidence'] = d.PRE_DIFF_DX1_CONFIDENCE.astype(float)
    f['x_pre_ad_likelihood'] = d.PRE_AD_PATH_PRESENT.astype(float)
    for drug in DRUGS:
        plan, manage = d[f'PRE_PLAN_{drug}'], d[f'PRE_{drug}_MGMT']
        code = pd.Series(0.0, index=d.index)            # 0 not taking and not recommended
        code[plan.eq(1)] = manage[plan.eq(1)].fillna(1.0)  # 1 continue, 2 adjust, 3 stop a current drug
        code[plan.eq(2)] = 4.0                          # 4 recommend starting
        f['x_drug_' + drug.lower()] = code
    full = list(f)[1:]
    categorical = ['x_mci_type', 'x_marital_status', 'x_primary_language', 'x_hx_stroke_tia', 'x_hx_tbi',
                   'x_hx_tobacco', 'x_pre_dx1', 'x_pre_dx2', 'x_pre_dx3', 'x_pre_dx4'] + ['x_drug_' + k.lower() for k in DRUGS]

    f = pd.DataFrame(f)
    f['attr_age'] = f.x_age
    f['attr_sex'] = f.x_female.map({0.0: 'male', 1.0: 'female'})
    flags = d[['E_RACE_AI', 'E_RACE_AN', 'E_RACE_ASIAN', 'E_RACE_BLK', 'E_RACE_HPI', 'E_RACE_WHITE']]
    race = pd.Series(np.nan, index=d.index, dtype=object)
    one = flags.sum(axis=1).eq(1)
    race[one & d.E_RACE_WHITE.eq(1)] = 'White'
    race[one & d.E_RACE_BLK.eq(1)] = 'Black'
    race[one & d.E_RACE_ASIAN.eq(1)] = 'Asian'
    race[(one & (d.E_RACE_AI.eq(1) | d.E_RACE_AN.eq(1) | d.E_RACE_HPI.eq(1))) | flags.sum(axis=1).gt(1)] = 'Other'
    race[d.E_ETHNICITY.eq(2)] = 'Hispanic'
    f['attr_race'] = race

    f['split'], chosen = util.ordered_region_split(d.PRACTICE_ID)
    f['group'] = f.x_dementia.astype(int)
    f['cluster'] = d.PRACTICE_ID.astype(int)

    # The codes as they stand in the source. Labels are in the data dictionary of the release.
    categories = {c: [f'code {k}' for k in range(int(f[c].max()) + 1)] for c in categorical}
    util.write_task(
        TASK, f[[*util.FIXED, *full]], {'base': base, 'full': full}, categorical, categories, util.steps(flow), ['IDEAS_ORIGINAL_DATA'],
        "y = 1 when AF_AMYLOID_RESULT is 1 (positive) and 0 when it is 2 (negative): the local imaging specialist's clinical read of the "
        'amyloid PET; uninterpretable scans and missing reports are excluded',
        'whole practices (PRACTICE_ID) to evaluation in ascending code order until the evaluation share first reaches 40%; outcomes not read',
        dict(evaluation_practices=len(chosen), group='0 mild cognitive impairment, 1 dementia (IMPAIRMENT_LEVEL)', cluster='PRACTICE_ID',
             coding=dict(
                x_female='0 male, 1 female; other is missing', x_education='ordinal 1 (no formal education) to 8 (doctorate)',
                x_mci_type='0 not MCI, 1 amnestic, 2 non-amnestic',
                x_marital_status='1 married or partnership, 2 widowed, 3 divorced or separated, 4 never married',
                x_primary_language='0 English, 1 Spanish, 2 other',
                timed_history='0 no, 1 and 2 as in the source timing item (stroke and TBI: 1 within 24 months, 2 earlier; tobacco: 1 past, 2 current)',
                x_pre_dx='source diagnosis codes of the pre-PET differential; 0 for no third or fourth entry',
                x_pre_ad_likelihood="specialist's pre-PET rating that AD pathology is present, 1 to 10",
                x_drug='0 not taking and not recommended, 1 taking and continue, 2 taking and adjust, 3 taking and stop, 4 recommend starting'),
             timing='registration and pre-PET case report form items only',
             excluded=['all PST_ and POSTPET_ items (post-PET visit)', 'AF_ items (scan report), CM_ items (scan acquisition), dates relative to the scan',
                       'provider and facility identifiers other than PRACTICE_ID', 'geography and insurance',
                       'race and ethnicity as predictors (kept as attr_race only)', 'items with the same value for everyone']))


if __name__ == '__main__':
    main()
