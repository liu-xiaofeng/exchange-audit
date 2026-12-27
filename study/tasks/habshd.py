"""Task habshd_amyloid: amyloid-positive florbetaben PET in HABS-HD from pre-scan information.

Run from the repository root:  python -m study.tasks.habshd
Reads the tables of HABS-HD (clinical tables, plasma release 7, PET release 8) from <data>/controlled/habshd (docs/data.md).

One row per participant: the first florbetaben scan with a quantified result. Clinical predictors
come from the latest clinical visit dated in or before the month of that scan; a plasma value comes
from that visit or, failing that, the most recent earlier one. Only aggregate counts are printed.
"""
import warnings

import numpy as np
import pandas as pd

from study.tasks import common as util

TASK = 'habshd_amyloid'
FOLDER = util.DATA / 'controlled' / 'habshd'
PET_FILE = 'HABS_HD_RP_8_FBB_PET_data_BraskieLab_20260501.xlsx'
PLASMA_FILE, PLASMA_SHEET = 'RP_HD_7_Biomarkers.xlsx', '06052025'
MONTHS = {m: i for i, m in enumerate(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])}
CLINICAL = {  # table -> {predictor: source column}
    'interviewdemographics': {'x_age': 'AGE', 'x_female': 'ID_GENDER', 'x_bmi': 'OM_BMI'},
    'residence': {'x_education': 'ID_EDUCATION'},
    'mmse': {'x_mmse': 'MMSE_TOTAL'},
    'consensuscdr': {'x_cdr_sb': 'CDR_SUM'},
    'dx': {'x_hypertension': 'CDX_HYPERTENSION', 'x_diabetes': 'CDX_DIABETES', 'x_dyslipidemia': 'CDX_DYSLIPIDEMIA'},
    'gds': {'x_gds': 'GDS_TOTAL'},
    'totals': {'x_lm_immediate': 'LM1_AB_TOTAL', 'x_lm_delayed': 'LM2_AB_TOTAL', 'x_sevlt_learning': 'SEVLT_T1235_TOTAL',
               'x_sevlt_delayed': 'SEVLT_DR_TOTAL', 'x_digit_span': 'DS_TOTAL', 'x_fas': 'FAS_TOTAL',
               'x_animals': 'ANIMAL_TOTAL'},
    'trails': {'x_trails_a': 'TRAILS_A_TIME', 'x_trails_b': 'TRAILS_B_TIME'},
    'dsst': {'x_dsst': 'DIGIT_SYMBOL_SUBSTITUTION'}}
PLASMA = {  # predictor -> assay column (natural log), or (Abeta42, Abeta40) for the ratio. One predictor per assay.
    'x_ptau217_plus': 'r7_QTX_Plasma_pTau217_PLUS', 'x_ptau217_v2': 'r7_QTX_Plasma_pTau217_V2',
    'x_ptau181_r3': 'r3_QTX_Plasma_pTau181', 'x_ptau181_r5': 'r5_QTX_Plasma_pTau181',
    'x_ptau181_r7': 'r7_QTX_Plasma_pTau181_V2_1',
    'x_ab42_40_r2': ('r2_QTX_Plasma_Abeta42', 'r2_QTX_Plasma_Abeta40'),
    'x_ab42_40_r3': ('r3_QTX_Plasma_Abeta42', 'r3_QTX_Plasma_Abeta40'),
    'x_ab42_40_r5': ('r5_QTX_Plasma_Abeta42', 'r5_QTX_Plasma_Abeta40'),
    'x_ab42_40_r7': ('r7_QTX_Plasma_Abeta42', 'r7_QTX_Plasma_Abeta40'),
    'x_nfl_r2': 'r2_QTX_Plasma_NfL', 'x_nfl_r3': 'r3_QTX_Plasma_NfL', 'x_nfl_r5': 'r5_QTX_Plasma_NfL',
    'x_nfl_r7': 'r7_QTX_Plasma_NfL_V2',
    'x_gfap_r5': 'r5_QTX_Plasma_GFAP', 'x_gfap_r7': 'r7_QTX_Plasma_GFAP', 'x_gfap_r7_plus': 'r7_QTX_Plasma_GFAP_PLUS'}


def clinical(table, columns):
    t = pd.read_csv(util.only(FOLDER, f'{table}_*.csv'), low_memory=False, usecols=lambda c: c in set(columns))
    if t.duplicated(['MED_ID', 'VISIT_ID']).any():
        raise ValueError(f'{table}: more than 1 row per visit')
    return t


def number(s):
    """Numeric value with the refused and not-available codes (-8888, -9999) as missing."""
    s = pd.to_numeric(s, errors='coerce')
    return s.where(s > -8000)


def main():
    flow = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        book = pd.ExcelFile(FOLDER / PET_FILE)
        scans, listed = [], set()
        for k in (1, 2, 3):
            s = book.parse(f'Scan {k} - Inclusion')
            scans.append(s[['Med_ID', 'FBB_PET_month', 'FBB_PET_year', 'Age', 'Global_FBB_SUVR', 'AB_pos_FBB',
                            'Centiloid_Units_GlobalAmyloid']].assign(scan=k))
            for part in ('Inclusion', 'Exclusion', 'Pending'):
                listed |= set(book.parse(f'Scan {k} - {part}', usecols=['Med_ID']).Med_ID.dropna())
        plasma = pd.read_excel(FOLDER / PLASMA_FILE, sheet_name=PLASMA_SHEET)
    scans = pd.concat(scans, ignore_index=True)
    flow['participants with any florbetaben scan listed (included, excluded or pending)'] = int(len(listed))
    flow['participants whose first scan passed imaging quality control'] = int(scans[scans.scan.eq(1)].Med_ID.nunique())
    usable = scans[scans.AB_pos_FBB.isin([0, 1])]
    flow['participants whose first scan has a quantified result'] = int(usable[usable.scan.eq(1)].Med_ID.nunique())
    pet = usable.sort_values(['Med_ID', 'scan']).drop_duplicates('Med_ID').rename(columns={'Med_ID': 'MED_ID'})
    flow['participants with a quantified result on any scan (first such scan kept)'] = int(len(pet))
    pet['pet_month'] = (pet.FBB_PET_year * 12 + pet.FBB_PET_month - 1).astype(int)

    # Latest clinical visit dated in or before the month of the scan. When 2 visits are recorded in the same month,
    # the lower visit number is taken, which cannot be the later of the two.
    demo = clinical('interviewdemographics', ['MED_ID', 'VISIT_ID', 'VISIT_MONTH', 'VISIT_YEAR', 'ETHNICITY', 'AGE',
                                              'ID_GENDER', 'OM_BMI'])
    demo['visit_month'] = pd.to_numeric(demo.VISIT_YEAR) * 12 + demo.VISIT_MONTH.map(MONTHS)
    if demo.visit_month.isna().any():
        raise ValueError('visit without a date')
    visits = demo[['MED_ID', 'VISIT_ID', 'visit_month']]
    link = pet.merge(visits, on='MED_ID')
    link = link[link.visit_month <= link.pet_month].sort_values(['MED_ID', 'visit_month', 'VISIT_ID'],
                                                                ascending=[True, True, False])
    link = link.drop_duplicates('MED_ID', keep='last')
    flow['with a clinical visit dated in or before the month of that scan'] = int(len(link))
    f = link.sort_values('MED_ID').reset_index(drop=True)
    f['y'] = f.AB_pos_FBB.astype(int)
    lag = (f.pet_month - f.visit_month)
    f['aux_lag_months'] = lag.astype(float)      # months from the linked visit to the scan

    tables = {'interviewdemographics': demo}
    for table, cols in CLINICAL.items():
        t = tables.get(table)
        if t is None:
            t = clinical(table, ['MED_ID', 'VISIT_ID'] + list(cols.values()))
        got = f[['MED_ID', 'VISIT_ID']].merge(t, on=['MED_ID', 'VISIT_ID'], how='left')
        for name, col in cols.items():
            f[name] = number(got[col]).to_numpy()
    f['x_female'] = f.x_female.where(f.x_female.isin([0, 1]))             # 0 male, 1 female
    f['x_mmse'] = f.x_mmse.where(f.x_mmse.between(0, 30))
    f['x_bmi'] = f.x_bmi.where(f.x_bmi.between(10, 80))
    for c in ('x_hypertension', 'x_diabetes', 'x_dyslipidemia'):
        f[c] = f[c].where(f[c].isin([0, 1]))

    genes = pd.read_csv(util.only(FOLDER, 'genomics_*.csv')).drop_duplicates('MED_ID').set_index('MED_ID')
    f['x_apoe4_count'] = f.MED_ID.map(genes.APOE4_GENOTYPE.dropna().str.count('E4').astype(float))

    # Plasma: each assay is its own predictor. Value of the linked visit, else of the most recent earlier visit.
    p = plasma.rename(columns={'Med_ID': 'MED_ID', 'Visit_ID': 'VISIT_ID'})
    if p.duplicated(['MED_ID', 'VISIT_ID']).any():
        raise ValueError('plasma: more than 1 row per visit')
    p = p.merge(visits, on=['MED_ID', 'VISIT_ID']).merge(f[['MED_ID', 'pet_month', 'VISIT_ID']].rename(
        columns={'VISIT_ID': 'linked_visit'}), on='MED_ID')
    p = p[(p.visit_month <= p.pet_month) & (p.VISIT_ID <= p.linked_visit)].sort_values(['MED_ID', 'VISIT_ID'])
    values = {}
    for name, src in PLASMA.items():
        if isinstance(src, tuple):
            top, bottom = (pd.to_numeric(p[c], errors='coerce') for c in src)   # detection-limit and missing codes are negative
            values[name] = (top / bottom).where((top > 0) & (bottom > 0))
        else:
            v = pd.to_numeric(p[src], errors='coerce')
            values[name] = np.log(v.where(v > 0))
    values = pd.DataFrame(values).assign(MED_ID=p.MED_ID.to_numpy())
    last = values.groupby('MED_ID')[list(PLASMA)].last()                       # last non-missing value in visit order
    for name in PLASMA:
        f[name] = f.MED_ID.map(last[name])

    f['attr_age'] = f.x_age
    f['attr_sex'] = f.x_female.map({0.0: 'male', 1.0: 'female'})
    eth = f[['MED_ID', 'VISIT_ID']].merge(demo, on=['MED_ID', 'VISIT_ID'], how='left').ETHNICITY
    f['attr_race'] = eth.where(eth.isin(['Black', 'Hispanic', 'White'])).to_numpy()
    f['split'] = util.random_split(f.y)
    f['group'] = 0
    f['cluster'] = -1

    base = ['x_age', 'x_female', 'x_education', 'x_mmse', 'x_cdr_sb']
    full = base + ['x_apoe4_count', 'x_hypertension', 'x_diabetes', 'x_dyslipidemia', 'x_bmi', 'x_gds', 'x_lm_immediate',
                   'x_lm_delayed', 'x_sevlt_learning', 'x_sevlt_delayed', 'x_digit_span', 'x_fas', 'x_animals',
                   'x_trails_a', 'x_trails_b', 'x_dsst']
    keep = [*util.FIXED, 'aux_lag_months', *full, *PLASMA]
    util.write_task(
        TASK, f[keep], {'base': base, 'full': full, 'plasma': full + list(PLASMA)}, [], {}, util.steps(flow),
        [PET_FILE, f'{PLASMA_FILE} (sheet {PLASMA_SHEET})', 'genomics', *CLINICAL],
        "y = AB_pos_FBB of the first florbetaben scan with a quantified result: the imaging core's positivity flag, global SUVR above 1.08 "
        'with a whole-cerebellum reference',
        util.RANDOM_RULE,
        dict(coding=dict(
                x_female='0 male, 1 female', x_education='highest grade completed, years', x_cdr_sb='consensus CDR sum of boxes',
                x_apoe4_count='number of e4 alleles', history='consensus diagnoses CDX_HYPERTENSION, CDX_DIABETES, CDX_DYSLIPIDEMIA, 0 or 1',
                x_bmi='measured body mass index; values outside 10 to 80 set to missing', x_gds='Geriatric Depression Scale, 30 items',
                cognition='raw totals: Logical Memory I and II (stories A and B), SEVLT trials 1-5 and delayed recall, digit span, '
                          'FAS, animals, Trails A and B seconds, digit symbol substitution',
                plasma='Quanterix assays, one predictor per assay and release (releases are not on a common scale); natural log of '
                       'pg/mL for p-tau217, p-tau181, NfL and GFAP; Abeta42/Abeta40 as a ratio; below or above the detection '
                       'limit and not measured are missing'),
             timing='visit and scan dates are released as month and year; a visit in the same month as the scan counts as before it',
             excluded=['PET values, clinical reads of amyloid and tau PET, MRI measures', 'CSF measures', 'consensus cognitive diagnosis',
                       'plasma total tau, Luminex and MSD assays, metabolites', 'self-reported APOE carrier status',
                       'ethnoracial group as a predictor (kept as attr_race only)']))


if __name__ == '__main__':
    main()
