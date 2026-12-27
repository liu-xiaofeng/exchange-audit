"""NHANES cohort: eligibility, linkage to the public mortality files, strata and predictors.

Statistical research only. Read the NCHS Data User Agreement before use.
https://www.cdc.gov/nchs/policy/data-user-agreement.html
"""
import numpy as np
import pandas as pd

COLS = {
    "DEMO": "RIDAGEYR RIAGENDR RIDSTATR SDMVSTRA SDMVPSU WTMEC2YR",
    "BMX": "BMXBMI BMXWAIST",
    "BPX": "BPXSY1 BPXSY2 BPXSY3 BPXSY4 BPXDI1 BPXDI2 BPXDI3 BPXDI4 BPXPLS",
    "BPQ": "BPQ020",
    "SMQ": "SMQ020 SMQ040",
    "DIQ": "DIQ010",
    "MCQ": "MCQ160B MCQ160C MCQ160D MCQ160E MCQ160F MCQ220",
    "HUQ": "HUQ010",
    "BIO": "LBXSAL LBXSBU LBXSGTSI",
    "GHB": "LBXGH",
    "CBC": "LBXWBCSI LBXHGB LBXPLTSI LBXRDW",
}
DEVELOPMENT = (1999, 2001, 2003)
TEST = (2011, 2013)


def baseline(paths, year):
    frame = None
    for key, names in COLS.items():
        z = pd.read_sas(paths[year, key], format="xport")[["SEQN"]+names.split()]
        if z.SEQN.isna().any() or not z.SEQN.is_unique:
            raise ValueError(f"Invalid linkage key for {key} in {year}")
        frame = z if frame is None else frame.merge(z, on="SEQN", how="left", validate="1:1")
    frame["year"] = year
    frame["SEQN"] = frame.SEQN.astype(int)
    eligible = frame.RIDAGEYR.ge(40) & frame.RIDSTATR.eq(2)
    frame = frame.loc[eligible].copy()
    if frame[["SDMVSTRA", "SDMVPSU"]].isna().any().any() or not frame.RIAGENDR.isin([1, 2]).all():
        raise ValueError("Incomplete design or sex variables")
    return frame


def mortality(path):
    # NCHS public SAS example. Original positions 1-6, 15, 16 and 46-48.
    colspecs = [(0, 6), (14, 15), (15, 16), (45, 48)]
    fields = ["SEQN", "eligible", "status", "months"]
    z = pd.read_fwf(path, colspecs=colspecs, names=fields, na_values=["."])
    for key in fields:
        z[key] = pd.to_numeric(z[key], errors="raise")
    if not z.SEQN.is_unique or not z.eligible.isin([1, 2, 3]).all():
        raise ValueError("Invalid public mortality linkage")
    return z


def link(frame, source):
    d = frame.merge(mortality(source), on="SEQN", how="left", validate="1:1", sort=False)
    if not d.eligible.notna().all() or not d.SEQN.equals(frame.SEQN.reset_index(drop=True)):
        raise ValueError("Missing linkage row or changed order")
    d["y"] = np.nan
    valid = d.eligible.eq(1) & d.status.isin([0, 1]) & d.months.ge(0)
    dead = valid & d.status.eq(1) & d.months.le(60)
    control = valid & (d.months.gt(60) | (d.status.eq(0) & d.months.eq(60)))
    d.loc[dead, "y"] = 1
    d.loc[control, "y"] = 0
    return d


def age_terms(a):
    # Natural cubic spline with boundary knots 40 and 80, interior 50, 60 and 70.
    def d(k):
        return (np.maximum(a-k, 0)**3-np.maximum(a-80, 0)**3)/(80-k)
    return np.column_stack([a]+[d(k)-d(70) for k in (40, 50, 60)])


def boolean(x):
    return x.eq(1).astype(float).where(x.isin([1, 2]))


def design(d):
    age = d.RIDAGEYR.clip(upper=80)
    sex = d.RIAGENDR.eq(2).astype(int)
    diabetes = d.DIQ010.map({1: 1, 2: 0, 3: 0})
    group = np.c_[age//5, sex, diabetes.fillna(2)].astype(int)
    demographics = np.c_[age_terms(age), sex]
    # A = interview history. Current means smoking daily or some days.
    known = d.SMQ020.eq(2) | (d.SMQ020.eq(1) & d.SMQ040.isin([1, 2, 3]))
    current = d.SMQ040.isin([1, 2]).astype(float).where(known)
    former = d.SMQ040.eq(3).astype(float).where(known)
    current.loc[d.SMQ020.eq(2)] = 0.
    former.loc[d.SMQ020.eq(2)] = 0.
    general = d.HUQ010.where(d.HUQ010.isin(range(1, 6)))
    history = np.column_stack([general, diabetes, current, former, boolean(d.BPQ020)]
                              + [boolean(d[k]) for k in COLS["MCQ"].split()])
    # B = examination and nonfasting blood measurements.
    sys_bp = d[[f"BPXSY{j}" for j in range(1, 5)]].mean(axis=1)
    dia_bp = d[[f"BPXDI{j}" for j in range(1, 5)]].mean(axis=1)
    examination = np.c_[d.BMXBMI, (d.BMXBMI-25)**2, d.BMXWAIST, sys_bp, (sys_bp-120)**2,
                        dia_bp, (dia_bp-75)**2, d.BPXPLS, d.LBXGH, d.LBXSAL,
                        np.log1p(d.LBXSBU), np.log1p(d.LBXSGTSI), np.log1p(d.LBXWBCSI),
                        d.LBXHGB, (d.LBXHGB-14)**2, np.log1p(d.LBXPLTSI), d.LBXRDW]
    full = np.c_[demographics, history, examination]
    if np.isinf(full).any():
        raise ValueError("Infinite baseline predictor")
    return group, dict(first=np.c_[demographics, examination], second=np.c_[demographics, history],
                       boost=full, logistic=full)
