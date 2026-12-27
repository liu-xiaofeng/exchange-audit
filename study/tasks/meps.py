"""Task meps_admit: any inpatient hospital discharge in the second panel year.

Run from the repository root:  python -m study.tasks.meps
Source: Medical Expenditure Panel Survey longitudinal (2-year panel) public-use files,
Agency for Healthcare Research and Quality, https://meps.ahrq.gov. Panels 13 to 23
(first years 2008 to 2018). Panel number and both years are verified from each file
(PANEL column and variable labels) and were checked against each file's documentation.
Writes <data>/tasks/meps_admit.pkl and meps_admit.json. No model is fitted.
Only aggregate counts are printed. Survey weights are not used.
"""
import re
import zipfile

import numpy as np
import pandas as pd

from study.tasks import common as util

TASK = "meps_admit"
SITE = "https://meps.ahrq.gov/data_files/pufs/"
# (file, panel, first year, format, SHA-256 of the archive as downloaded on 24 December 2026)
PANELS = [
    ("h130", 13, 2008, "ssp", "c94ffbb82281ba2478841a70383b4bfe43fe52b69108cd63a5e8b22656c6b49b"),
    ("h139", 14, 2009, "ssp", "6b308c6d963d57dda9d92a43a2fcac9477f886239e04535d4b9f2ebd25668216"),
    ("h148", 15, 2010, "ssp", "54b9e05ce965297d5eb859c3abf7074d3abffe29eedb69b2d6ceea871d19bfb7"),
    ("h156", 16, 2011, "ssp", "34622915045cdc8fd2be946cf64faa3f7631180421b5342826afb73f383db158"),
    ("h164", 17, 2012, "ssp", "ed64b0618951cf772ff1c5a836bfee6bd1730f4f31c4c0014a41780e7ab5a871"),
    ("h172", 18, 2013, "ssp", "d141ad41a8c62e6e3925bf9e586ef9808097e3223c29b662bef6848e31db2ec2"),
    ("h183", 19, 2014, "ssp", "0da9e93fc4972b8cf1a38db80797eb773a2aa1c1d548a774afcb5f648ec554fa"),
    ("h193", 20, 2015, "ssp", "7dd45b5815dd704ba15fce37f3c7e48dae8636fa30a6e7e05730ef38aad5684b"),
    ("h202", 21, 2016, "dta", "758f709ae435fda7288f5e91fdd23b8c42c9108bb2c406fe0a3e80f8b9eaf1ea"),
    ("h210", 22, 2017, "dta", "d626bc7212a671206ef2d6879786780dec399b3031936155511e405880ac1cf6"),
    ("h217", 23, 2018, "dta", "895b38edf595adad0ddc25a471302e4c3ee7a4bdb26dd671b0ae0c742313c735"),
]
TEST_PANELS = 2          # the most recent panels are the evaluation sample
LAST_SECOND_YEAR = 2019  # panels whose second year is 2020 or later are not used

# predictor name -> source variable. "Ever diagnosed" flags are year-1 file variables (suffix Y1);
# chronic bronchitis and joint pain are 12-month questions asked at round 1.
DIAGNOSES = {
    "x_dx_high_bp": "HIBPDXY1", "x_dx_coronary": "CHDDXY1", "x_dx_angina": "ANGIDXY1",
    "x_dx_heart_attack": "MIDXY1", "x_dx_other_heart": "OHRTDXY1", "x_dx_stroke": "STRKDXY1",
    "x_dx_emphysema": "EMPHDXY1", "x_bronchitis_r1": "CHBRON1", "x_dx_high_chol": "CHOLDXY1",
    "x_dx_cancer": "CANCERY1", "x_dx_diabetes": "DIABDXY1", "x_joint_pain_r1": "JTPAIN1",
    "x_dx_arthritis": "ARTHDXY1", "x_dx_asthma": "ASTHDXY1",
}
UTILIZATION = {
    "x_office_visits": "OBTOTVY1", "x_outpatient_visits": "OPTOTVY1", "x_emergency_visits": "ERTOTY1",
    "x_inpatient_discharges": "IPDISY1", "x_inpatient_nights": "IPNGTDY1", "x_prescriptions": "RXTOTY1",
    "x_home_health_days": "HHTOTDY1",
}
RENAMED_2018 = {"DIABDXY1_M18": "DIABDXY1", "JTPAIN1_M18": "JTPAIN1"}
COMMON = ["DUPERSID", "PANEL", "YEARIND", "INSCPYR1", "INSCPYR2", "AGEY1X", "AGEY2X", "SEX", "HISPANX",
          "RTHLTH1", "MNHLTH1", "REGIONY1", "INSCOVY1", "POVCATY1", "VARSTR", "VARPSU", "TOTEXPY1",
          "IPDISY2", "ENDRFM3", "ENDRFY3", *DIAGNOSES.values(), *UTILIZATION.values()]
OPTIONAL = ["RACETHX", "RACEV1X", "RACETHNX", "RACEX"]
# "Ever diagnosed" flags whose year-2 value is read, in development panels only, for the timing check.
EVER = ["HIBPDX", "CHDDX", "ANGIDX", "MIDX", "OHRTDX", "STRKDX", "EMPHDX", "CHOLDX", "CANCER", "DIABDX",
        "ARTHDX", "ASTHDX"]
ROUND5_ASKED_UNTIL = 2016  # the conditions section was dropped from round 5 in 2017
DIAGNOSES_BY_STEM = {v[:-2]: v for v in DIAGNOSES.values() if v.endswith("Y1")}
DEV_PANELS = sorted(p for _, p, _, _, _ in PANELS)[:-TEST_PANELS]
RACE = ["Hispanic", "non-Hispanic White", "non-Hispanic Black", "non-Hispanic Asian",
        "non-Hispanic other or multiple"]
ORDERS = {
    "x_insurance": ["any private", "public only", "uninsured"],
    "x_region": ["Northeast", "Midwest", "South", "West"],
}


def url_of(name, kind):
    return f"{SITE}{name}/{name}dta.zip" if kind == "dta" else f"{SITE}{name}ssp.zip"


def read_panel(name, kind, archive):
    """Return the needed columns (upper-case names) and the variable labels of one file."""
    folder = util.CACHE / "meps" / "extracted"
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        (member,) = bundle.namelist()
        info = bundle.getinfo(member)
        target = folder / member
        if not target.exists() or target.stat().st_size != info.file_size:
            bundle.extract(member, folder)
    wanted = set(COMMON) | set(OPTIONAL) | set(RENAMED_2018) | {k + "Y2" for k in EVER}
    if kind == "dta":
        with pd.read_stata(target, iterator=True, convert_categoricals=False) as reader:
            labels = dict(reader.variable_labels())
        keep = [k for k in labels if k.upper() in wanted]
        data = pd.read_stata(target, columns=keep, convert_categoricals=False)
        labels = {k.upper(): v for k, v in labels.items()}
        data.columns = [c.upper() for c in data.columns]
    else:
        reader = pd.read_sas(target, format="xport", iterator=True)
        try:
            labels = {f["name"].decode() if isinstance(f["name"], bytes) else f["name"]:
                      f["label"].decode("latin1") if isinstance(f["label"], bytes) else f["label"]
                      for f in reader.fields}
            data = reader.read()
        finally:
            reader.close()
        data = data[[c for c in data.columns if c in wanted]].copy()
    data = data.rename(columns=RENAMED_2018)
    identifier = data.pop("DUPERSID").map(lambda v: v.decode() if isinstance(v, bytes) else str(v)).str.strip()
    data = data.astype(float)
    # SAS transport stores 0 as a denormal that pandas returns as about 5e-79.
    data = data.where(data.abs() > 1e-50, 0.0)
    data.insert(0, "DUPERSID", identifier)
    return data, labels


def year_in(label):
    found = re.search(r"12/31/(\d\d)", label)
    return 2000 + int(found.group(1))


def positive(values):
    """MEPS reserves negative codes (-1, -7, -8, -9, -15) for missing."""
    return values.where(values >= 0, np.nan)


def yes_no(values):
    return values.map({1.0: 1.0, 2.0: 0.0})


def derive_race(hispanic, race):
    """RACETHX rule: Hispanic first, then White, Black, Asian alone; all others 'other or multiple'."""
    derived = race.map({1.0: RACE[1], 2.0: RACE[2], 3.0: RACE[4], 4.0: RACE[3], 5.0: RACE[4], 6.0: RACE[4]})
    return derived.where(hispanic != 1, RACE[0])


def race_of(data, checks, panel):
    """5-level race/ethnicity. Panels 13 to 15 lack RACETHX and are derived from HISPANX and RACEX."""
    if "RACETHX" in data:
        race = data["RACETHX"].map(dict(zip([1.0, 2.0, 3.0, 4.0, 5.0], RACE)))
        same = derive_race(data["HISPANX"], data["RACEV1X"]).fillna("") == race.fillna("")
        checks["racethx_equals_rule_on_hispanx_racev1x"][str(panel)] = float(same.mean())
        return race, "RACETHX"
    race = derive_race(data["HISPANX"], data["RACEX"])
    old = data["RACETHNX"].map({1.0: RACE[0], 2.0: RACE[2], 3.0: RACE[3]})
    same = (old.fillna("rest") == race.where(race.isin([RACE[0], RACE[2], RACE[3]]), "rest"))
    checks["derived_race_consistent_with_racethnx"][str(panel)] = float(same.mean())
    return race, "HISPANX and RACEX"


def main():
    sources, parts, per_panel = [], [], {}
    checks = {"race_source": {}, "racethx_equals_rule_on_hispanx_racev1x": {},
              "derived_race_consistent_with_racethnx": {}}
    switched = []
    steps = ["records in file", "in both years (YEARIND = 1)", "in scope in both years (INSCPYR1 = INSCPYR2 = 1)",
             "age at end of year 1 recorded", "aged 18 or more at end of year 1", "year-2 discharges recorded"]
    for name, panel, year, kind, digest in PANELS:
        if year + 1 > LAST_SECOND_YEAR:
            raise ValueError("second year after 2019")
        source = util.fetch(url_of(name, kind), util.CACHE / "meps" / f"{name}{kind}.zip", digest)
        data, labels = read_panel(name, kind, util.DATA / source["file"])
        missing = [c for c in COMMON if c not in data.columns]
        if missing:
            raise ValueError(f"{name}: missing {missing}")
        if set(data["PANEL"].unique()) != {float(panel)}:
            raise ValueError(f"{name}: PANEL is not {panel}")
        if year_in(labels["AGEY1X"]) != year or year_in(labels["AGEY2X"]) != year + 1:
            raise ValueError(f"{name}: years in labels differ from {year}-{year + 1}")
        if data["DUPERSID"].duplicated().any():
            raise ValueError(f"{name}: duplicated person identifier")
        source.update({"panel": panel, "year_1": year, "year_2": year + 1, "records": int(len(data)),
                       "variables": len(labels)})
        sources.append(source)

        counts = [len(data)]
        data = data[data["YEARIND"] == 1]
        counts.append(len(data))
        data = data[(data["INSCPYR1"] == 1) & (data["INSCPYR2"] == 1)]
        counts.append(len(data))
        data = data[data["AGEY1X"] >= 0]
        counts.append(len(data))
        data = data[data["AGEY1X"] >= 18]
        counts.append(len(data))
        data = data[data["IPDISY2"] >= 0]
        counts.append(len(data))
        per_panel[str(panel)] = dict(zip(steps, map(int, counts)))

        race, origin = race_of(data, checks, panel)
        checks["race_source"][str(panel)] = origin
        month = np.where((data["ENDRFY3"] == year + 1) & data["ENDRFM3"].between(1, 12), data["ENDRFM3"], np.nan)
        if panel in DEV_PANELS and year + 1 <= ROUND5_ASKED_UNTIL:
            # Development panels only: a year-1 flag that is No and Yes one year later.
            later = pd.concat([(data[DIAGNOSES_BY_STEM[k]] == 2) & (data[k + "Y2"] == 1) for k in EVER], axis=1)
            switched.append(pd.DataFrame({"case": (data["IPDISY2"] > 0).to_numpy(),
                                          "any": later.any(axis=1).to_numpy(), "month": month}))
        part = pd.DataFrame({
            "panel": panel,
            "person": data["DUPERSID"].to_numpy(),
            "y": (data["IPDISY2"] > 0).astype(int).to_numpy(),
            "stratum": data["VARSTR"].to_numpy(),
            "unit": data["VARPSU"].to_numpy(),
            "attr_age": data["AGEY1X"].to_numpy(),
            "attr_sex": data["SEX"].map({1.0: "male", 2.0: "female"}).to_numpy(),
            "attr_race": race.astype(object).where(race.notna(), np.nan).to_numpy(),
            "round3_end_month": month,
            "x_age": data["AGEY1X"].to_numpy(),
            "x_female": data["SEX"].map({1.0: 0.0, 2.0: 1.0}).to_numpy(),
            "x_health_r1": data["RTHLTH1"].where(data["RTHLTH1"].between(1, 5), np.nan).to_numpy(),
            "x_mental_health_r1": data["MNHLTH1"].where(data["MNHLTH1"].between(1, 5), np.nan).to_numpy(),
        })
        for column, variable in DIAGNOSES.items():
            part[column] = yes_no(data[variable]).to_numpy()
        part["x_insurance"] = data["INSCOVY1"].map({1.0: 0.0, 2.0: 1.0, 3.0: 2.0}).to_numpy()
        part["x_poverty_category"] = data["POVCATY1"].where(data["POVCATY1"].between(1, 5), np.nan).to_numpy()
        part["x_region"] = data["REGIONY1"].map({1.0: 0.0, 2.0: 1.0, 3.0: 2.0, 4.0: 3.0}).to_numpy()
        for column, variable in UTILIZATION.items():
            part[column] = positive(data[variable]).to_numpy()
        part["x_log1p_total_expenditure"] = np.log1p(positive(data["TOTEXPY1"])).to_numpy()
        parts.append(part)

    table = pd.concat(parts, ignore_index=True).sort_values(["panel", "person"], kind="stable").reset_index(drop=True)
    if table.duplicated(["panel", "person"]).any():
        raise ValueError("a person appears twice")
    panels = [p for _, p, _, _, _ in PANELS]
    test_panels = [p for p in sorted(panels) if p not in DEV_PANELS]
    table["split"] = np.where(table["panel"].isin(test_panels), "test", "dev")
    table["group"] = 0
    # Resampling unit: variance-estimation PSU within stratum, pooled over panels as the files intend.
    unit = table["stratum"].astype(int).astype(str) + "-" + table["unit"].astype(int).astype(str)
    table["cluster"] = unit.map({k: i for i, k in enumerate(sorted(unit.unique()))})

    dev = table["split"].eq("dev")
    months = table.loc[dev, "round3_end_month"]
    checks["round3_interview_end_month_dev_share"] = {
        str(int(k)): round(float(v), 4) for k, v in months.value_counts(normalize=True).sort_index().items()}
    checks["round3_end_in_year_2_recorded_dev_share"] = round(float(months.notna().mean()), 4)
    seen = pd.concat(switched, ignore_index=True)
    window = float((seen["month"] - 0.5).mean())  # months of year 2 elapsed at the round-3 interview
    rate = seen.groupby("case")["any"].mean()
    checks["diagnosis_flag_timing_dev_panels_13_to_20"] = {
        "description": "Development panels whose round 5 still asked the conditions. A year-1 'ever "
                       "diagnosed' flag that is No and Yes in the year-2 file was switched on between the "
                       "round-3 and round-5 interviews (about 12 months). Scaling that share by the mean "
                       "months of year 2 elapsed at round 3 gives a rough size for year-1 flags switched on "
                       "by a diagnosis made in year 2.",
        "n": int(len(seen)), "cases": int(seen["case"].sum()),
        "share_with_a_flag_switched_on_later_cases": round(float(rate[True]), 4),
        "share_with_a_flag_switched_on_later_non_cases": round(float(rate[False]), 4),
        "mean_months_of_year_2_before_round_3": round(window, 2),
        "rough_share_of_cases_with_a_year_2_diagnosis_in_a_year_1_flag": round(float(rate[True]) * window / 12, 4),
        "rough_share_of_non_cases_with_a_year_2_diagnosis_in_a_year_1_flag": round(float(rate[False]) * window / 12, 4),
    }
    checks["clusters_shared_between_dev_and_test"] = int(
        len(set(table.loc[dev, "cluster"]) & set(table.loc[~dev, "cluster"])))

    base = (["x_age", "x_female", "x_health_r1", "x_mental_health_r1"] + list(DIAGNOSES)
            + ["x_insurance", "x_poverty_category", "x_region"])
    # The "ever diagnosed" flags (x_dx_*) are answered up to the round-3 interview, held in the first months of the outcome year,
    # so they are kept in the file but are not predictors.
    base = [c for c in base if not c.startswith("x_dx_")]
    full = base + list(UTILIZATION) + ["x_log1p_total_expenditure"]
    by_panel = table.groupby("panel")["y"].agg(["size", "sum"])
    for panel, row in by_panel.iterrows():
        per_panel[str(panel)].update({"analyzed": int(row["size"]), "cases": int(row["sum"]),
                                      "split": "test" if panel in test_panels else "dev"})
    flow = [{"step": step, "n": int(sum(per_panel[str(p)][step] for p in panels))} for step in steps]
    flow.append({"step": "analyzed", "n": int(len(table))})
    frame = table[util.FIXED + full]
    util.write_task(
        TASK, frame, {"base": base, "full": full}, list(ORDERS), ORDERS, flow, sources,
        "y = 1 if the number of inpatient hospital discharges in the second panel year (IPDISY2) is 1 or "
        "more, else 0",
        f"temporal: panels {test_panels[0]} and {test_panels[1]} (the 2 most recent, first years "
        f"{PANELS[-2][2]} and {PANELS[-1][2]}) are evaluation; panels {min(panels)} to {test_panels[0] - 1} "
        "are development",
        {
            "flow_by_panel": per_panel,
            "source_variables": {**DIAGNOSES, **UTILIZATION, "x_age": "AGEY1X", "x_female": "SEX",
                                 "x_health_r1": "RTHLTH1", "x_mental_health_r1": "MNHLTH1",
                                 "x_insurance": "INSCOVY1", "x_poverty_category": "POVCATY1",
                                 "x_region": "REGIONY1", "x_log1p_total_expenditure": "log1p(TOTEXPY1)",
                                 "attr_race": "RACETHX, or HISPANX and RACEX in panels 13 to 15",
                                 "cluster": "VARSTR and VARPSU"},
            "checks": checks,
            "notes": [
                "Panels 13 to 23 are every consecutive panel before 2020 whose file holds the complete set of "
                "year-1 priority-condition variables; Panel 12 lacks the cancer flag and round-1 chronic "
                "bronchitis, and Panels 1 to 11 have no year-1 diagnosis flags (asked in rounds 3 and 5 only).",
                "Timing caveat: the 'ever diagnosed' flags of year 1 (x_dx_*) include answers given at the "
                "round-3 interview, which takes place in the first months of year 2 (see "
                "checks.round3_interview_end_month_dev_share). A diagnosis first made between 1 January of "
                "year 2 and that interview can therefore switch a year-1 flag on. Round-specific versions "
                "of these flags are not in the public files, so this cannot be removed.",
                "x_bronchitis_r1 and x_joint_pain_r1 are 12-month questions at round 1. In Panel 23 they and "
                "diabetes come from the 2018 questionnaire revision (JTPAIN1_M18, DIABDXY1_M18).",
                "x_log1p_total_expenditure is in nominal dollars of year 1 (2008 to 2018); not deflated.",
                "Negative MEPS codes are missing. x_age is top-coded at 85 by the source.",
                "cluster = variance-estimation PSU within stratum (VARSTR, VARPSU), one code per pair over "
                "all panels; households are nested in these units. Set to -1 to resample people instead.",
                "Race or ethnicity is not a predictor in this task. Survey weights are not used.",
                "attr_race follows RACETHX (Hispanic; non-Hispanic White, Black, Asian alone; other or "
                "multiple). Panels 13 to 15 apply the same rule to HISPANX and RACEX. The rule reproduces "
                "RACETHX exactly in Panel 16; from Panel 17 RACEV1X pools Pacific Islanders with Asians, "
                "which explains agreement slightly below 1 in checks.racethx_equals_rule_on_hispanx_racev1x.",
                "Binary predictors are 0/1 floats and are not listed as categorical; self-rated health "
                "(1 excellent to 5 poor) and poverty category (1 to 5) are ordered and kept numeric.",
            ],
        },
    )


if __name__ == "__main__":
    main()
