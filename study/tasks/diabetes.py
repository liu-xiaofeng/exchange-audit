"""Task diab_readmit: readmission within 30 days, first encounter per patient.

Run from the repository root:  python -m study.tasks.diabetes
Source: UCI Machine Learning Repository dataset 296, "Diabetes 130-US hospitals for years
1999-2008" (Strack et al., BioMed Research International 2014, doi 10.1155/2014/781670).
Writes <data>/tasks/diab_readmit.pkl and diab_readmit.json. No model is fitted.
Only aggregate counts are printed.
"""
import io
import zipfile

import numpy as np
import pandas as pd

from study.tasks import common as util

TASK = "diab_readmit"
URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
SHA256 = "f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a"
EXPECTED = (101766, 50)
DEATH_OR_HOSPICE = ["11", "13", "14", "19", "20", "21"]
UNKNOWN = {"not available", "null", "not mapped", "unknown/invalid"}
RARE = 100          # levels held by fewer people are pooled, outcome-blind
DRUG_SHARE = 0.01   # a drug is kept if at least this share of the cohort received it
SPECIALTIES = 10
DIAGNOSIS = ["circulatory", "respiratory", "digestive", "diabetes", "injury", "musculoskeletal",
             "genitourinary", "neoplasms", "other"]
STATUS = ["No", "Steady", "Up", "Down"]
EXCLUDED = {
    "readmitted": "outcome",
    "encounter_id": "identifier, used to find the first encounter",
    "patient_nbr": "identifier",
    "weight": "not in the task brief (missing for about 97%)",
    "payer_code": "not in the task brief",
}


def diagnosis_group(code):
    """The 9 groups of Strack et al. 2014, Table 2 (ICD-9)."""
    if code in ("?", ""):
        return np.nan
    if code[0] in "EV":
        return "other"
    k = int(float(code))
    if 390 <= k <= 459 or k == 785:
        return "circulatory"
    if 460 <= k <= 519 or k == 786:
        return "respiratory"
    if 520 <= k <= 579 or k == 787:
        return "digestive"
    if k == 250:
        return "diabetes"
    if 800 <= k <= 999:
        return "injury"
    if 710 <= k <= 739:
        return "musculoskeletal"
    if 580 <= k <= 629 or k == 788:
        return "genitourinary"
    if 140 <= k <= 239:
        return "neoplasms"
    return "other"


def read_mapping(text):
    """IDS_mapping.csv holds 3 code tables separated by a line with a lone comma."""
    tables, name = {}, None
    for record in pd.read_csv(io.StringIO(text), header=None, dtype=str, keep_default_na=False).itertuples(index=False):
        key, value = record[0].strip(), record[1].strip()
        if value == "description":
            name = key
            tables[name] = {}
        elif key:
            tables[name][key] = value
    return tables


def coded(ids, table, order_all):
    """Label by id, unknown descriptions to missing, rare levels pooled; ordered by numeric id."""
    labels = ids.map(lambda k: np.nan if table[k].lower() in UNKNOWN else f"{k}: {table[k]}").astype(object)
    labels, pooled = util.pool_rare(labels, RARE)
    order = sorted((v for v in labels.dropna().unique() if v != "other"), key=lambda v: int(v.split(":")[0]))
    if "other" in set(labels.dropna()):
        order.append("other")
    order_all.append(order)
    return util.codes(labels, order), pooled


def main():
    source = util.fetch(URL, util.CACHE / "uci296" / "diabetes130.zip", SHA256)
    with zipfile.ZipFile(util.DATA / source["file"]) as bundle:
        members = {name.lower(): name for name in bundle.namelist()}
        raw = pd.read_csv(io.BytesIO(bundle.read(members["diabetic_data.csv"])), dtype=str, keep_default_na=False)
        mapping = read_mapping(bundle.read(members["ids_mapping.csv"]).decode())
        source["members"] = sorted(bundle.namelist())
    if raw.shape != EXPECTED:
        raise ValueError(f"unexpected shape {raw.shape}")
    first, last = list(raw.columns).index("metformin"), list(raw.columns).index("metformin-pioglitazone")
    drugs = list(raw.columns[first:last + 1])
    listed = {"race", "gender", "age", "admission_type_id", "discharge_disposition_id", "admission_source_id",
              "time_in_hospital", "medical_specialty", "num_lab_procedures", "num_procedures",
              "num_medications", "number_outpatient", "number_emergency", "number_inpatient", "diag_1",
              "diag_2", "diag_3", "number_diagnoses", "max_glu_serum", "A1Cresult", "change", "diabetesMed"}
    if len(drugs) != 23 or listed | set(drugs) | set(EXCLUDED) != set(raw.columns):
        raise ValueError("every column must be either used or excluded with a reason")

    flow = [{"step": "encounters in diabetic_data.csv", "n": int(len(raw))}]
    raw["encounter_number"] = raw["encounter_id"].astype("int64")
    raw["patient_number"] = raw["patient_nbr"].astype("int64")
    raw = raw.sort_values(["patient_number", "encounter_number"]).drop_duplicates("patient_number", keep="first")
    flow.append({"step": "patients (first encounter = smallest encounter_id)", "n": int(len(raw))})
    ended = raw["discharge_disposition_id"].isin(DEATH_OR_HOSPICE)
    flow.append({"step": "excluded: first encounter ended in death or hospice "
                         "(discharge_disposition_id 11, 13, 14, 19, 20, 21)", "n": int(ended.sum())})
    raw = raw.loc[~ended].reset_index(drop=True)
    flow.append({"step": "analyzed", "n": int(len(raw))})
    y = raw["readmitted"].eq("<30").astype(int).to_numpy()
    if not set(raw["readmitted"].unique()) <= {"<30", ">30", "NO"}:
        raise ValueError("unexpected outcome level")

    orders, pooled = {}, {}
    band = raw["age"].str.extract(r"\[(\d+)-(\d+)\)").astype(float)
    midpoint = band.mean(axis=1).to_numpy()
    sex = raw["gender"].where(raw["gender"].isin(["Female", "Male"]), np.nan)
    race = raw["race"].where(raw["race"].ne("?"), np.nan)

    x = pd.DataFrame(index=raw.index)
    orders["x_race"] = ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"]
    x["x_race"] = util.codes(race, orders["x_race"])
    x["x_female"] = util.codes(sex, ["Male", "Female"])
    x["x_age_band_mid"] = midpoint
    holder = []
    x["x_admission_type"], pooled["x_admission_type"] = coded(raw["admission_type_id"], mapping["admission_type_id"], holder)
    orders["x_admission_type"] = holder.pop()
    x["x_admission_source"], pooled["x_admission_source"] = coded(raw["admission_source_id"], mapping["admission_source_id"], holder)
    orders["x_admission_source"] = holder.pop()
    x["x_time_in_hospital"] = raw["time_in_hospital"].astype(float)
    orders["x_diag_1"] = DIAGNOSIS
    x["x_diag_1"] = util.codes(raw["diag_1"].map(diagnosis_group), DIAGNOSIS)
    # Race is an attribute and never a predictor.
    x = x.drop(columns=["x_race"])
    orders.pop("x_race", None)
    base = list(x.columns)

    for name in ["num_lab_procedures", "num_procedures", "num_medications", "number_outpatient",
                 "number_emergency", "number_inpatient", "number_diagnoses"]:
        x[f"x_{name}"] = raw[name].astype(float)
    orders["x_a1c_result"] = ["None", "Norm", ">7", ">8"]
    x["x_a1c_result"] = util.codes(raw["A1Cresult"], orders["x_a1c_result"])
    orders["x_glucose_result"] = ["None", "Norm", ">200", ">300"]
    x["x_glucose_result"] = util.codes(raw["max_glu_serum"], orders["x_glucose_result"])
    x["x_med_change"] = util.codes(raw["change"], ["No", "Ch"])
    x["x_diabetes_med"] = util.codes(raw["diabetesMed"], ["No", "Yes"])
    share = {drug: float(raw[drug].ne("No").mean()) for drug in drugs}
    kept = [drug for drug in drugs if share[drug] >= DRUG_SHARE]
    for drug in kept:
        column = "x_drug_" + drug.replace("-", "_")
        orders[column] = STATUS
        x[column] = util.codes(raw[drug], STATUS)
    for name in ["diag_2", "diag_3"]:
        orders[f"x_{name}"] = DIAGNOSIS
        x[f"x_{name}"] = util.codes(raw[name].map(diagnosis_group), DIAGNOSIS)
    x["x_discharge_disposition"], pooled["x_discharge_disposition"] = coded(
        raw["discharge_disposition_id"], mapping["discharge_disposition_id"], holder)
    orders["x_discharge_disposition"] = holder.pop()
    specialty = raw["medical_specialty"].where(raw["medical_specialty"].ne("?"), np.nan)
    size = specialty.value_counts()
    top = list(size.sort_index().sort_values(ascending=False, kind="stable").index[:SPECIALTIES])
    orders["x_medical_specialty"] = top + ["other"]
    x["x_medical_specialty"] = util.codes(specialty.where(specialty.isin(top) | specialty.isna(), "other"),
                                          orders["x_medical_specialty"])
    full = list(x.columns)

    frame = pd.DataFrame({
        "y": y,
        "split": util.random_split(y),
        "group": 0,
        "cluster": -1,
        "attr_age": midpoint,
        "attr_sex": sex.str.lower().astype(object).where(sex.notna(), np.nan).to_numpy(),
        "attr_race": race.astype(object).where(race.notna(), np.nan).to_numpy(),
    })
    frame = pd.concat([frame, x], axis=1)
    util.write_task(
        TASK, frame, {"base": base, "full": full}, list(orders), orders, flow, [source],
        "y = 1 if the first encounter of the patient was followed by a readmission within 30 days "
        "(readmitted = '<30'), else 0 ('>30' or 'NO')",
        util.RANDOM_RULE,
        {
            "excluded_variables": EXCLUDED,
            "pooled_levels": pooled,
            "drug_share_with_drug": {k: round(v, 5) for k, v in share.items()},
            "drugs_kept": kept,
            "notes": [
                "Rows are ordered by patient_nbr before the split.",
                "The first encounter is chosen before the death or hospice exclusion.",
                "Diagnosis groups follow Strack et al. 2014, Table 2; '?' is missing.",
                f"Admission type, admission source and discharge disposition: descriptions {sorted(UNKNOWN)} "
                f"are missing; levels held by fewer than {RARE} people are pooled into 'other' (outcome-blind).",
                f"Medical specialty: the {SPECIALTIES} most frequent among recorded values in the analyzed "
                "cohort (outcome-blind), others pooled, '?' missing.",
                f"Per-drug status (No, Steady, Up, Down) is kept for drugs received by at least {DRUG_SHARE:.0%} "
                "of the cohort; x_med_change and x_diabetes_med cover all 23 drugs.",
                "'None' for HbA1c and glucose means the test was not done and is a level, not a missing value.",
                "attr_age and x_age_band_mid are the midpoint of the 10-year age band.",
                "Binary predictors are 0/1 floats and are not listed as categorical.",
            ],
        },
    )


if __name__ == "__main__":
    main()
