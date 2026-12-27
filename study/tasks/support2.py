"""Task support_mort: death within 180 days of study entry (SUPPORT2).

Run from the repository root:  python -m study.tasks.support2
Downloads the public archive and writes
<data>/tasks/support_mort.pkl and support_mort.json. No model is fitted.
Data obtained from https://hbiostat.org/data courtesy of the Vanderbilt University
Department of Biostatistics. Dictionary: https://hbiostat.org/data/repo/csupport2 and
https://hbiostat.org/data/repo/supportdesc. Only aggregate counts are printed.
"""
import io
import zipfile

import numpy as np
import pandas as pd

from study.tasks import common as util

TASK = "support_mort"
ARCHIVE = util.CACHE / "support2" / "support2csv.zip"
URL = "https://hbiostat.org/data/repo/support2csv.zip"
SHA256 = "8ed43980742a18e1847a8dfc5530bc4b30564ad9e4ad1b1b50bbc5d29d8c86fe"
EXPECTED = (9105, 47)
HORIZON = 180

PHYSIOLOGY = ["meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili", "crea", "sod", "ph",
              "glucose", "bun", "urine"]
EXCLUDED = {
    "death": "outcome", "d.time": "outcome", "hospdead": "outcome-derived",
    "slos": "length of stay, known after the prediction time",
    "sfdm2": "2-month functional outcome, includes death",
    "charges": "accrued after the prediction time", "totcst": "accrued after the prediction time",
    "totmcst": "accrued after the prediction time",
    "avtisst": "average intervention score over days 3 to 25",
    "hday": "excluded by the task brief", "dnr": "order may follow study entry",
    "dnrday": "order may follow study entry",
    "aps": "score from an earlier model", "sps": "score from an earlier model",
    "surv2m": "prediction of the SUPPORT model", "surv6m": "prediction of the SUPPORT model",
    "prg2m": "physician's survival estimate", "prg6m": "physician's survival estimate",
    "adlsc": "imputed and calibrated ADL score",
    "dzclass": "4-level coarsening of dzgroup, which is included",
}


def main():
    source = util.fetch(URL, ARCHIVE, SHA256)
    with zipfile.ZipFile(ARCHIVE) as bundle:
        # Every data line carries an unlabeled leading row number.
        raw = pd.read_csv(io.BytesIO(bundle.read("support2.csv")), index_col=0)
    if raw.shape != EXPECTED or not (raw.index == np.arange(1, len(raw) + 1)).all():
        raise ValueError("unexpected layout of support2.csv")
    used = {"age", "sex", "dzgroup", "num.co", "scoma", "income", "edu", "race", "diabetes", "dementia",
            "ca", "adlp", "adls", *PHYSIOLOGY}
    if used | set(EXCLUDED) != set(raw.columns) or used & set(EXCLUDED):
        raise ValueError("every column must be either used or excluded with a reason")

    death = raw["death"].to_numpy()
    days = raw["d.time"].to_numpy()
    if not np.isin(death, [0, 1]).all() or not (np.isfinite(days) & (days >= 0)).all():
        raise ValueError("invalid outcome or follow-up")
    # The predictors are day-3 values, so follow-up starts after day 3.
    short = ((death == 0) & (days < HORIZON)) | (days <= 3)
    flow = [
        {"step": "patients in support2.csv", "n": int(len(raw))},
        {"step": "excluded: follow-up ended on or before day 3", "n": int((days <= 3).sum())},
        {"step": f"excluded: alive with fewer than {HORIZON} days of follow-up",
         "n": int(((death == 0) & (days < HORIZON) & (days > 3)).sum())},
        {"step": "analyzed", "n": int((~short).sum())},
    ]
    early = int(((death == 1) & (days <= 3))[~short].sum())
    raw = raw.loc[~short].reset_index(drop=True)
    y = ((raw["death"] == 1) & (raw["d.time"] <= HORIZON)).astype(int).to_numpy()

    orders = {
        "x_dzgroup": ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer", "Coma", "Lung Cancer",
                      "MOSF w/Malig"],
        "x_income": ["under $11k", "$11-$25k", "$25-$50k", ">$50k"],
        "x_race": ["white", "black", "asian", "other", "hispanic"],
        "x_cancer": ["no", "yes", "metastatic"],
    }
    x = pd.DataFrame({
        "x_age": raw["age"].astype(float),
        "x_female": util.codes(raw["sex"], ["male", "female"]),
        "x_dzgroup": util.codes(raw["dzgroup"], orders["x_dzgroup"]),
        "x_num_comorbid": raw["num.co"].astype(float),
        "x_coma_score": raw["scoma"].astype(float),
    })
    for name in PHYSIOLOGY:
        x[f"x_{name}"] = raw[name].astype(float)
    x["x_income"] = util.codes(raw["income"], orders["x_income"])
    x["x_education"] = raw["edu"].astype(float)
    x["x_race"] = util.codes(raw["race"], orders["x_race"])
    x["x_diabetes"] = raw["diabetes"].astype(float)
    x["x_dementia"] = raw["dementia"].astype(float)
    x["x_cancer"] = util.codes(raw["ca"], orders["x_cancer"])
    x["x_adl_patient"] = raw["adlp"].astype(float)
    x["x_adl_surrogate"] = raw["adls"].astype(float)
    base = ["x_age", "x_female", "x_dzgroup", "x_num_comorbid", "x_coma_score"]
    # Race is an attribute and never a predictor.
    x = x.drop(columns=["x_race"])
    orders.pop("x_race", None)
    full = base + [c for c in x.columns if c not in base]

    # Stratum: diagnostic group crossed with age decade.
    decade = np.floor(raw["age"].to_numpy() / 10).astype(int)
    label = raw["dzgroup"].astype(str) + "|" + pd.Series(decade).astype(str)
    levels = sorted(label.unique())
    group = label.map({name: k for k, name in enumerate(levels)}).to_numpy()

    frame = pd.DataFrame({
        "y": y,
        "split": util.random_split(y),
        "group": group,
        "cluster": -1,
        "attr_age": raw["age"].astype(float).to_numpy(),
        "attr_sex": raw["sex"].astype(str).to_numpy(),
        "attr_race": raw["race"].astype(object).where(raw["race"].notna(), np.nan).to_numpy(),
    })
    frame = pd.concat([frame, x], axis=1)
    sizes = pd.Series(group).value_counts()
    util.write_task(
        TASK, frame, {"base": base, "full": full}, list(orders), orders, flow, [source],
        f"y = 1 if death = 1 and d.time <= {HORIZON} days from study entry, else 0; people alive with fewer "
        f"than {HORIZON} days of follow-up are excluded",
        util.RANDOM_RULE,
        {
            "group_labels": {str(k): name for k, name in enumerate(levels)},
            "group_size": {"min": int(sizes.min()), "median": float(sizes.median()), "max": int(sizes.max()),
                           "below_10": int((sizes < 10).sum())},
            "excluded_variables": EXCLUDED,
            "checks": {"deaths_on_or_before_day_3_kept": early,
                       "minimum_follow_up_days": int(raw["d.time"].min())},
            "notes": [
                "group = integer code of dzgroup crossed with floor(age / 10); labels under group_labels.",
                "x_adl_patient and x_adl_surrogate are adlp and adls (ADL counts reported at the day-3 "
                "interview); the imputed adlsc is excluded.",
                "Binary predictors are 0/1 floats and are not listed as categorical.",
            ],
        },
    )


if __name__ == "__main__":
    main()
