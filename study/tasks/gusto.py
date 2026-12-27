"""Task gusto_mort: death by day 30 after myocardial infarction (GUSTO-I).

Run from the repository root:  python -m study.tasks.gusto
Writes <data>/tasks/gusto_mort.pkl and gusto_mort.json. No model is fitted.
Data obtained from https://hbiostat.org/data courtesy of the Vanderbilt University
Department of Biostatistics. Only aggregate counts are printed.
"""

import numpy as np
import pandas as pd

from study.tasks import common as util

import pyreadr

TASK = "gusto_mort"
URL = "https://hbiostat.org/data/repo/gusto.rda"
SHA256 = "e12bc58730894fa26f31b5b4ea963a878e855d7f2d53e47991cf8bb80b84d8e1"
EXPECTED = (40830, 29)

EXCLUDED = {
    "sho": "recode of Killip class III or IV (identical in every row)",
    "ant": "recode of infarct location = anterior (identical in every row)",
    "hig": "recode of anterior infarct or previous infarction (identical in every row)",
    "hyp": "recode of systolic pressure below 100 mmHg (agreement reported under checks)",
    "hrt": "recode of pulse above 80 per minute (agreement reported under checks)",
    "tpa": "recode of the treatment arm; missing for the combination arm",
    "ttr": "label 'Time to Relief of Chest Pain > 1h': describes the course after presentation, "
           "so it is not a baseline variable",
    "regl": "region; used only for the split",
    "grpl": "geographic group nested in region",
    "grps": "geographic group nested in region",
    "day30": "outcome",
}


def main():
    source = util.fetch(URL, util.CACHE / "gusto" / "gusto.rda", SHA256)
    raw = pyreadr.read_r(str(util.DATA / source["file"]))["gusto"]
    if raw.shape != EXPECTED:
        raise ValueError(f"unexpected shape {raw.shape}")
    if raw.drop(columns=["tpa"]).isna().any().any():
        raise ValueError("unexpected missing values")
    flow = [{"step": "patients in gusto.rda", "n": int(len(raw))}]

    killip = raw["Killip"].astype(str)
    location = raw["miloc"].astype(str)
    previous = raw["pmi"].astype(str).eq("yes")
    checks = {
        "sho_equals_killip_3_or_4": float((killip.isin(["III", "IV"]).astype(int) == raw["sho"]).mean()),
        "ant_equals_anterior": float((location.eq("Anterior").astype(int) == raw["ant"]).mean()),
        "hig_equals_anterior_or_previous": float(((location.eq("Anterior") | previous).astype(int) == raw["hig"]).mean()),
        "hyp_equals_sysbp_below_100": float(((raw["sysbp"] < 100).astype(int) == raw["hyp"]).mean()),
        "hrt_equals_pulse_above_80": float(((raw["pulse"] > 80).astype(int) == raw["hrt"]).mean()),
        "pulse_recorded_as_0": int((raw["pulse"] == 0).sum()),
        "sysbp_recorded_as_0": int((raw["sysbp"] == 0).sum()),
    }
    if min(checks["sho_equals_killip_3_or_4"], checks["ant_equals_anterior"],
           checks["hig_equals_anterior_or_previous"]) < 1 or min(
           checks["hyp_equals_sysbp_below_100"], checks["hrt_equals_pulse_above_80"]) < 0.999:
        raise ValueError("a variable excluded as a recode is not a recode")
    for name in ("htn", "pan", "fam", "prevcvd", "prevcabg"):
        if set(raw[name].unique()) != {1, 2}:
            raise ValueError(f"{name}: expected codes 1 and 2")

    orders = {
        "x_killip": ["I", "II", "III", "IV"],
        "x_mi_location": ["Inferior", "Other", "Anterior"],
        "x_smoking": ["never", "quit", "current"],
        "x_treatment": ["SK", "tPA", "SK+tPA"],
    }
    x = pd.DataFrame({
        "x_age": raw["age"].astype(float),
        "x_female": raw["sex"].astype(str).eq("female").astype(float),
        "x_killip": util.codes(killip, orders["x_killip"]),
        "x_sysbp": raw["sysbp"].astype(float),
        "x_pulse": raw["pulse"].astype(float),
        "x_st_leads": raw["ste"].astype(float),
        "x_mi_location": util.codes(location, orders["x_mi_location"]),
        "x_previous_mi": previous.astype(float),
        "x_height": raw["height"].astype(float),
        "x_weight": raw["weight"].astype(float),
        "x_hypertension": (raw["htn"] - 1).astype(float),
        "x_smoking": util.codes(raw["smk"].astype(str), orders["x_smoking"]),
        "x_diabetes": raw["dia"].astype(float),
        "x_previous_angina": (raw["pan"] - 1).astype(float),
        "x_family_history": (raw["fam"] - 1).astype(float),
        "x_previous_cvd": (raw["prevcvd"] - 1).astype(float),
        "x_previous_cabg": (raw["prevcabg"] - 1).astype(float),
        "x_treatment": util.codes(raw["tx"].astype(str), orders["x_treatment"]),
    })
    base = ["x_age", "x_female", "x_killip"]
    full = base + [c for c in x.columns if c not in base]

    region = raw["regl"].to_numpy()
    split, test_regions = util.ordered_region_split(region)
    sizes = pd.Series(region).value_counts().sort_index()
    frame = pd.DataFrame({
        "y": raw["day30"].astype(int).to_numpy(),
        "split": split,
        "group": 0,
        "cluster": -1,
        "attr_age": raw["age"].astype(float).to_numpy(),
        "attr_sex": raw["sex"].astype(str).to_numpy(),
        "attr_race": np.nan,
    })
    frame = pd.concat([frame, x.reset_index(drop=True)], axis=1)
    flow.append({"step": "excluded", "n": 0})
    flow.append({"step": "analyzed", "n": int(len(frame))})

    rule = ("by region: the 16 codes of regl sorted ascending, whole regions assigned to evaluation in that "
            f"order until the evaluation share first reached 40% (regions {test_regions[0]} to {test_regions[-1]}, "
            f"share {np.mean(split == 'test'):.4f}); outcomes not read")
    util.write_task(
        TASK, frame, {"base": base, "full": full}, list(orders), orders, flow, [source],
        "y = 1 if day30 = 1 (death within 30 days of randomization), else 0",
        rule,
        {
            "region_sizes": {str(k): int(v) for k, v in sizes.items()},
            "evaluation_regions": test_regions,
            "excluded_variables": EXCLUDED,
            "checks": checks,
            "notes": [
                "attr_race is missing for everyone: race is not recorded in this file.",
                "cluster = -1: no hospital identifier is recorded; grps (121 codes nested in regl) was not used.",
                "Binary predictors are 0/1 floats and are not listed as categorical.",
                "Pulse and systolic pressure recorded as 0 were kept as recorded.",
                "Variable labels were read from the R attributes inside gusto.rda; the description page "
                "https://hbiostat.org/data/repo/gusto.html returned an error on 24 December 2026.",
            ],
        },
    )


if __name__ == "__main__":
    main()
