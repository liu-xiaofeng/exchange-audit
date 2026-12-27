"""Shared helpers of the task builders.

The task files are described in docs/data.md.
Nothing in this module prints or returns individual records. The random split reads
the outcome only to stratify; the ordered-region split never reads the outcome.
No prediction model is fitted here.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from study.paths import DATA, TASKS

CACHE = DATA / "cache"
SEED = 37
TEST_SHARE = 0.40
FIXED = ["y", "split", "group", "cluster", "attr_age", "attr_sex", "attr_race"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str | None, dest: Path, expected: str | None = None) -> dict:
    """Download `url` to `dest` if absent, verify and return the source record."""
    dest = Path(dest)
    if not dest.exists():
        if url is None:
            raise FileNotFoundError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        subprocess.run(["wget", "-q", "--timeout=120", "--tries=3", "-O", str(part), url], check=True)
        part.rename(dest)
    found = sha256(dest)
    if expected is not None and found != expected:
        raise ValueError(f"{dest.name}: SHA-256 {found} differs from the recorded {expected}")
    return {
        "file": str(dest.relative_to(DATA)),
        "url": url,
        "sha256": found,
        "bytes": dest.stat().st_size,
        "sha256_matches_recorded": expected is not None,
    }


def only(folder: Path, pattern: str) -> Path:
    """The single file that fits a pattern. The names of controlled downloads end in the date of the download."""
    found = sorted(Path(folder).glob(pattern))
    if len(found) != 1:
        raise FileNotFoundError(f"expected 1 file {pattern} in {folder}, found {len(found)}")
    return found[0]


def steps(flow: dict) -> list:
    """The participant flow in the form that write_task takes."""
    return [{"step": k, "n": v} for k, v in flow.items()]


def random_split(y, seed: int = SEED, share: float = TEST_SHARE) -> np.ndarray:
    """60/40 participant split stratified by outcome.

    One numpy default_rng(seed) stream; classes are visited in the order 0 then 1;
    within a class the row positions are permuted and the first round(share * n)
    go to the evaluation sample.
    """
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    split = np.full(len(y), "dev", dtype=object)
    for value in (0, 1):
        rows = rng.permutation(np.flatnonzero(y == value))
        split[rows[: int(round(share * len(rows)))]] = "test"
    return split


def unzip(archive: Path, folder: Path) -> Path:
    """The only member of a zip archive, extracted once."""
    with zipfile.ZipFile(archive) as bundle:
        (member,) = bundle.namelist()
        target = Path(folder) / member
        if not target.exists():
            bundle.extract(member, folder)
    return target


RANDOM_RULE = (
    "random: 60% development / 40% evaluation by participant, stratified by outcome, "
    "numpy default_rng(37); classes visited 0 then 1, positions permuted within class, "
    "first round(0.4 n) of each class to evaluation"
)


def ordered_region_split(region, share: float = TEST_SHARE):
    """Whole regions go to evaluation in ascending label order until the share is reached.

    Returns the split labels and the list of evaluation regions. Outcomes are not an argument.
    """
    region = np.asarray(region)
    levels = np.unique(region)
    chosen, count = [], 0
    for level in levels:
        chosen.append(level)
        count += int((region == level).sum())
        if count / len(region) >= share:
            break
    split = np.where(np.isin(region, chosen), "test", "dev").astype(object)
    return split, [x.item() if hasattr(x, "item") else x for x in chosen]


def codes(values, order, missing=()):
    """Integer codes (floats, NaN for missing) following the explicit `order` of labels."""
    values = pd.Series(values).astype(object)
    table = {label: float(k) for k, label in enumerate(order)}
    known = set(order) | set(missing)
    extra = sorted(set(values.dropna().unique()) - known, key=str)
    if extra:
        raise ValueError(f"unexpected levels: {extra[:10]}")
    return values.map(table).astype(float).to_numpy()


def pool_rare(labels, minimum: int, other: str = "other"):
    """Pool levels held by fewer than `minimum` people into one level. Outcome-blind."""
    labels = pd.Series(labels).astype(object)
    size = labels.value_counts()
    rare = set(size.index[size < minimum])
    return labels.where(~labels.isin(rare), other).where(labels.notna(), None), sorted(rare, key=str)


def write_task(task, frame, feature_sets, categorical, categories, flow, sources, outcome,
               split_rule, extra=None):
    """Validate against the contract and write <task>.pkl and <task>.json."""
    frame = frame.reset_index(drop=True)
    names = list(feature_sets)
    largest = feature_sets[names[-1]]
    for small, large in zip(names[:-1], names[1:]):
        if feature_sets[large][: len(feature_sets[small])] != feature_sets[small]:
            raise ValueError("feature sets are not nested in order")
    predictors = [c for c in frame.columns if c.startswith("x_")]
    if set(predictors) != set(largest) or len(set(largest)) != len(largest):
        raise ValueError("predictor columns and the largest feature set differ")
    # columns that begin with aux_ serve one later analysis and are never predictors
    aux = [c for c in frame.columns if c.startswith("aux_")]
    if [c for c in frame.columns if not c.startswith(("x_", "aux_"))] != FIXED:
        raise ValueError("fixed columns differ from the contract")
    frame = frame[FIXED + aux + largest].copy()
    frame["y"] = frame["y"].astype("int8")
    frame["group"] = frame["group"].astype("int32")
    frame["cluster"] = frame["cluster"].astype("int64")
    frame["attr_age"] = frame["attr_age"].astype(float)
    if not set(frame["y"].unique()) <= {0, 1}:
        raise ValueError("outcome is not 0/1")
    if not set(frame["split"].unique()) == {"dev", "test"}:
        raise ValueError("split labels")
    dev = frame["split"].eq("dev").to_numpy()
    for column in largest:
        frame[column] = frame[column].astype("float64")
        values = frame[column].to_numpy()
        if np.isinf(values).any():
            raise ValueError(f"{column}: infinite value")
        if np.isnan(values[dev]).all() or np.nanmin(values[dev]) == np.nanmax(values[dev]):
            raise ValueError(f"{column}: constant or empty in the development rows")
    if not set(categorical) <= set(largest) or set(categorical) != set(categories):
        raise ValueError("categorical list")
    for column in categorical:
        values = frame[column].dropna().to_numpy()
        if (values != np.round(values)).any() or values.min() < 0 or values.max() >= len(categories[column]):
            raise ValueError(f"{column}: codes outside the listed categories")

    def count(mask):
        part = frame.loc[mask]
        return {"n": int(len(part)), "cases": int(part["y"].sum())}

    # flow is an ordered mapping from step to count, and "split" states the rule.
    flow = {item["step"]: int(item["n"]) for item in flow}
    record = {
        "task": task,
        "outcome": outcome,
        "split": split_rule,
        "counts": {"all": count(slice(None)), "dev": count(dev), "test": count(~dev)},
        "feature_sets": {name: list(feature_sets[name]) for name in names},
        "categorical": list(categorical),
        "categories": {c: {str(k): str(v) for k, v in enumerate(categories[c])} for c in categorical},
        "flow": flow,
        "sources": sources,
        "groups": int(frame["group"].nunique()),
        "clusters": int(frame.loc[frame["cluster"] >= 0, "cluster"].nunique()),
        "columns": {"fixed": FIXED, "predictor_prefix": "x_",
                    "predictors": "float64, NaN = missing; names in feature_sets are column names",
                    "attr_sex": "string label or missing", "attr_race": "string label or missing"},
        "pandas": pd.__version__,
    }
    record.update(extra or {})
    TASKS.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(TASKS / f"{task}.pkl")
    with open(TASKS / f"{task}.json", "w") as stream:
        json.dump(record, stream, indent=1)
        stream.write("\n")
    summary = {k: record[k] for k in ("task", "counts", "groups", "clusters")}
    summary["predictors"] = {name: len(feature_sets[name]) for name in names}
    summary["flow"] = flow
    print(json.dumps(summary, indent=1))
    return record
