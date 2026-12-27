"""Audit the replacement of a model at a fixed capacity. Only aggregate quantities are printed.

Two lists (columns reference, new) give the exchange. Four lists per split (reference_1, new_1, reference_2, new_2) also
show which moves recur. The outcome column may be left out; places are then counted without cases. A blank outcome means that
it is not recorded: the person still competes for a place, and the places such people gain or lose are reported separately."""
import argparse
import csv
import json
import warnings
from collections import defaultdict
from decimal import Decimal
from math import fsum, isclose, isfinite

SCORES = ("reference_1", "new_1", "reference_2", "new_2")
PAIR = ("reference", "new")
KEYS = ("candidate", "stratum")
# Cases on several lists at once: the name of each count and the lists that it refers to, in the order of SCORES.
JOINT = {"cases_on_both_reference": (0, 2), "cases_on_both_new": (1, 3),
         "cases_on_both_new_and_reference_1": (0, 1, 3), "cases_on_both_new_and_reference_2": (1, 2, 3),
         "cases_on_both_reference_and_new_1": (0, 1, 2), "cases_on_both_reference_and_new_2": (0, 2, 3),
         "cases_on_all_four": (0, 1, 2, 3)}
CHANGES = ("gain", "no_change", "loss")


def read_split(path):
    """Align candidates by a local key. Require exactly one record per candidate.

    Returns the records as (stratum, outcome, *scores) and the names of the score columns. The outcome is None when it is not
    recorded or when the file has no outcome column."""
    data = {}
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        names = sorted(rows.fieldnames or [])
        layouts = {tuple(sorted(KEYS + extra + scores)): (KEYS + extra + scores, scores)
                   for extra in (("outcome",), ()) for scores in (SCORES, PAIR)}
        if tuple(names) not in layouts:
            raise ValueError("Expected columns candidate, stratum, outcome (optional) and either "
                             + ", ".join(SCORES) + " or " + ", ".join(PAIR))
        fields, columns = layouts[tuple(names)]
        for row in rows:
            if None in row or any(row[k] is None or not (row[k].strip() or k == "outcome") for k in fields):
                raise ValueError(f"Missing or extra fields on line {rows.line_num}")
            key = row["candidate"].strip()
            outcome = row["outcome"].strip() if "outcome" in fields else ""
            if key in data or outcome not in ("0", "1", ""):
                raise ValueError(f"Duplicate candidate or invalid outcome on line {rows.line_num}")
            try:
                scores = tuple(float(row[k]) for k in columns)
            except ValueError:
                scores = ()
            if not scores or not all(map(isfinite, scores)):
                raise ValueError(f"Invalid score on line {rows.line_num}")
            data[key] = (row["stratum"].strip(), int(outcome) if outcome else None, *scores)
    if not data:
        raise ValueError("No candidates")
    if columns == SCORES and all(v[2] == v[4] for v in data.values()):
        raise ValueError("reference_1 and reference_2 are identical. With 1 fixed list for the current model nobody can move in "
                         "opposite ways, so recurrence cannot be judged. Develop the current model on each half, or give 1 pair "
                         "of columns, reference and new, for the exchange alone")
    return data, columns


def columns_by_row(*columns):
    """Read every column in the order of its rows, as plain values.

    Columns of a table such as a pandas DataFrame carry an index. They are refused when their indexes differ, because the first
    row of one column could then be another candidate than the first row of the next."""
    known = [c.index for c in columns if hasattr(getattr(c, "index", None), "equals")]
    if any(not known[0].equals(other) for other in known[1:]):
        raise ValueError("The columns have different indexes. Take them from 1 table, or sort them by candidate and reset the index")
    return [c.tolist() if hasattr(c, "tolist") else list(c) for c in columns]


def is_blank(value):
    """None, NaN and the missing value of pandas, which has no truth value."""
    try:
        return value is None or bool(value != value)
    except TypeError:
        return True


def quota_size(capacity, n):
    # Avoid a spurious exchange when, for example, 0.14 * 100 rounds above 14.
    return float(Decimal(str(capacity)) * n)


def check_capacity(capacity):
    if not 0 < float(capacity) <= 1:
        raise ValueError("Capacity must be in (0, 1]")


def invitations(scores, strata, capacity):
    """Share each stratum's remaining quota equally within a boundary tie."""
    check_capacity(capacity)
    scores, strata = columns_by_row(scores, strata)
    if not scores or len(scores) != len(strata):
        raise ValueError("Expected 1 score and 1 stratum per candidate")
    if any(map(is_blank, scores)) or not all(map(isfinite, scores)):                  # a missing score has no rank, and the order of the rows would decide
        raise ValueError("Scores must be finite numbers")
    if any(is_blank(g) or (isinstance(g, str) and not g.strip()) for g in strata):    # these people would otherwise form a stratum of their own
        raise ValueError("Every candidate needs a stratum")
    groups = defaultdict(list)
    for i, group in enumerate(strata):
        groups[group].append(i)
    result = [0.0] * len(scores)
    for group in groups.values():
        order = sorted(group, key=scores.__getitem__, reverse=True)
        quota = quota_size(capacity, len(order))
        start = 0
        while start < quota:
            end = start + 1
            while end < len(order) and scores[order[start]] == scores[order[end]]:
                end += 1
            weight = min(1.0, (quota - start) / (end - start))
            for i in order[start:end]:
                result[i] = weight
            start = end
    return result


def check(x, y):
    if not isclose(x, y, abs_tol=1e-9, rel_tol=1e-10):
        raise ArithmeticError("Exchange identity failed")


def percent(amount, total):
    return 100 * amount / total if total else None


def distance(x, y):
    return fsum(abs(u - v) for u, v in zip(x, y)) / 2


def exchange(a, b, outcomes, places):
    moved = distance(a, b)
    check(moved, fsum(max(v - u, 0) for u, v in zip(a, b)))
    gained = fsum(max(v - u, 0) for u, v, y in zip(a, b, outcomes) if y)
    lost = fsum(max(u - v, 0) for u, v, y in zip(a, b, outcomes) if y)
    net = gained - lost
    before, after = (fsum(u for u, y in zip(x, outcomes) if y) for x in (a, b))
    check(after - before, net)
    out = dict(moved=moved, moved_pct=percent(moved, places),
               cases_gained=gained, cases_lost=lost, net_cases=net,
               net_per_100_moved=percent(net, moved),
               cases_on_reference=before, cases_on_new=after, cases_lost_pct=percent(lost, before))
    if None in outcomes:
        out["unrecorded_gained"] = fsum(max(v - u, 0) for u, v, y in zip(a, b, outcomes) if y is None)
        out["unrecorded_lost"] = fsum(max(u - v, 0) for u, v, y in zip(a, b, outcomes) if y is None)
    return out


def overlap(x, y, u, v):
    """Length common to two directed increases. A reversed interval is empty."""
    return max(0.0, min(y, v) - max(x, u))


def compare(outcomes, strata, scores, capacity):
    """The exchange on each half and what recurs, from 4 lists of scores for the same candidates.

    Outcomes, strata and scores are read row by row. An outcome of None or NaN is not recorded. When no outcome is recorded, all
    numbers of cases are left out. A warning is given when 1 of the models has the same list on both halves."""
    halves, counts = compare_lists(outcomes, strata, scores, capacity)
    for note in notes([counts]):
        warnings.warn(note, stacklevel=2)
    return (halves, counts) if any(not is_blank(y) for y in columns_by_row(outcomes)[0]) else (without_cases(halves), without_cases(counts))


def read_lists(outcomes, strata, scores, capacity):
    """The checked outcomes, the chance of each person to have a place on each of the 4 lists, and the number of places."""
    if len(scores) != 4:
        raise ValueError("Expected 4 lists of scores")
    outcomes, strata, *scores = columns_by_row(outcomes, strata, *scores)
    outcomes = [None if is_blank(y) else y for y in outcomes]
    if len(outcomes) != len(strata) or any(y not in (0, 1, None) for y in outcomes):
        raise ValueError("Expected 1 outcome per candidate: 0, 1 or None when it is not recorded")
    places = quota_size(capacity, len(outcomes))
    lists = [invitations(s, strata, capacity) for s in scores]
    for invitation in lists:
        check(fsum(invitation), places)
    return outcomes, lists, places


def compare_lists(outcomes, strata, scores, capacity):
    """The calculation behind compare, without its warning."""
    outcomes, lists, places = read_lists(outcomes, strata, scores, capacity)
    a, b, c, d = lists
    halves = [exchange(a, b, outcomes, places), exchange(c, d, outcomes, places)]
    up = [overlap(x, y, u, v) for x, y, u, v in zip(a, b, c, d)]
    down = [overlap(y, x, v, u) for x, y, u, v in zip(a, b, c, d)]
    same = (fsum(up) + fsum(down)) / 2
    opposite = fsum(overlap(x, y, v, u) + overlap(y, x, u, v)
                    for x, y, u, v in zip(a, b, c, d)) / 2
    cross = (distance(b, c) + distance(d, a) - distance(a, c) - distance(b, d)) / 2
    check(same - opposite, cross)
    # Equal to same - opposite for whole places. With fractional places it compares the mean chance of each person only.
    product = fsum((y - x) * (v - u) for x, y, u, v in zip(a, b, c, d)) / 2
    gains = fsum(w for w, y in zip(up, outcomes) if y)
    losses = fsum(w for w, y in zip(down, outcomes) if y)
    counts = dict(mean_moved=(halves[0]["moved"] + halves[1]["moved"]) / 2,
                  redeveloped_reference=distance(a, c), redeveloped_new=distance(b, d),
                  same=same, opposite=opposite, distance_contrast=cross, product_contrast=product,
                  recurring_gain_weight=fsum(up), recurring_loss_weight=fsum(down),
                  recurring_cases_gained=gains, recurring_cases_lost=losses,
                  recurring_net_contribution=gains - losses)
    joint = {name: fsum(min(lists[k][i] for k in on) for i, y in enumerate(outcomes) if y) for name, on in JOINT.items()}
    for key, value in recurring_cases(joint).items():
        check(value, counts[key])
    counts.update(joint)
    if None in outcomes:
        counts["recurring_unrecorded_gained"] = fsum(w for w, y in zip(up, outcomes) if y is None)
        counts["recurring_unrecorded_lost"] = fsum(w for w, y in zip(down, outcomes) if y is None)
    return halves, counts


def recurring_cases(counts):
    """The cases among the people who gain, or lose, a place on both halves, from numbers of cases on several lists.

    counts holds the numbers named in JOINT, as they stand in the output of compare, summarize and the command. The first 6 give
    the net number of cases. With the seventh, the cases on all 4 lists, the cases gained and the cases lost follow as well."""
    missing = [k for k in JOINT if k not in counts and k != "cases_on_all_four"]
    if missing:
        raise ValueError("Missing: " + ", ".join(missing))
    gained, lost = (counts[f"cases_on_both_{x}"] - counts[f"cases_on_both_{x}_and_{y}_1"] - counts[f"cases_on_both_{x}_and_{y}_2"]
                    for x, y in (("new", "reference"), ("reference", "new")))
    if "cases_on_all_four" not in counts:
        return dict(recurring_net_contribution=gained - lost)
    gained, lost = gained + counts["cases_on_all_four"], lost + counts["cases_on_all_four"]
    if min(gained, lost) < -1e-6:
        raise ValueError("These numbers of cases contradict each other")
    return dict(recurring_cases_gained=gained, recurring_cases_lost=lost, recurring_net_contribution=gained - lost)


def cells(a, b, c, d):
    """The 9 cells of changes_table for 1 person, whose chance of a place goes from a to b on the first half and from c to d on the second.

    Someone with the chances p and q of a place on 2 lists is on both with the chance min(p, q). The cells add up to 1."""
    first, second = dict(gain=max(b - a, 0.0), loss=max(a - b, 0.0)), dict(gain=max(d - c, 0.0), loss=max(c - d, 0.0))
    part = {("gain", "gain"): overlap(a, b, c, d), ("gain", "loss"): overlap(a, b, d, c),
            ("loss", "gain"): overlap(b, a, c, d), ("loss", "loss"): overlap(b, a, d, c)}
    for k in ("gain", "loss"):
        part[k, "no_change"] = max(0.0, first[k] - part[k, "gain"] - part[k, "loss"])
        part["no_change", k] = max(0.0, second[k] - part["gain", k] - part["loss", k])
    part["no_change", "no_change"] = max(0.0, 1 - fsum(part.values()))
    return part


def changes_table(outcomes, strata, scores, capacity):
    """How many people gain a place, stay as they are or lose a place on the first half, by what happens to them on the second.

    Read table["cases"]["gain"]["loss"] as the cases who gain a place on the first half and lose it on the second. There is one table
    for cases, one for others and, if needed, one for people without a recorded outcome. Without any outcome there is only "all"."""
    outcomes, lists, _ = read_lists(outcomes, strata, scores, capacity)
    groups = dict(cases=lambda y: y == 1, others=lambda y: y == 0)
    if all(y is None for y in outcomes):
        groups = dict(all=lambda y: True)
    elif None in outcomes:
        groups["not_recorded"] = lambda y: y is None
    people, out = [cells(*chances) for chances in zip(*lists)], {}
    for name, inside in groups.items():
        members = [p for p, y in zip(people, outcomes) if inside(y)]
        out[name] = {i: {j: fsum(p[i, j] for p in members) for j in CHANGES} for i in CHANGES}
    return out


def mean_table(tables):
    """The mean of the tables of several splits, cell by cell."""
    return {g: {i: {j: fsum(t[g][i][j] for t in tables) / len(tables) for j in CHANGES} for i in CHANGES} for g in tables[0]}


def summarize(counts):
    """Means over the splits, and the 2 shares as ratios of sums."""
    if not counts or any(set(s) != set(counts[0]) for s in counts):
        raise ValueError("Expected the counts of 1 or more splits with the same outcomes")
    # Sum first. A split with more exchange contributes more to both percentages.
    totals = {k: fsum(s[k] for s in counts) for k in counts[0]}
    means = {k: value / len(counts) for k, value in totals.items()}
    for key in ("same", "opposite"):
        means[key + "_pct_of_moved"] = percent(totals[key], totals["mean_moved"])
    return means


def notes(counts):
    """Say where one of the 2 models gives the same list on both halves. The scores may still differ, so this is checked on the lists."""
    out = []
    for key, name in (("redeveloped_reference", "current"), ("redeveloped_new", "new")):
        same = [str(i + 1) for i, s in enumerate(counts) if s["mean_moved"] and not s[key]]
        if same:
            out.append(f"The {name} model gives the same list on both halves in split {', '.join(same)}. No place can then move in opposite "
                       "ways, so a share of 0 moves that reverse is no evidence of a preference. Check that this model was developed on each half")
    return out


def without_cases(result):
    """Drop every quantity that needs the outcome."""
    if isinstance(result, dict):
        return {k: without_cases(v) for k, v in result.items() if "case" not in k and not k.startswith(("net_per", "recurring_net"))}
    return [without_cases(v) for v in result] if isinstance(result, list) else result


def recorded(outcomes):
    """Whether any outcome is recorded, the outcomes to use, and how many people have none."""
    known = any(y is not None for y in outcomes)
    return known, (list(outcomes) if known else [0] * len(outcomes)), outcomes.count(None) if known else 0


def audit_pair(data, capacity):
    """The exchange between 2 fixed lists."""
    strata, outcomes, old, new = zip(*data.values())
    known, y, missing = recorded(outcomes)
    places = quota_size(capacity, len(y))
    a, b = (invitations(s, strata, capacity) for s in (old, new))
    out = dict(candidates=len(y), cases=y.count(1), **({"outcome_not_recorded": missing} if missing else {}),
               capacity=capacity, places=places, exchange=exchange(a, b, y, places))
    return out if known else without_cases(out)


def audit(paths, capacity, table=False):
    """The report of the command, as a dictionary. With table, it also holds changes_table for every split and its mean."""
    check_capacity(capacity)
    paths = list(paths)
    if len(paths) == 1:
        data, columns = read_split(paths[0])
        if columns == PAIR:
            if table:
                raise ValueError("The table of changes needs 4 lists")
            return audit_pair(data, capacity)
    cohort = None
    splits, counts, tables = [], [], []
    for path in paths:
        data, columns = read_split(path)
        if columns != SCORES:
            raise ValueError("A comparison of 2 lists takes 1 file")
        current = {k: row[:2] for k, row in data.items()}
        if cohort is None:
            cohort = current
        elif current != cohort:
            raise ValueError("Candidates, strata and outcomes must match across splits")
        strata, given, *scores = zip(*(data[k] for k in cohort))
        known, outcomes, missing = recorded(given)
        halves, result = compare_lists(outcomes, strata, scores, capacity)
        splits.append(dict(halves=halves, **summarize([result])))
        counts.append(result)
        if table:
            tables.append(changes_table(given, strata, scores, capacity))
            splits[-1]["table"] = tables[-1]
    if not cohort:
        raise ValueError("Provide at least one split")
    out = dict(candidates=len(cohort), cases=outcomes.count(1), **({"outcome_not_recorded": missing} if missing else {}),
               capacity=capacity, places=quota_size(capacity, len(cohort)), splits=splits, summary=summarize(counts))
    if table:
        out["summary"]["table"] = mean_table(tables)
    if notes(counts):
        out["notes"] = notes(counts)
    return out if known else without_cases(out)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="exchange-audit", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="One CSV per split, or 1 CSV with 2 lists")
    parser.add_argument("--capacity", type=float, required=True, help="Fraction selected per stratum")
    parser.add_argument("--table", action="store_true", help="With 4 lists, also count people by their change on the first and on the second half")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(audit(args.files, args.capacity, args.table), indent=2, allow_nan=False))
    except (ValueError, OSError, csv.Error, ArithmeticError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
