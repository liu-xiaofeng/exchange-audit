"""The stand-alone tool, on the 3 invented examples and on edge cases."""
import csv
import random
import tempfile
import unittest
import warnings
from pathlib import Path

from exchange_audit import audit, changes_table, compare, invitations, recurring_cases, summarize

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
SAME, DIFFERENT, OPPOSITE = (EXAMPLES / f"{name}.csv" for name in ("same", "different", "opposite"))


class AuditTests(unittest.TestCase):
    def test_three_situations_with_the_same_counts(self):
        report = audit([SAME, DIFFERENT, OPPOSITE], 0.4)
        self.assertEqual(report["places"], 2)
        for split, same, opposite in zip(report["splits"], [100, 0, 0], [0, 0, 100]):
            for half in split["halves"]:
                for key in ("moved", "cases_gained", "cases_lost"):
                    self.assertEqual(half[key], 1)
                self.assertEqual(half["net_cases"], 0)
            self.assertEqual((split["redeveloped_reference"], split["redeveloped_new"]), (1, 1))
            self.assertEqual((split["same_pct_of_moved"], split["opposite_pct_of_moved"]), (same, opposite))
            self.assertEqual(split["distance_contrast"], (same - opposite) / 100)
            self.assertEqual(split["product_contrast"], split["distance_contrast"])

    def test_cases_on_the_current_list_who_lose_their_place(self):
        # The current model invites A and B, then B and D; the new one A and C, then C and D. All but A are cases.
        first, second = audit([SAME], .4)["splits"][0]["halves"]
        self.assertEqual((first["cases_on_reference"], first["cases_on_new"], first["cases_lost_pct"]), (1, 1, 100))
        self.assertEqual((second["cases_on_reference"], second["cases_on_new"], second["cases_lost_pct"]), (2, 2, 50))

    def random_lists(self, seed, n=60, missing=0.0):
        """Scores with many ties, 3 strata and a capacity that gives fractional places."""
        r = random.Random(seed)
        y = [None if r.random() < missing else int(r.random() < .3) for _ in range(n)]
        base = [r.gauss(0, 1) for _ in range(n)]
        return y, [r.randrange(3) for _ in range(n)], [[round(2 * (b + r.gauss(0, .8))) for b in base] for _ in range(4)]

    def test_seven_counts_give_the_recurring_cases(self):
        results = []
        for seed in range(20):
            _, counts = compare(*self.random_lists(seed, missing=.2 * (seed % 2)), .23)
            joint = {k: v for k, v in counts.items() if k.startswith("cases_on_")}
            self.assertEqual(len(joint), 7)
            for key, value in recurring_cases(joint).items():
                self.assertAlmostEqual(value, counts[key], places=9)
            del joint["cases_on_all_four"]                                          # 6 of them give the net number alone
            (item,) = recurring_cases(joint).items()
            self.assertEqual(item[0], "recurring_net_contribution")
            self.assertAlmostEqual(item[1], counts[item[0]], places=9)
            results.append(counts)
        same = [c for c in results if "recurring_unrecorded_gained" not in c]
        mean = summarize(same)
        self.assertAlmostEqual(recurring_cases(mean)["recurring_cases_lost"], mean["recurring_cases_lost"], places=9)
        with self.assertRaisesRegex(ValueError, "cases_on_both_new_and_reference_2"):
            recurring_cases({k: v for k, v in same[0].items() if k != "cases_on_both_new_and_reference_2"})
        with self.assertRaisesRegex(ValueError, "contradict"):
            recurring_cases({**same[0], "cases_on_both_new": 0})

    def test_table_of_changes(self):
        cell = lambda table, *names: [table[g][i][j] for g, i, j in names]
        same, different, opposite = (audit([f], .4, table=True)["summary"]["table"] for f in (SAME, DIFFERENT, OPPOSITE))
        self.assertEqual(cell(same, ("cases", "gain", "gain"), ("cases", "loss", "loss"), ("cases", "no_change", "no_change"), ("others", "no_change", "no_change")), [1, 1, 2, 1])
        self.assertEqual(cell(different, ("cases", "gain", "gain"), ("cases", "loss", "loss"), ("cases", "gain", "no_change"), ("cases", "loss", "no_change")), [0, 0, 1, 1])
        self.assertEqual(cell(opposite, ("cases", "gain", "loss"), ("cases", "loss", "gain")), [1, 1])
        self.assertNotIn("table", audit([SAME], .4)["summary"])
        columns = {k: k for k in ("candidate", "stratum", "reference_1", "new_1", "reference_2", "new_2")}
        r = audit([self.write(columns)], .4, table=True)["splits"][0]["table"]
        self.assertEqual((list(r), r["all"]["gain"]["gain"], r["all"]["no_change"]["no_change"]), (["all"], 1, 3))
        with self.assertRaisesRegex(ValueError, "4 lists"):
            audit([self.write({"candidate": "candidate", "stratum": "stratum", "reference": "reference_1", "new": "new_1"})], .4, table=True)

    def test_table_of_changes_with_shared_places(self):
        changes = ("gain", "no_change", "loss")
        for seed in range(6):
            y, strata, scores = self.random_lists(seed, missing=.2)
            halves, counts = compare(y, strata, scores, .23)
            table = changes_table(y, strata, scores, .23)
            self.assertEqual(list(table), ["cases", "others", "not_recorded"])
            total = lambda i, j, groups=tuple(table): sum(table[g][i][j] for g in groups)
            self.assertAlmostEqual(sum(total(i, j) for i in changes for j in changes), len(y))
            for i in ("gain", "loss"):
                self.assertAlmostEqual(sum(total(i, j) for j in changes), halves[0]["moved"])
                self.assertAlmostEqual(sum(total(j, i) for j in changes), halves[1]["moved"])
            self.assertAlmostEqual((total("gain", "gain") + total("loss", "loss")) / 2, counts["same"])
            self.assertAlmostEqual((total("gain", "loss") + total("loss", "gain")) / 2, counts["opposite"])
            self.assertAlmostEqual(table["cases"]["gain"]["gain"], counts["recurring_cases_gained"])
            self.assertAlmostEqual(table["not_recorded"]["loss"]["loss"], counts["recurring_unrecorded_lost"])
            # 2,000 equally likely draws: someone with the chance p of a place has it in the first 2,000 p of them, on every list
            lists = [[round(2000 * v) for v in invitations(s, strata, .23)] for s in scores]
            step = lambda before, after, u: "gain" if before <= u < after else "loss" if after <= u < before else "no_change"
            drawn = {(i, j): 0 for i in changes for j in changes}
            for person, outcome in zip(zip(*lists), y):
                for u in range(2000 if outcome == 1 else 0):
                    drawn[step(person[0], person[1], u), step(person[2], person[3], u)] += 1 / 2000
            for (i, j), value in drawn.items():
                self.assertAlmostEqual(table["cases"][i][j], value, delta=.02)

    def test_ties_with_equal_chances(self):
        # One place, two people. The current model ties them, the new one picks either. Both have the same chance on average.
        tie, one, two = [1, 1], [2, 1], [1, 2]
        with self.assertWarns(UserWarning):
            counts = [compare([0, 0], [0, 0], [tie, x, tie, y], .5)[1] for x in (one, two) for y in (one, two)]
        self.assertAlmostEqual(sum(c["product_contrast"] for c in counts) / 4, 0)
        self.assertAlmostEqual(sum(c["distance_contrast"] for c in counts) / 4, .25)

    def test_fractional_quota_and_boundary_ties(self):
        # The second stratum has much higher scores but receives its own quota.
        old, new = [3, 1, 1, 10, 10], [1, 3, 1, 10, 10]
        strata = [0, 0, 0, 1, 1]
        self.assertEqual(invitations(old, strata, 0.5), [1, .25, .25, .5, .5])
        with self.assertWarns(UserWarning):
            halves, counts = compare([1, 0, 1, 0, 1], strata, [old, new, old, new], .5)
        self.assertEqual(halves[0]["net_cases"], -.75)
        self.assertEqual(halves[0]["moved_pct"], 30)
        self.assertEqual(counts["same"], .75)
        self.assertEqual(counts["recurring_net_contribution"], -.75)

    def test_unbalanced_recurring_weights(self):
        # AB to BC and AB to BD. Only A leaves twice.
        ab, bc, bd = [4, 3, 2, 1], [2, 4, 3, 1], [2, 4, 1, 3]
        with self.assertWarns(UserWarning):
            _, s = compare([1, 0, 1, 1], [0]*4, [ab, bc, ab, bd], .5)
        self.assertEqual((s["recurring_gain_weight"], s["recurring_loss_weight"]), (0, 1))
        self.assertEqual(s["recurring_net_contribution"], -1)
        self.assertEqual(s["same"], .5)

    def test_exchange_weighted_percentages(self):
        ab, bc, cd = [4, 3, 2, 1], [2, 4, 3, 1], [2, 1, 4, 3]
        with self.assertWarns(UserWarning):
            _, one = compare([1, 0, 1, 0], [0]*4, [ab, bc, ab, bc], .5)
        _, two = compare([1, 0, 1, 0], [0]*4, [ab, cd, cd, ab], .5)
        s = summarize([one, two])
        self.assertAlmostEqual(s["same_pct_of_moved"], 100/3)
        self.assertAlmostEqual(s["opposite_pct_of_moved"], 200/3)

    def test_no_moves(self):
        r = audit([SAME], 1)
        self.assertIsNone(r["summary"]["same_pct_of_moved"])
        self.assertIsNone(r["splits"][0]["halves"][0]["net_per_100_moved"])

    def test_exact_integer_quota(self):
        old = list(range(100))
        new = old.copy()
        new[84], new[85] = old[85], old[84]
        halves, _ = compare([0]*100, [0]*100, [old, new, old, new], .14)
        self.assertEqual(halves[0]["moved"], 0)

    def test_invalid_capacity(self):
        for value in [0, 1.01, float("nan")]:
            with self.assertRaises(ValueError):
                audit([SAME], value)

    def test_invalid_input_from_python(self):
        y, strata, scores = [0, 1, 0], [0]*3, [[1, 2, 3]]*4
        nan = [float("nan"), 2, 3]
        for bad in ((y, strata, [nan, *scores[1:]], .5), (y, strata, [*scores[:3], [1, 2]], .5), (y, strata, scores[:3], .5),
                    ([0, 2, 0], strata, scores, .5), (y[:2], strata, scores, .5), (y, strata, scores, 0), (y, strata, scores, float("nan"))):
            with self.assertRaises(ValueError):
                compare(*bad)
        for value in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                invitations([value, 2, 3], strata, .5)

    def write(self, columns):
        """A copy of same.csv with other columns; columns maps each new name to a column of the example."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "x.csv"
        with open(SAME, newline="") as src, open(path, "w", newline="") as out:
            rows = csv.writer(out)
            rows.writerow(columns)
            rows.writerows([r[c] for c in columns.values()] for r in csv.DictReader(src))
        return path

    def test_two_lists(self):
        pair = {"candidate": "candidate", "stratum": "stratum", "outcome": "outcome", "reference": "reference_1", "new": "new_1"}
        r = audit([self.write(pair)], .4)
        self.assertEqual((r["exchange"]["moved"], r["exchange"]["cases_gained"], r["exchange"]["cases_lost"]), (1, 1, 1))
        del pair["outcome"]
        r = audit([self.write(pair)], .4)
        self.assertEqual(r["exchange"], {"moved": 1, "moved_pct": 50})
        self.assertNotIn("cases", r)

    def test_four_lists_without_outcome(self):
        columns = {k: k for k in ("candidate", "stratum", "reference_1", "new_1", "reference_2", "new_2")}
        r = audit([self.write(columns)], .4)["summary"]
        self.assertEqual((r["same_pct_of_moved"], r["opposite_pct_of_moved"]), (100, 0))
        self.assertFalse([k for k in r if "case" in k or "net" in k])

    def test_people_without_a_recorded_outcome(self):
        # A and B leave twice, C and D come twice. The outcome of B and D is not recorded: they still hold their places.
        old, new = [4, 3, 2, 1], [2, 1, 4, 3]
        with self.assertWarns(UserWarning):
            halves, s = compare([1, None, 1, None], [0]*4, [old, new, old, new], .5)
        self.assertEqual((halves[0]["moved"], halves[0]["cases_gained"], halves[0]["cases_lost"], halves[0]["net_cases"]), (2, 1, 1, 0))
        self.assertEqual((halves[0]["unrecorded_gained"], halves[0]["unrecorded_lost"]), (1, 1))
        self.assertEqual((s["recurring_unrecorded_gained"], s["recurring_unrecorded_lost"]), (1, 1))
        self.assertEqual(s["recurring_net_contribution"], 0)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        four, two = Path(folder.name) / "four.csv", Path(folder.name) / "two.csv"
        rows = [("A", 1, 4, 2), ("B", "", 3, 1), ("C", 1, 2, 4), ("D", " ", 1, 3)]
        with open(four, "w", newline="") as out:
            csv.writer(out).writerows([["candidate", "stratum", "outcome", "reference_1", "new_1", "reference_2", "new_2"],
                                       *[[k, 0, y, a, b, 2 * a, b] for k, y, a, b in rows]])
        with open(two, "w", newline="") as out:
            csv.writer(out).writerows([["candidate", "stratum", "outcome", "reference", "new"], *[[k, 0, y, a, b] for k, y, a, b in rows]])
        r = audit([four], .5)
        self.assertEqual((r["candidates"], r["cases"], r["outcome_not_recorded"]), (4, 2, 2))
        self.assertEqual((r["summary"]["recurring_unrecorded_gained"], r["summary"]["recurring_unrecorded_lost"]), (1, 1))
        r = audit([two], .5)
        self.assertEqual((r["outcome_not_recorded"], r["exchange"]["unrecorded_gained"], r["exchange"]["unrecorded_lost"]), (2, 1, 1))
        # with complete outcomes the output does not mention them
        self.assertNotIn("outcome_not_recorded", audit([SAME], .4))
        self.assertNotIn("unrecorded_gained", audit([SAME], .4)["splits"][0]["halves"][0])

    def test_columns_of_a_table_are_read_row_by_row(self):
        class Index(list):
            equals = list.__eq__

        class Column:
            """Like a pandas Series: iterates in the order of its rows but looks items up by label."""
            def __init__(self, values, labels):
                self.values, self.index = values, Index(labels)

            def __iter__(self):
                return iter(self.values)

            def __len__(self):
                return len(self.values)

            def __getitem__(self, label):
                return self.values[self.index.index(label)]

        y, strata, labels = [1, 0, 1, float("nan"), 1], ["all"] * 5, [1, 0, 2, 3, 4]
        scores = [[4, 5, 3, 2, 1], [3, 5, 4, 2, 1], [5, 3, 2, 4, 1], [2, 3, 5, 4, 1]]
        expected = compare([1, 0, 1, None, 1], strata, scores, .4)
        self.assertIn("recurring_unrecorded_gained", expected[1])
        self.assertEqual(compare(y, strata, scores, .4), expected)                 # NaN is an outcome that is not recorded
        column = lambda values: Column(values, labels)
        self.assertEqual(compare(column(y), column(strata), [column(s) for s in scores], .4), expected)
        self.assertEqual(invitations(column(scores[1]), strata, .4), [0, 1, 1, 0, 0])
        with self.assertRaisesRegex(ValueError, "different indexes"):
            compare(column(y), column(strata), [Column(scores[0], range(5)), *map(column, scores[1:])], .4)
        with self.assertRaisesRegex(ValueError, "different indexes"):
            invitations(Column(scores[0], range(5)), column(strata), .4)

    def test_pandas_columns(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("pandas is not installed, and the tool does not need it")
        names = ["reference_1", "new_1", "reference_2", "new_2"]
        d = pd.DataFrame([[4, 3, 5, 2], [5, 5, 3, 3], [3, 4, 2, 5], [2, 2, 4, 4], [1, 1, 1, 1]], columns=names).assign(y=[1, 0, 1, None, 1], g="all")
        call = lambda t: compare(t.y, t.g, [t[k] for k in names], .4)
        expected = compare([1, 0, 1, None, 1], ["all"] * 5, [d[k].tolist() for k in names], .4)
        for order in ([0, 1, 2, 3, 4], [1, 0, 2, 3, 4], [4, 2, 0, 3, 1]):           # the order of the rows does not matter
            self.assertEqual(call(d.iloc[order]), expected)
        self.assertEqual(call(d.astype({"y": "Int64"})), expected)                 # pandas.NA
        with self.assertRaisesRegex(ValueError, "different indexes"):
            compare(d.y, d.g, [d[names[0]].sort_values(), *(d[k] for k in names[1:])], .4)

    def test_one_fixed_reference_is_refused(self):
        columns = {k: k for k in ("candidate", "stratum", "outcome", "reference_1", "new_1", "reference_2", "new_2")}
        with self.assertRaisesRegex(ValueError, "identical"):
            audit([self.write({**columns, "reference_2": "reference_1"})], .4)

    def test_note_when_the_lists_do_not_change(self):
        # The current model ranks A and B first on both halves, with other scores. The new one invites BC and BD.
        rows = [["candidate", "stratum", "outcome", "reference_1", "new_1", "reference_2", "new_2"],
                ["A", 0, 0, 4, 1, 8, 1], ["B", 0, 1, 3, 4, 6, 4], ["C", 0, 0, 2, 3, 4, 2], ["D", 0, 1, 1, 2, 2, 3]]
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "x.csv"
        with open(path, "w", newline="") as out:
            csv.writer(out).writerows(rows)
        r = audit([path], .5)
        self.assertEqual((r["summary"]["same_pct_of_moved"], r["summary"]["opposite_pct_of_moved"]), (50, 0))
        self.assertEqual(len(r["notes"]), 1)
        self.assertIn("current model gives the same list", r["notes"][0])
        self.assertNotIn("notes", audit([SAME, DIFFERENT, OPPOSITE], .4))
        self.assertNotIn("notes", audit([SAME], 1))

    def test_python_warns_about_a_fixed_list(self):
        # 5 people, 2 places. The current model invites A and B on both halves, the new model A and C, then A and D.
        ab, ac, ad = [5, 4, 3, 2, 1], [5, 3, 4, 2, 1], [5, 3, 2, 4, 1]
        with self.assertWarnsRegex(UserWarning, "same list on both halves"):
            _, counts = compare([0, 1, 1, 0, 1], ["x"] * 5, [ab, ac, ab, ad], 0.4)
        self.assertEqual((counts["same"], counts["opposite"]), (0.5, 0))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            compare([0, 1, 1, 0, 1], ["x"] * 5, [ab, ac, ac, ab], 0.4)

    def test_python_needs_a_stratum_for_everybody(self):
        for blank in (None, float("nan"), "", "  "):
            with self.assertRaisesRegex(ValueError, "stratum"):
                invitations([3, 2, 1], ["x", blank, "x"], 0.5)

    def test_python_leaves_out_cases_without_outcomes(self):
        ab, ac, bd, cd = [5, 4, 3, 2, 1], [5, 3, 4, 2, 1], [1, 5, 2, 4, 3], [1, 2, 5, 4, 3]
        halves, counts = compare([None, float("nan"), None, None, None], ["x"] * 5, [ab, ac, bd, cd], 0.4)
        self.assertFalse([k for part in (*halves, counts, summarize([counts])) for k in part if "case" in k or k.startswith(("net_per", "recurring_net"))])
        _, known = compare([0, 1, 1, 0, 1], ["x"] * 5, [ab, ac, bd, cd], 0.4)
        self.assertEqual((counts["same"], counts["opposite"]), (known["same"], known["opposite"]))
        self.assertIn("recurring_net_contribution", known)
        for wrong in ([], [counts, known], [known, counts]):
            with self.assertRaisesRegex(ValueError, "same outcomes"):
                summarize(wrong)


if __name__ == "__main__":
    unittest.main()
