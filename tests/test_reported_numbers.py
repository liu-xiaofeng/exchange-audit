"""The main numbers of the paper, recomputed from the released tables."""
import csv
import unittest
from math import comb
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parent.parent / "results"
NEW = ("boost", "resnet", "transformer", "tabicl")


def table(name, **match):
    with open(RESULTS / f"{name}.csv", newline="") as stream:
        return [r for r in csv.DictReader(stream) if all(r[k] in v if isinstance(v, tuple) else r[k] == v for k, v in match.items())]


class ReportedNumbers(unittest.TestCase):
    def test_tasks(self):
        rows = [r for r in table("tasks") if r["task"] != "nacc_faq"]         # the 2 NACC tasks share participants
        self.assertEqual(len(table("tasks")), 10)
        self.assertEqual(sum(int(r["test_n"]) for r in rows), 101_109)

    def test_many_places_for_few_cases(self):
        rows = table("replacement/primary", alpha="0.2", kind="algorithm", model_ref="logistic", model_new=NEW)
        self.assertEqual(len(rows), 40)
        self.assertEqual(round(median(float(r["moved_per_1000"]) for r in rows)), 221)
        self.assertEqual(round(median(float(r["net_per_1000"]) for r in rows), 1), 3.7)

    def test_limits_per_place_use_the_places_of_each_resample(self):
        rows = table("replacement/primary", alpha="0.2", kind="algorithm", model_ref="logistic", model_new=NEW)
        clusters = {"nacc_dem", "nacc_faq", "ideas_amyloid", "meps_admit"}       # the number of people varies between resamples
        differ = set()
        for r in rows:
            for end in ("_lo", "_hi"):
                rate, scaled = float(r["net_per_1000" + end]), 1000 * float(r["net" + end]) / float(r["places"])
                self.assertEqual(rate > 0, scaled > 0)
                if abs(rate - scaled) > 1e-6:
                    differ.add(r["task"])
        self.assertEqual(sum(float(r["net_per_1000_lo"]) > 0 for r in rows), 8)
        self.assertEqual(sum(float(r["net_per_1000_hi"]) < 0 for r in rows), 1)
        self.assertTrue(clusters <= differ and not differ & {"a4_amyloid", "habshd_amyloid", "support_mort", "gusto_mort", "diab_readmit"})

    def test_moves_recur(self):
        rows = table("recurrence/recurrence", alpha="0.2", reference="logistic", model=NEW)
        self.assertEqual(len(rows), 40)
        self.assertEqual(round(100 * median(float(r["same_share"]) for r in rows)), 24)
        self.assertEqual(round(100 * median(float(r["opposite_share"]) for r in rows)), 5)
        self.assertTrue(all(float(r["same_share"]) > float(r["opposite_share"]) for r in rows))

    def test_same_ai_in_two_tasks(self):
        for task, moved, same, net in (("nacc_dem", 26, 37, -0.1), ("meps_admit", 26, 62, 15.0)):
            (row,) = table("recurrence/recurrence", alpha="0.2", reference="logistic", model="tabicl", task=task)
            (ci,) = table("recurrence/intervals", model="tabicl", task=task)
            self.assertEqual((round(100 * float(row["change"])), round(100 * float(row["same_share"]))), (moved, same))
            brought = 1000 * (float(row["gain_recurring"]) - float(row["loss_recurring"])) / float(row["places"])
            self.assertAlmostEqual(brought, float(ci["net_per1000"]), places=6)
            self.assertEqual(round(brought, 1), net)

    def test_most_of_these_cases_are_childbirth(self):
        (r,) = table("meps/recurring_by_reason", rule="one list", reference="logistic", model="tabicl")
        (ci,) = table("recurrence/intervals", model="tabicl", task="meps_admit")
        self.assertEqual([round(float(r[k]), 1) for k in ("birth_net", "all_net")], [13.4, 15.0])
        for end in ("", "_lo", "_hi"):
            self.assertAlmostEqual(float(r["all_net" + end]), float(ci["net_per1000" + end]), places=6)
        self.assertAlmostEqual(float(r["birth_net"]) + float(r["target_net"]), float(r["all_net"]), places=6)

    def test_pairs_of_lists_leave_the_sign_open(self):
        rows = table("recurrence/pairs_of_lists")
        self.assertEqual(len(rows), 40)
        both = [float(r["low"]) < 0 < float(r["high"]) for r in rows]            # with the number of people with each pattern
        self.assertEqual(sum(both), 34)
        self.assertEqual(sum(float(r["low_free"]) < 0 < float(r["high_free"]) for r in rows), 40)      # from pairs alone
        clear = [r["interval_excludes_0"] == "1" for r in rows]
        self.assertEqual((sum(clear), sum(a and b for a, b in zip(clear, both))), (17, 15))
        for r in rows:
            (ci,) = table("recurrence/intervals", model=r["model"], task=r["task"])
            self.assertAlmostEqual(float(r["net"]), float(ci["net_per1000"]), places=6)
            self.assertTrue(float(r["low"]) - 1e-6 <= float(r["net"]) <= float(r["high"]) + 1e-6)
        for key, n in (("_free", 40), ("_free_sex", 36), ("_free_sex_age", 30), ("", 34), ("_sex", 33), ("_sex_age", 25)):       # tables also kept by sex or gender, and by third of age
            self.assertEqual(sum(int(r["both_signs" + key]) for r in rows), n)
        for key, n in (("_free", 381), ("_free_sex", 353), ("_free_sex_age", 294), ("", 326)):
            self.assertEqual(sum(int(r["splits_both_signs" + key]) for r in rows), n)

    def test_the_same_when_people_with_shared_places_can_change(self):
        rows, main = table("recurrence/pairs_with_shared_places"), {(r["task"], r["model"]): r for r in table("recurrence/pairs_of_lists")}
        self.assertEqual(len(rows), 40)
        for key, comparisons, splits in (("", 34, 326), ("_free", 40, 381)):
            self.assertEqual(sum(int(r["both_signs" + key]) for r in rows), comparisons)
            self.assertEqual(sum(int(r["splits_both_signs" + key]) for r in rows), splits)
            for r in rows:
                fixed = main[r["task"], r["model"]]
                self.assertTrue(float(r["low" + key]) <= float(fixed["low" + key]) + 1e-5 and float(r["high" + key]) >= float(fixed["high" + key]) - 1e-5)
                self.assertTrue(max(float(fixed["low" + key]) - float(r["low" + key]), float(r["high" + key]) - float(fixed["high" + key])) < 0.6)

    def test_more_moves_recur_in_every_source(self):
        splits = table("recurrence/single_splits", split="1", design="random halves")
        self.assertEqual(len(splits), 40)
        for model in NEW:
            signs = {r["task"]: float(r["same"]) > float(r["opposite"]) for r in splits if r["model"] == model}
            self.assertTrue(all(signs.values()) and len(signs) == 10)
        first = table("recurrence/sources", split="1")
        self.assertEqual([(r["sources"], r["positive"], round(1 / float(r["probability"]))) for r in first], [("9", "9", 512)] * 8)
        self.assertEqual(sum(float(r["same"]) > float(r["opposite"]) for r in table("recurrence/single_splits", design="random halves")), 396)

    def test_source_counts_follow_from_the_single_splits(self):
        """All 80 rows of the table of sources, recomputed from the 640 single splits."""
        units = {"nacc_dem", "nacc_faq", "ideas_amyloid", "gusto_mort", "nhanes_mort", "meps_admit"}
        single = table("recurrence/single_splits")
        tasks = {r["task"] for r in single}
        excess = {(r["design"], r["task"], r["model"], r["split"]): float(r["same"]) - float(r["opposite"]) for r in single}
        self.assertEqual((len(single), len(excess), len(tasks)), (640, 640, 10))
        self.assertTrue(all(abs(excess[r["design"], r["task"], r["model"], r["split"]] - float(r["difference"])) < 1e-12 for r in single))
        rows = table("recurrence/sources")
        self.assertEqual(len({(r["design"], r["model"], r["split"]) for r in rows}), 80)
        complete = {}
        for r in rows:
            separate = r["design"] == "separate units"
            up = {t: excess["separate units" if separate and t in units else "random halves", t, r["model"], r["split"]] > 0 for t in tasks}
            self.assertEqual(int(r["functional_outcome_positive"]), int(up.pop("nacc_faq")))
            self.assertEqual((int(r["sources"]), int(r["positive"])), (9, sum(up.values())))
            self.assertAlmostEqual(float(r["probability"]), sum(comb(9, k) for k in range(sum(up.values()), 10)) / 2 ** 9, places=12)
            complete.setdefault(r["design"], []).append(sum(up.values()) == 9)
        self.assertEqual({k: (sum(v), len(v)) for k, v in complete.items()}, {"random halves": (39, 40), "separate units": (39, 40)})

    def test_regressions_solved_to_convergence(self):
        rows = {(r["part"], r["quantity"]): r for r in table("replacement/converged_regression")}
        whole, halves, cases, meps = ("40 replacements of the regression", "recurrence on two halves", "cases of the recurring moves",
                                      "hospital stays, panels 22 and 23")
        both = lambda part, quantity, digits=0: tuple(round(float(rows[part, quantity][k]), digits) for k in ("value", "solved_value"))
        self.assertEqual(both(whole, "places moved per 1,000, median"), (221, 222))
        self.assertEqual(both(whole, "net cases per 1,000 places, median", 1), (3.7, 3.9))
        self.assertEqual(both(halves, "single splits in which more moves recurred than were reversed, of 400"), (396, 396))
        self.assertEqual(both(halves, "combinations of method and split with an excess in all nine sources, of 40"), (39, 39))
        self.assertEqual(both(cases, "direction open from pairs of lists, of 40"), (40, 40))
        self.assertEqual(both(cases, "the same, of the comparisons with an interval that excludes 0"), (15, 15))
        self.assertEqual(both(meps, "target cases reached, regression trained on any stay"), (905, 899))
        self.assertEqual(both(meps, "target cases reached, regression trained on the target"), (972, 961))
        for sample, births, lost, share in (("panels 22 and 23", (-3.6, -3.8), (-3.4, -3.5), (2.5, 3.2)), ("panel 24", (-2.2, -1.7), (-3.5, -1.9), (4.8, 4.1))):
            for quantity, v in (("only stays to give birth", births), ("target cases lost twice", lost), ("target cases in % of the places gained twice", share)):
                self.assertEqual(both(cases, f"{quantity}, July to December, trained on these months minus on the whole year, {sample}", 1), v)
        groups = {(r["window"], r["sample"], r["group"]): r for r in table("replacement/converged_regression_groups")}
        two = lambda group, quantity, window="year", sample="panels 22 and 23": tuple(round(float(groups[window, sample, group][k + quantity])) for k in ("", "solved_"))
        self.assertEqual([two(*k) for k in (("women 18-44", "lost_twice"), ("women 45+", "gained_twice"), ("women 45+", "lost_twice"))], [(26, 20), (12, 6), (18, 12)])
        self.assertEqual([two(g, k, "late") for g in ("all", "men") for k in ("before", "after")], [(490, 483), (511, 512), (174, 170), (226, 228)])
        self.assertEqual([two(g, "lost_twice", "late") for g in ("all", "men", "women 45+", "women 18-44")], [(24, 18), (1, 0), (7, 3), (16, 15)])
        for (part, quantity), r in rows.items():
            for limit in ("lo", "hi"):
                self.assertEqual(bool(r[limit]), bool(r["solved_" + limit]))
        lists = table("replacement/converged_regression_lists")
        self.assertEqual([round(max(float(r["different_max"]) for r in lists if r["fitted"] == k), 1) for k in ("all participants", "random halves")], [2.1, 7.9])

    def test_recurring_cases_are_not_the_whole_replacement(self):
        full = {(r["task"], r["model_new"]): r for r in table("replacement/primary", alpha="0.2", kind="algorithm", model_ref="logistic", model_new=NEW)}
        other = [full[r["task"], r["model"]] for r in table("recurrence/intervals")
                 if float(r["net_per1000"]) * float(full[r["task"], r["model"]]["net"]) < 0 and abs(float(full[r["task"], r["model"]]["net"])) > 1e-9]
        self.assertEqual(len(other), 7)
        self.assertTrue(all(float(r["net_per_1000_lo"]) < 0 < float(r["net_per_1000_hi"]) for r in other))

    def test_two_parts_of_the_recurring_cases(self):
        rows = table("recurrence/three_lists")
        self.assertEqual((sum(int(r["against_rates"]) for r in rows), sum(int(r["against_all"]) for r in rows)), (6, 5))
        for r in rows:
            gained, lost, on, off = (float(r[k]) for k in ("gained", "lost", "places_gained", "places_lost"))
            self.assertAlmostEqual(gained - lost, float(r["net"]), places=6)
            self.assertAlmostEqual(float(r["from_rates"]) + float(r["from_places"]), float(r["net"]), places=6)
            self.assertAlmostEqual((on + off) / 2 * (gained / on - lost / off), float(r["from_rates"]), places=6)
        for task, rates in (("nacc_dem", (14.4, 13.7)), ("meps_admit", (19.7, 10.5))):
            (r,) = table("recurrence/three_lists", task=task, model="tabicl")
            self.assertEqual((round(float(r["rate_gained"]), 1), round(float(r["rate_lost"]), 1)), rates)

    def test_what_counts_from_three_lists_leave_open(self):
        splits, rows = table("recurrence/three_lists_splits"), table("recurrence/three_lists")
        self.assertEqual((len(splits), len(rows)), (400, 40))
        for key, open_splits, comparisons in (("", 260, 31), ("_free", 321, 35)):
            wide = [(r["task"], r["model"]) for r in splits if float(r["cases_fewer" + key]) + float(r["cases_more" + key]) > 0]
            self.assertEqual((len(wide), len(set(wide))), (open_splits, comparisons))
            self.assertEqual(sum(int(r["open_splits" + key]) for r in rows), open_splits)
        width = [float(r["fewer"]) + float(r["more"]) for r in rows]
        self.assertEqual((round(median(width), 1), round(max(width), 1), sum(w > 5 for w in width)), (1.7, 18.0, 9))
        (r,) = table("recurrence/three_lists_splits", task="diab_readmit", model="boost", split="2")
        gained, lost, fewer, more = (round(float(r["cases_" + k])) for k in ("gained", "lost", "fewer", "more"))
        self.assertEqual((gained, lost, gained - fewer, lost - fewer, gained + more, lost + more), (42, 27, 27, 12, 88, 73))

    def test_recurring_cases_with_halves_of_whole_units(self):
        rows = table("recurrence/separate_units", alpha="0.2", reference="logistic", model=NEW)
        self.assertEqual(len(rows), 24)
        same, clear = 0, []
        for r in rows:
            (ci,) = table("recurrence/intervals", task=r["task"], model=r["model"])
            keeps = (float(r["gain_recurring"]) - float(r["loss_recurring"])) * float(ci["net_per1000"]) > 0
            same += keeps
            if float(ci["net_per1000_lo"]) * float(ci["net_per1000_hi"]) > 0:
                clear.append(keeps)
        self.assertEqual((same, sum(clear), len(clear)), (20, 11, 11))

    def test_recurring_cases_with_solved_regressions(self):
        rows = table("replacement/converged_regression_net")
        self.assertEqual(len(rows), 40)
        excludes = lambda r, k: float(r[k + "_lo"]) * float(r[k + "_hi"]) > 0
        self.assertTrue(all(float(r["net_per1000"]) * float(r["solved_net_per1000"]) > 0 for r in rows))
        self.assertTrue(all(excludes(r, "net_per1000") == excludes(r, "solved_net_per1000") for r in rows))
        self.assertEqual(sum(excludes(r, "net_per1000") for r in rows), 17)
        self.assertEqual(round(max(abs(float(r["net_per1000"]) - float(r["solved_net_per1000"])) for r in rows), 1), 0.7)

    def test_centers_of_the_candidate_pool(self):
        pool = {(r["eligible"], r["recorded"], r["centers"]) for r in table("replacement/candidate_pool")}
        self.assertTrue({("11571", "2993", "18"), ("2993", "2993", "14")} <= pool, pool)

    def test_births_when_only_later_stays_count(self):
        (r,) = table("meps/later_window", sample="panels 22 and 23", trained="late", counted="late")
        self.assertEqual([round(float(r[k]), 1) for k in ("birth_net", "all_net")], [0.9, 4.6])

    def test_same_stays_counted_with_two_trainings(self):
        """Later stays of the same people, models trained on the whole year or on the stays counted."""
        expected = {("panels 22 and 23", "late"): ((4.5, 0.9, -3.6, -5.9, -1.8), (2.0, 3.7, 1.7, -0.6, 3.9), (6.5, 4.6, -1.9, -5.1, 1.1)),
                    ("panel 24", "late"): ((3.1, 1.0, -2.2, -4.8, -0.1), (4.1, 8.0, 3.9, -0.2, 8.4), (7.3, 9.0, 1.7, -3.2, 6.9))}
        rows = {(r["sample"], r["counted"]): r for r in table("meps/later_window_contrasts")}
        self.assertEqual(len(rows), 6)
        five = lambda key, part, digits=1: tuple(round(float(rows[key][f"{part}_{k}"]), digits) for k in ("year", "window", "difference", "difference_lo", "difference_hi"))
        for key, values in expected.items():
            for part, v in zip(("birth", "target", "all"), values):
                self.assertEqual(five(key, part), v)
        # both sides of the exchange: all places, the target cases among them, and their percentage
        sides = {("panels 22 and 23", "late"): {"places_gained": (175, 107, -68, -77, -59), "places_lost": (181, 118, -63, -69, -56), "target_gained": (11.2, 9.5, -1.7, -3.7, 0.1),
                                                "target_lost": (9.2, 5.8, -3.4, -4.9, -2.1), "target_share_gained": (6.4, 8.9, 2.5, 0.9, 4.0), "target_share_lost": (5.1, 4.9, -0.2, -1.1, 0.7)},
                 ("panel 24", "late"): {"places_gained": (169, 103, -66, -79, -54), "places_lost": (166, 112, -54, -65, -43), "target_gained": (11.6, 11.9, 0.4, -3.0, 4.1),
                                        "target_lost": (7.4, 3.9, -3.5, -5.8, -1.2), "target_share_gained": (6.8, 11.6, 4.8, 1.8, 8.3), "target_share_lost": (4.5, 3.5, -1.0, -2.5, 0.7)}}
        for key, parts in sides.items():
            for part, v in parts.items():
                self.assertEqual(five(key, part, 0 if part.startswith("places") else 1), v)
        self.assertTrue(all(float(r["target_share_gained_difference_lo"]) > 0 for r in rows.values()))
        for r in rows.values():
            for name in ("year", "window"):
                for side in ("gained", "lost"):
                    self.assertAlmostEqual(float(r[f"target_share_{side}_{name}"]), 100 * float(r[f"target_{side}_{name}"]) / float(r[f"places_{side}_{name}"]), places=6)
                self.assertAlmostEqual(float(r[f"target_{name}"]), float(r[f"target_gained_{name}"]) - float(r[f"target_lost_{name}"]), places=6)
        for (sample, counted), r in rows.items():            # both levels are those of the table of later stays
            for trained, name in (("year", "year"), (counted, "window")):
                (level,) = table("meps/later_window", sample=sample, trained=trained, counted=counted)
                for part in ("birth", "target", "all"):
                    self.assertAlmostEqual(float(r[f"{part}_{name}"]), float(level[f"{part}_net"]), places=6)
                    self.assertAlmostEqual(float(r[f"{part}_difference"]), float(r[f"{part}_window"]) - float(r[f"{part}_year"]), places=6)

        # on a single half the percentage of target cases rises as well
        half = {("panels 22 and 23", "late"): ((279, 200, -79, -86, -72), (6.0, 7.9, 1.9, 1.0, 2.8)), ("panel 24", "late"): ((283, 204, -80, -89, -69), (7.2, 9.6, 2.4, 0.8, 4.0))}
        for key, (moved, share) in half.items():
            self.assertEqual((five(key, "moved", 0), five(key, "target_share_gained_half")), (moved, share))

    def test_direction_of_these_differences_from_pairs_of_the_eight_lists(self):
        """Splits, out of 10, in which the tables of every 2 of the 8 lists also agree with a difference in the other direction."""
        rows = table("meps/later_window_pairs")
        self.assertEqual(len(rows), 60)
        parts = [k.removesuffix("_low") for k in rows[0] if k.endswith("_low")]
        self.assertEqual(sorted(parts), ["all", "birth", "target", "target_gained", "target_lost", "target_share_gained", "target_share_lost"])
        for r in rows:
            for k in parts:
                self.assertTrue(float(r[k + "_low"]) - 1e-9 <= float(r[k]) <= float(r[k + "_high"]) + 1e-9)
        contrasts = {(r["sample"], r["counted"]): r for r in table("meps/later_window_contrasts")}
        for (sample, counted), contrast in contrasts.items():
            of = [r for r in rows if (r["sample"], r["counted"]) == (sample, counted)]
            self.assertEqual(len(of), 10)
            open_ = {k: sum(float(r[k + "_low"]) < -1e-9 and float(r[k + "_high"]) > 1e-9 for r in of) for k in parts}
            self.assertEqual(open_, {k: 0 if k == "birth" else 8 if (sample, counted, k) == ("panel 24", "late", "target_share_gained") else 10 for k in parts})
            for k in parts:                                  # the means over the splits are the reported differences; percentages there are ratios of totals
                if "share" not in k:
                    self.assertAlmostEqual(sum(float(r[k]) for r in of) / 10, float(contrast[k + "_difference"]), places=6)
        self.assertTrue(all(float(r["birth_high"]) < 0 for r in rows if r["counted"] == "late"))
        self.assertLessEqual(max(int(r["fractional"]) for r in rows), 60)
        (first,) = table("meps/later_window_pairs", sample="panels 22 and 23", counted="late", split="1")
        self.assertEqual([round(float(first["target_share_gained" + e]), 1) for e in ("", "_low", "_high")], [4.5, -2.8, 14.0])

        # the reported differences pool the splits, and so do their ranges
        pooled = {(r["sample"], r["counted"], r["difference_in"]): r for r in table("meps/later_window_pairs_pooled")}
        self.assertEqual(set(pooled), {(*key, k) for key in contrasts for k in parts})
        for key, share in ((("panels 22 and 23", "late"), [2.5, -3.1, 9.5]), (("panel 24", "late"), [4.8, -1.8, 12.0])):
            self.assertEqual([round(float(pooled[(*key, "target_share_gained")][c]), 1) for c in ("difference", "low", "high")], share)
        for (sample, counted, k), r in pooled.items():
            low, high, observed = float(r["low"]), float(r["high"]), float(r["difference"])
            of = [q for q in rows if (q["sample"], q["counted"]) == (sample, counted)]
            self.assertAlmostEqual(observed, float(contrasts[sample, counted][k + "_difference"]), places=6)
            self.assertTrue(low - 1e-9 <= observed <= high + 1e-9)
            self.assertEqual(int(r["splits_open"]), sum(float(q[k + "_low"]) < -1e-9 and float(q[k + "_high"]) > 1e-9 for q in of))
            if "share" not in k:                             # per 1,000 places the ends are the means of the ends of the splits
                self.assertAlmostEqual(low, sum(float(q[k + "_low"]) for q in of) / 10, places=6)
                self.assertAlmostEqual(high, sum(float(q[k + "_high"]) for q in of) / 10, places=6)
            # however the splits of the two trainings are paired, the direction stays open, except for births
            tight = float(r["low_tightest"]), float(r["high_tightest"])
            self.assertTrue(low - 1e-9 <= tight[0] and tight[1] <= high + 1e-9)
            self.assertEqual(low < 0 < high, k != "birth")
            self.assertEqual(tight[0] < 0 < tight[1], k != "birth")

    def test_algorithm_or_outcome_from_july(self):
        rows = {(r["sample"], r["contrast"]): r for r in table("meps/july_contrasts")}
        for sample, outcome, algorithm in (("panels 22 and 23", 2.3, 2.2), ("panel 24", 4.2, 4.5)):
            self.assertEqual(round(float(rows[sample, "another training outcome"]["points"]), 1), outcome)
            self.assertEqual(round(float(rows[sample, "another algorithm"]["points"]), 1), algorithm)
            direct = rows[sample, "outcome minus algorithm"]
            self.assertTrue(float(direct["lo"]) < 0 < float(direct["hi"]))
            self.assertAlmostEqual(float(direct["points"]), float(rows[sample, "another training outcome"]["points"]) - float(rows[sample, "another algorithm"]["points"]), places=9)

    def test_recurring_moves_need_not_add_cases(self):
        (row,) = table("recurrence/recurrence", alpha="0.2", reference="logistic", model="transformer", task="nacc_dem")
        per = 1000 / float(row["places"])
        self.assertEqual((round(per * float(row["gain_recurring"]), 1), round(per * float(row["loss_recurring"]), 1)), (20.1, 19.5))

    def test_training_on_the_intended_outcome(self):
        for sample, cases, before, after in (("panels 22 and 23", 1729, 905, 972), ("panel 24", 544, 277, 300)):
            rows = {r["trained_on"]: r for r in table("meps/cases_reached", sample=sample, model="logistic")}
            self.assertEqual([round(float(rows[k]["reached_other"])) for k in ("any", "other")], [before, after])
            self.assertEqual(int(float(rows["any"]["cases_other"])), cases)

    def test_the_same_women_lose_their_place(self):
        (r,) = table("meps/same_people", sample="panels 22 and 23", group="women 18-44")
        self.assertEqual([round(float(r[k])) for k in ("on_both", "lost_first", "lost_second", "lost_both")], [58, 27, 28, 26])

    def test_a_total_that_hides_moves(self):
        expected = {("year", "panels 22 and 23"): (769, 517, 516, 24, 25, 12, 18, -25, 3), ("year", "panel 24"): (247, 168, 164, 12, 16, 3, 12, -15, -2),
                    ("late", "panels 22 and 23"): (402, 286, 273, 4, 17, 2, 7, -13, -5)}
        for (window, sample), values in expected.items():
            (r,) = table("meps/group_pairs", window=window, sample=sample, group="women 45+")
            self.assertEqual(tuple(round(float(r[k])) for k in ("cases", "before", "after", "gained", "lost", "gained_twice", "lost_twice", "net_twice_min", "net_twice_max")), values)
        for sample, people, places in (("panels 22 and 23", 6621, (2500, 2292)), ("panel 24", 2504, (899, 809))):
            (r,) = table("meps/sex_and_age", sample=sample, reference="regression trained on any stay", part="full", group="women 45+")
            self.assertEqual((int(float(r["people"])), tuple(round(float(r[k])) for k in ("places_ref", "places_new"))), (people, places))
        rows = table("meps/group_pairs")
        self.assertEqual(len(rows), 16)
        for r in rows:
            v = {k: float(r[k]) for k in r if k not in ("window", "sample", "group")}
            self.assertAlmostEqual(v["after"] - v["before"], v["gained"] - v["lost"], places=6)
            self.assertAlmostEqual(v["net_twice"], v["gained_twice"] - v["lost_twice"], places=6)
            for k in ("gained_twice", "lost_twice", "net_twice"):
                self.assertTrue(v[k + "_min"] - 1e-6 <= v[k] <= v[k + "_max"] + 1e-6)
            if r["window"] == "year":                        # the same counts as in the table of single people
                (q,) = table("meps/same_people", sample=r["sample"], group=r["group"])
                self.assertAlmostEqual(v["lost_twice"], float(q["lost_both"]), places=6)
                self.assertAlmostEqual(v["gained_twice"], float(q["gained_both"]), places=6)

    def test_direction_in_single_splits(self):
        key = lambda r: (r["task"], r["model"])
        clear = {key(r) for r in table("recurrence/intervals") if float(r["net_per1000_lo"]) > 0 or float(r["net_per1000_hi"]) < 0}
        net = {}
        for r in table("recurrence/three_lists_splits"):
            net.setdefault(key(r), []).append(float(r["cases_gained"]) - float(r["cases_lost"]))
        self.assertEqual((len(clear), len(net), {len(v) for v in net.values()}), (17, 40, {10}))
        same = {k for k in clear if min(net[k]) > 1e-9 or max(net[k]) < -1e-9}
        both = {key(r) for r in table("recurrence/pairs_of_lists") if float(r["low"]) < 0 < float(r["high"])}
        self.assertEqual((len(same), len(same & both)), (13, 12))
        self.assertTrue(all(min(net[k]) < 0 < max(net[k]) for k in clear - same))
        pairs = table("recurrence/pairs_of_lists")         # the net itself is never fixed by pairs
        self.assertEqual(sum(key(r) in same and int(r["splits_both_signs"]) == 10 for r in pairs), 10)
        self.assertTrue(all(float(r["high" + end]) - float(r["low" + end]) > 1e-6 for r in pairs for end in ("", "_free")))

    def test_older_women_with_other_lists_and_regressions(self):
        rows = {r["rule"]: [round(float(r["old_" + k])) for k in ("before", "after", "gained_both", "lost_both")] for r in table("meps/separate_lists")}
        self.assertEqual(rows, {"one list": [517, 516, 12, 18], "one list per panel": [523, 518, 12, 15]})
        (r,) = table("replacement/converged_regression_groups", window="year", sample="panels 22 and 23", group="women 45+")
        self.assertEqual([float(r["solved_" + k]) for k in ("before", "after", "gained_twice", "lost_twice")], [511, 515, 6, 12])

    def test_unrecorded_outcomes(self):
        rows = {r["reason"]: int(r["people"]) for r in table("nacc_unrecorded")}
        self.assertEqual(rows["all"], 8578)
        self.assertEqual(sum(rows.values()), 2 * rows["all"])

    def test_the_same_people_twice(self):
        for sample, lost, women, gained, men in (("panels 22 and 23", 45, 44, 96, 84), ("panel 24", 17, 15, 27, 24)):
            rows = {r["group"]: r for r in table("meps/same_people", sample=sample)}
            self.assertEqual((round(float(rows["all"]["lost_both"])), round(float(rows["women"]["lost_both"]))), (lost, women))
            self.assertEqual((round(float(rows["all"]["gained_both"])), round(float(rows["men"]["gained_both"]))), (gained, men))
            for group, r in rows.items():                    # the net of the table by sex and age
                (net,) = table("meps/sex_and_age", sample=sample, reference="regression trained on any stay", part="recurring", group=group)
                self.assertAlmostEqual(float(r["gained_both"]) - float(r["lost_both"]), float(net["net"]), places=6)

    def test_all_eligible_participants(self):
        rows = table("recurrence/all_eligible")
        self.assertEqual(len(rows), 24)
        self.assertTrue(all(float(r["difference_lo"]) > 0 for r in rows))
        for r in rows:                                       # the first design is the main analysis
            if r["design"] == "recorded outcome, within stage" and r["model"] != "tabicl":
                (main,) = table("recurrence/recurrence", alpha="0.2", reference="logistic", model=r["model"], task="nacc_dem")
                self.assertAlmostEqual(float(r["same_share"]), 100 * float(main["same_share"]), delta=0.1)

    def test_people_without_a_recorded_outcome_on_the_lists(self):
        """Their share of the places lost twice against their share of the people on both current lists."""
        rows = table("recurrence/all_eligible", design=tuple(f"all eligible, {k}" for k in ("within stage", "within center and stage", "single list")))
        self.assertEqual(len(rows), 12)
        (r,) = [r for r in rows if (r["design"], r["model"]) == ("all eligible, within stage", "transformer")]
        self.assertEqual([round(float(r[k]), 1) for k in ("lost_unrecorded", "current_unrecorded", "lost_less_current", "lost_less_current_lo", "lost_less_current_hi")], [78.7, 77.5, 1.2, -5.1, 6.1])
        self.assertEqual([round(float(r[k])) for k in ("lost_died", "lost_open", "unrecorded_who_lose", "recorded_who_lose")], [8, 22, 18, 17])
        self.assertEqual([round(float(r["who_lose_difference" + end]), 1) for end in ("", "_lo", "_hi")], [1.2, -4.5, 7.4])
        for column in ("lost_less_current", "who_lose_difference"):
            clear = {(r["design"].split(", ")[1], r["model"]) for r in rows if float(r[column + "_lo"]) * float(r[column + "_hi"]) > 0}
            self.assertEqual(clear, {("within center and stage", "boost"), ("within center and stage", "tabicl")})
        for r in rows:
            self.assertAlmostEqual(float(r["lost_unrecorded"]) - float(r["current_unrecorded"]), float(r["lost_less_current"]), places=6)
            self.assertAlmostEqual(sum(float(r[f"lost_{k}"]) for k in ("died", "open", "later", "none")), float(r["lost_unrecorded"]), places=6)

    def test_cases_who_lose_their_place(self):
        rows = table("replacement/displaced_cases")
        self.assertEqual(len(rows), 40)
        lost = [float(r["percent_displaced"]) for r in rows]
        self.assertEqual([round(v) for v in (median(lost), min(lost), max(lost))], [14, 3, 31])
        for r in rows:
            (main,) = table("replacement/primary", alpha="0.2", kind="algorithm", model_ref="logistic", model_new=r["model_new"], task=r["task"])
            self.assertAlmostEqual(float(r["reached_new"]) - float(r["reached_ref"]), float(main["net"]), places=6)

    def test_most_eligible_people_have_no_recorded_outcome(self):
        (missing,) = table("nacc_unrecorded", reason="all")
        (known,) = table("participants", task="nacc_dem", sample="evaluation")
        eligible = int(missing["people"]) + int(known["n"])
        self.assertEqual((eligible, round(100 * int(missing["people"]) / eligible)), (11571, 74))
        (r,) = table("recurrence/all_eligible", design="all eligible, within stage", model="transformer")
        self.assertEqual([round(float(r["lost_unrecorded" + end])) for end in ("", "_lo", "_hi")], [79, 68, 89])

    def test_participants(self):
        tasks = {r["task"]: r for r in table("tasks")}
        for sample, n, cases, people, age, women in (("evaluation", "test_n", "test_cases", 101_109, 61.2, 48.0), ("development", "dev_n", "dev_cases", 209_691, 55.4, 50.5)):
            rows = {r["task"]: r for r in table("participants", sample=sample)}
            every = rows.pop("all, NACC once")
            self.assertEqual((int(every["n"]), round(float(every["age_mean"]), 1), round(100 * int(every["female"]) / people, 1)), (people, age, women))
            self.assertEqual({k: (int(r["n"]), int(float(r["cases"]))) for k, r in rows.items()}, {k: (int(r[n]), int(r[cases])) for k, r in tasks.items()})

    def test_seven_counts_give_the_recurring_cases(self):
        rows, splits = table("recurrence/seven_counts_splits"), {}
        three = {(r["task"], r["model"], r["split"]): r for r in table("recurrence/three_lists_splits")}
        for r in rows:
            splits.setdefault((r["task"], r["model"]), set()).add(r["split"])
            c = {k: float(v) for k, v in r.items() if k not in ("task", "model")}
            gained = c["both new"] - c["both new, current 1"] - c["both new, current 2"] + c["all four"]
            lost = c["both current"] - c["both current, new 1"] - c["both current, new 2"] + c["all four"]
            split = three[r["task"], r["model"], r["split"]]
            self.assertAlmostEqual(gained, float(split["cases_gained"]), places=6)
            self.assertAlmostEqual(lost, float(split["cases_lost"]), places=6)
        self.assertEqual((len(rows), len(splits), {len(v) for v in splits.values()}), (400, 40, {10}))
        means = table("recurrence/seven_counts")
        self.assertEqual({(r["task"], r["model"]) for r in means}, set(splits))
        for r in means:
            (ci,) = table("recurrence/intervals", task=r["task"], model=r["model"])
            self.assertAlmostEqual(float(r["net"]), float(ci["net_per1000"]), places=6)

    def test_recurring_moves_among_the_moves_on_all_data(self):
        rows = table("recurrence/full_development")
        self.assertEqual(len(rows), 40)
        self.assertEqual([round(median(float(r[k]) for r in rows)) for k in ("recurring_also_full", "one_half_also_full", "full_that_is_recurring")], [76, 31, 19])
        self.assertTrue(all(float(r["recurring_also_full"]) > float(r["one_half_also_full"]) for r in rows))
        share = {k: [float(r["full_that_is_recurring"]) for r in rows if (r["task"] == "meps_admit") == k] for k in (True, False)}
        self.assertEqual((round(min(share[True])), round(max(share[True]))), (50, 61))
        self.assertLess(max(share[False]), 40)

    def test_men_and_women_from_july_to_december(self):
        columns = ("cases", "before", "after", "net", "gained_twice", "lost_twice")
        for sample, expected in (("panels 22 and 23", {"all": [929, 490, 511, 21, 38, 24], "men": [432, 174, 226, 52, 36, 1], "women": [497, 316, 285, -31, 2, 23]}),
                                 ("panel 24", {"all": [284, 138, 150, 12, 11, 5], "men": [132, 47, 65, 18, 11, 1], "women": [152, 91, 85, -6, 0, 4]})):
            rows = {r["group"]: [float(r[c]) for c in columns] for r in table("meps/group_pairs", window="late", sample=sample)}
            rows["women"] = [a + b for a, b in zip(rows.pop("women 45+"), rows.pop("women 18-44"))]
            for a, m, w in zip(rows["all"], rows["men"], rows["women"]):
                self.assertAlmostEqual(a, m + w, places=6)
            self.assertEqual({k: [round(v) for v in r] for k, r in rows.items()}, expected)
        rows = {r["group"]: r for r in table("meps/group_pairs", window="late", sample="panels 22 and 23")}
        self.assertEqual({k: (round(float(r["lost_twice"])), round(float(r["on_both"]))) for k, r in rows.items()},
                         {"all": (24, 473), "men": (1, 167), "women 45+": (7, 277), "women 18-44": (16, 29)})
        for sample, lost, gained in (("panels 22 and 23", (36, 24, 24), (57, 38, 38)), ("panel 24", (10, 5, 5), (22, 11, 10))):       # models of all years, of both periods, of all three
            (r,) = table("meps/group_pairs", window="late", sample=sample, group="all")
            self.assertEqual(tuple(round(float(r[k])) for k in ("lost", "lost_twice", "lost_three")), lost)
            self.assertEqual(tuple(round(float(r[k])) for k in ("gained", "gained_twice", "gained_three")), gained)
        reached = {k: [100 * float(r[c]) / float(r["cases"]) for c in ("before", "after")] for k, r in rows.items()}
        self.assertEqual([[round(v, 1) for v in reached[k]] for k in ("men", "women 45+", "women 18-44")], [[40.3, 52.3], [71.1, 67.9], [31.6, 12.6]])

    def test_places_between_groups(self):
        largest, clear = {}, set()
        for r in table("replacement/places_by_group"):
            key = r["attribute"], r["task"], r["model_new"]
            largest[key] = max(largest.get(key, 0), 100 * abs(float(r["transfer"])))
            if r["sig"] == "True":
                clear.add(key)
        for attribute, n, middle, apart in (("sex", 40, 2.0, 19), ("age", 40, 2.0, 26), ("race", 36, 1.1, 12)):       # GUSTO-I has no race or ethnicity
            values = [v for k, v in largest.items() if k[0] == attribute]
            self.assertEqual((len(values), round(median(values), 1), sum(k[0] == attribute for k in clear)), (n, middle, apart))


if __name__ == "__main__":
    unittest.main()
