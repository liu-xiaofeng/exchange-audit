"""The vectorized audit of the study against exact rational arithmetic, the stand-alone tool and an expanded sample."""
import builtins
import symtable
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    from study.audit.core import Ranked, audit, resampling_weights
    from study.audit.exact import compare as exact
    from study.audit.recurrence import recurrence
    from study.models import rows
except ImportError as error:                            # the stand-alone tool needs none of these
    raise unittest.SkipTest(f"study requirements are not installed ({error.name})")
from exchange_audit import compare


def samples(trials, seed=1):
    """Random strata, outcomes and coarse scores, so that ties at the cut-off are common."""
    rng = np.random.default_rng(seed)
    while trials:
        n = int(rng.integers(8, 120))
        g = rng.integers(0, int(rng.integers(1, 5)), n)
        y = (rng.random(n) < 0.3).astype(float)
        if 0 < y.sum() < n:
            base = rng.normal(size=n)
            yield rng, y, g, [np.round(base + 0.7 * rng.normal(size=n), int(rng.integers(0, 3))) for _ in range(4)], Fraction(int(rng.integers(1, 10)), 20)
            trials -= 1


class CoreTests(unittest.TestCase):
    def test_exact_arithmetic(self):
        for _, y, g, (s, r, *_), cap in samples(200):
            slow, fast = exact(y, g, s, r, capacity=str(cap)), audit(y, Ranked(s, g), Ranked(r, g), float(cap))
            for a, b in (("moved", "switch"), ("gain", "gain"), ("loss", "loss"), ("net", "net"), ("share", "share"), ("places", "slots")):
                self.assertAlmostEqual(float(fast[a]), float(slow[b]), places=9)

    def test_within_stratum_auc(self):
        for _, y, g, (s, r, *_), cap in samples(100, seed=2):
            wins = pairs = 0.0
            for k in np.unique(g):
                case, control = s[(g == k) & (y == 1)], s[(g == k) & (y == 0)]
                wins += (case[:, None] > control).sum() + 0.5 * (case[:, None] == control).sum()
                pairs += len(case) * len(control)
            if pairs:
                self.assertAlmostEqual(float(audit(y, Ranked(s, g), Ranked(r, g), float(cap))["auc_new"]), wins / pairs, places=12)

    def test_weights_equal_an_expanded_sample(self):
        for rng, y, g, (s, r, *_), cap in samples(100, seed=3):
            w = rng.integers(0, 3, len(y)).astype(float)
            if 0 < (w * y).sum() < w.sum():
                i = np.repeat(np.arange(len(y)), w.astype(int))
                big = audit(y[i], Ranked(s[i], g[i]), Ranked(r[i], g[i]), float(cap))
                small = audit(y, Ranked(s, g), Ranked(r, g), float(cap), w)
                for k in ("moved", "gain", "loss", "cases", "places"):
                    self.assertAlmostEqual(float(big[k]), float(small[k]), places=9)

    def test_rate_per_place_under_resampled_clusters(self):
        """With clusters of unequal size the places of a resample vary, and the rate must use its own places."""
        rng = np.random.default_rng(5)
        cluster = np.repeat(np.arange(12), rng.integers(5, 60, 12))
        n = len(cluster)
        y, s, r = (rng.random(n) < 0.3).astype(float), rng.normal(size=n), rng.normal(size=n)
        w = resampling_weights(n, 50, np.random.default_rng(6), cluster).astype(float)
        got = audit(y, Ranked(s, cluster * 0), Ranked(r, cluster * 0), 0.2, w)
        self.assertGreater(np.ptp(got["places"]), 0.1 * n * 0.2)
        for k in range(len(w)):
            i = np.repeat(np.arange(n), w[k].astype(int))
            one = audit(y[i], Ranked(s[i], 0 * i), Ranked(r[i], 0 * i), 0.2)
            self.assertAlmostEqual(1000 * one["net"] / (0.2 * len(i)), 1000 * got["net"][k] / got["places"][k], places=8)

    def test_recurrence_equals_the_stand_alone_tool(self):
        for _, y, g, lists, cap in samples(100, seed=4):
            a = float(cap)
            mine = recurrence(y, *(Ranked(s, g).invite(a) for s in lists), a)
            _, tool = compare(y.astype(int).tolist(), g.tolist(), [s.tolist() for s in lists], a)
            self.assertAlmostEqual(mine["same"] * mine["places"], tool["same"], places=9)
            self.assertAlmostEqual(mine["opposite"] * mine["places"], tool["opposite"], places=9)

    def test_stored_scores_belong_to_their_rows(self):
        """A score file is used again only with the same rows in the same order."""
        rng = np.random.default_rng(8)
        frame = pd.DataFrame(dict(y=rng.integers(0, 2, 60), x=rng.normal(size=60), group=list("abc") * 20))
        dev, ev = frame[:40].reset_index(drop=True), frame[40:].reset_index(drop=True)
        turned = ev.iloc[::-1].reset_index(drop=True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "task.models.part.npz"
            rows.bind(path, dev, ev)                         # nothing stored yet
            np.savez(path, score=np.arange(20))
            rows.bind(path, dev.copy(), ev.copy())
            rows.check([path], ev)
            for d, e in ((dev, turned), (dev.iloc[::-1].reset_index(drop=True), ev), (dev.rename(columns=dict(x="z")), ev), (dev, ev.assign(x=ev.x + 1e-9))):
                with self.assertRaises(SystemExit):
                    rows.bind(path, d, e)
            with self.assertRaises(SystemExit):
                rows.check([path], turned)
            rows.note(path).unlink()
            with self.assertRaises(SystemExit):
                rows.bind(path, dev, ev)

    def test_resampling_weights(self):
        w = resampling_weights(50, 4, np.random.default_rng(0))
        self.assertEqual(w.shape, (4, 50))
        self.assertTrue(np.allclose(w.sum(1), 50))

    def test_every_name_is_defined(self):
        """Scripts that need restricted data cannot run here, but a name that is never defined can be found without data."""
        def unknown(scope, known):
            for s in scope.get_symbols():
                if s.is_referenced() and not (s.is_assigned() or s.is_parameter() or s.is_imported() or s.is_namespace()):
                    if (s.is_global() or scope is module) and s.get_name() not in known:
                        yield f"{file.name}, line {scope.get_lineno()}: {s.get_name()}"
            for child in scope.get_children():
                yield from unknown(child, known)

        files = sorted(p for d in ("study", "exchange_audit") for p in (Path(__file__).resolve().parent.parent / d).rglob("*.py"))
        self.assertGreater(len(files), 60)
        for file in files:
            module = symtable.symtable(file.read_text(), str(file), "exec")
            defined = {s.get_name() for s in module.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
            self.assertEqual(list(unknown(module, defined | set(dir(builtins)) | {"__file__"})), [])


if __name__ == "__main__":
    unittest.main()
