"""Fits of an invented task: stored scores are tied to their rows and predictors, and the regressions can be solved again alone."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import sklearn                                      # noqa: F401
    from study.models import rows
except ImportError as error:                            # the stand-alone tool needs none of these
    raise unittest.SkipTest(f"study requirements are not installed ({error.name})")

ROOT = Path(__file__).resolve().parent.parent


class FittingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data, self.solved = Path(folder.name) / "data", Path(folder.name) / "solved"
        rng, n = np.random.default_rng(1), 240
        x = pd.DataFrame(dict(x_code=np.arange(n) % 5, x_a=rng.normal(size=n), x_b=rng.normal(size=n) * 30)).astype(float)
        y = (rng.random(n) < 1 / (1 + np.exp(-x.x_a - (x.x_code == 3)))).astype(int)
        self.frame = pd.DataFrame(dict(y=y, split=["dev"] * 140 + ["test"] * 100, group=0, cluster=-1, attr_age=50.0, attr_sex="female", attr_race=None)).join(x)
        self.write(categorical=[])

    def write(self, categorical):
        (self.data / "tasks").mkdir(parents=True, exist_ok=True)
        self.frame.to_pickle(self.data / "tasks" / "demo.pkl")
        (self.data / "tasks" / "demo.json").write_text(json.dumps(dict(feature_sets=dict(full=["x_code", "x_a", "x_b"]), categorical=categorical)))

    def run_module(self, module, *arguments, **where):
        return self.run_python("-m", module, *arguments, **where)

    def run_code(self, code, **where):
        return self.run_python("-c", code, **where)

    def run_python(self, *arguments, data=None, results=None, solved=False):
        env = dict(os.environ, EXCHANGE_AUDIT_DATA=str(data or self.data), EXCHANGE_AUDIT_RESULTS=str(results or self.data.parent / "results"),
                   EXCHANGE_AUDIT_SOLVED="1" if solved else "0", PYTHONPATH=os.pathsep.join([str(ROOT), *filter(None, [os.environ.get("PYTHONPATH")])]))
        return subprocess.run([sys.executable, *arguments], cwd=ROOT, env=env, capture_output=True, text=True)

    def fit(self, **where):
        return self.run_module("study.models.fit", "--task", "demo", "--models", "logistic", "boost", "--no-refits", "--device", "cpu", **where)

    def test_records_and_solved_folder(self):
        done = self.fit()
        self.assertEqual(done.returncode, 0, done.stderr)
        path = self.data / "scores" / "demo.logistic-boost.part.npz"
        first = dict(np.load(path))
        self.assertEqual(set(first), {"full|logistic|0", "full|boost|0"})
        self.assertNotIn("full|", self.fit().stdout)                          # the second run fits nothing

        # the folder for the solved regressions keeps boosting, adds the regression again and is checked
        folder = ("study.models.solved_folder", "--to", str(self.solved))
        self.assertIn("1 sets of scores copied, 1 of the regressions left out", self.run_module(*folder).stdout)
        self.assertNotEqual(self.run_module(*folder, "--check").returncode, 0)
        done = self.fit(data=self.solved, solved=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("full|logistic|0", done.stdout)
        self.assertNotIn("full|boost|0", done.stdout)
        self.assertIn("1 regressions were fitted again", self.run_module(*folder, "--check").stdout)
        second = dict(np.load(self.solved / "scores" / path.name))
        self.assertTrue(np.array_equal(first["full|boost|0"], second["full|boost|0"]))
        self.assertLess(np.abs(first["full|logistic|0"] - second["full|logistic|0"]).max(), 0.05)

        # the file of the first folder, put in place of the solved one, does not pass
        for f in (path, rows.note(path)):
            shutil.copyfile(f, self.solved / "scores" / f.name)
        self.assertIn("default solver", self.run_module(*folder, "--check").stderr)

        # an old file beside a new one: the same fit with other scores is refused, with the same scores it is read
        test, other = self.frame[self.frame.split == "test"].reset_index(drop=True), path.with_name("demo.logistic.part.npz")
        shutil.copyfile(rows.note(path), rows.note(other))
        np.savez(other, **{"full|logistic|0": first["full|logistic|0"]})
        self.assertEqual(set(rows.load([path, other], test)), set(first))
        np.savez(other, **{"full|logistic|0": first["full|logistic|0"][::-1]})
        with self.assertRaisesRegex(SystemExit, "different scores for full"):
            rows.load([path, other], test)

        # stored scores are refused when the coding of a predictor, the solver or the rows have changed
        self.assertIn("other solved", self.fit(solved=True).stderr)
        self.write(categorical=["x_code"])
        self.assertIn("other setup", self.fit().stderr)
        test = self.frame[self.frame.split == "test"].reset_index(drop=True)
        rows.check([path], test)
        with self.assertRaises(SystemExit):
            rows.check([path], test.iloc[::-1].reset_index(drop=True))
        rows.note(path).unlink()
        with self.assertRaises(SystemExit):
            rows.check([path], test)
        self.assertIn("no record", self.fit().stderr)

    def test_hospital_stays_with_solved_regressions(self):
        """The refits by period run in the second folder, and scores are refused once the rows of Panel 24 stand in another order."""
        rng, n = np.random.default_rng(422), 11 * 24
        panel, x = np.repeat(np.arange(13, 24), 24), rng.normal(size=n)
        y = (x + rng.normal(size=n) > 0.25).astype(int)
        d = pd.DataFrame(dict(y=y, split=np.where(panel <= 21, "dev", "test"), group=0, cluster=np.arange(n) % 12, x_age=x))
        later = d.tail(24).reset_index(drop=True)
        for name, frame in (("meps_admit", d), ("meps_other", d.assign(y=y * (rng.random(n) > 0.1))), ("meps_p24", later)):
            frame.to_pickle(self.data / "tasks" / f"{name}.pkl")
            (self.data / "tasks" / f"{name}.json").write_text(json.dumps(dict(feature_sets=dict(full=["x_age"]), categorical=[])))
        counts = self.data.parent / "results" / "meps" / "stays_by_reason.csv"
        counts.parent.mkdir(parents=True)
        d.groupby(panel).agg(people=("y", "size"), cases=("y", "sum")).rename_axis("panel").to_csv(counts)
        refit = ("study.meps.refit", "--what", "era", "--models", "logistic", "boost", "--device", "cpu")
        done = self.run_module(*refit)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.run_module("study.models.solved_folder", "--to", str(self.solved))
        self.assertEqual((self.solved / "results" / "meps" / counts.name).read_text(), counts.read_text())
        done = self.run_module(*refit, data=self.solved, results=self.solved / "results", solved=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((done.stdout.count("|logistic "), done.stdout.count("|boost ")), (8, 0))
        self.assertIn("8 regressions were fitted again", self.run_module("study.models.solved_folder", "--to", str(self.solved), "--check").stdout)

        read = "from study.meps.refit import stored; print(len(stored('era')))"
        self.assertEqual(self.run_code(read).stdout.strip(), "16")

        # 2 rows of the second task with the same outcomes change places: every score file would still look right
        other = pd.read_pickle(self.data / "tasks" / "meps_other.pkl")
        i, j = np.flatnonzero((d.split == "dev") & (other.y == 0) & (d.y == 0))[:2]
        order = np.arange(n)
        order[[i, j]] = j, i
        other.iloc[order].reset_index(drop=True).to_pickle(self.data / "tasks" / "meps_other.pkl")
        self.assertIn("in the order of their rows", self.run_code(read).stderr)
        other.to_pickle(self.data / "tasks" / "meps_other.pkl")
        later.iloc[::-1].reset_index(drop=True).to_pickle(self.data / "tasks" / "meps_p24.pkl")
        self.assertIn("in another order", self.run_code(read).stderr)

    def test_every_reader_compares_the_rows(self):
        """Scripts that open score files themselves have to call bind() or check(); all others use load() of study/models/rows.py."""
        for path in sorted((ROOT / "study").rglob("*.py")):
            source = path.read_text()
            opened = source.count("np.load(") - source.count("'meps_defs.npz')")
            if opened > 0 and path.name not in ("rows.py", "solved_folder.py"):
                self.assertRegex(source, r"\b(bind|check)\(", path.name)

if __name__ == "__main__":
    unittest.main()
