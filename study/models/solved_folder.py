"""The data folder for the regressions solved to convergence.

    python -m study.models.solved_folder --to SOLVED_DATA            before the fits
    python -m study.models.solved_folder --to SOLVED_DATA --check    after them

`make solved` runs the 2 steps with the fits and the audits between them. The first step copies every score file of the data folder
without the scores of the 2 regressions, notes included, links the task files and the sources, and copies the tables that `make data`
wrote to results/. The fitting scripts then find the
scores of the other methods and add the regressions, solved to convergence when EXCHANGE_AUDIT_SOLVED=1. The second step stops
unless every other score is the same in both folders, every regression has been fitted again, and the note of every file states the
same rows, predictors and configurations as the first folder and the other solver. Prints counts only.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from study.models.rows import note
from study.paths import DATA, RESULTS

OWN = {'intermediate', 'results'}                # written by the audits, so the second folder starts without them
PREPARED = ('meps/stays_by_reason.csv', 'meps/panel24_flow.csv', 'diabetes_selection.csv')      # written by `make data`; the fits read the first


def regression(key):
    return any(part.startswith('logistic') for part in key.split('|'))


def read(path):
    """Scores by key. A single array, as in scores_july, takes its key from the name of the file."""
    if path.suffix == '.npy':
        return {path.name.split('.')[0]: np.load(path)}
    with np.load(path) as q:
        return {k: q[k] for k in q.files}


def score_files():
    return sorted(f for d in DATA.glob('scores*') for f in d.iterdir() if f.suffix in ('.npz', '.npy'))


def prepare(to):
    if to.exists() and any(to.iterdir()):
        raise SystemExit(f'{to} is not empty.')
    to.mkdir(parents=True, exist_ok=True)
    for d in sorted(DATA.iterdir()):
        if d.name not in OWN and not d.name.startswith('scores'):
            (to / d.name).symlink_to(d.resolve())
    for name in PREPARED:
        if (RESULTS / name).exists():
            (to / 'results' / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(RESULTS / name, to / 'results' / name)
    kept = left_out = 0
    for f in score_files():
        s, out = read(f), to / f.relative_to(DATA)
        others = {k: v for k, v in s.items() if not regression(k)}
        kept, left_out = kept + len(others), left_out + len(s) - len(others)
        out.parent.mkdir(exist_ok=True)
        if not others:
            continue
        if f.suffix == '.npy':
            np.save(out, *others.values())
        else:
            np.savez(out, **others)
        if note(f).exists():
            note(out).write_text(json.dumps(json.loads(note(f).read_text()) | dict(solved=True), indent=1))
    print(f'{kept} sets of scores copied, {left_out} of the regressions left out')


def check(to):
    same = again = 0
    for f in score_files():
        out = to / f.relative_to(DATA)
        old, new = read(f), read(out) if out.exists() else {}
        if new and note(f).exists():
            now = json.loads(note(out).read_text()) if note(out).exists() else {}
            if now != json.loads(note(f).read_text()) | dict(solved=True):
                raise SystemExit(f'The note of {out} is missing, or it states other rows, predictors, configurations or the default solver.')
        for k, v in old.items():
            if k not in new:
                raise SystemExit(f'{out} has no scores for {k}.')
            if regression(k):
                again += 1
            elif np.array_equal(v, new[k]):
                same += 1
            else:
                raise SystemExit(f'{out} has other scores for {k}.')
    print(f'{same} sets of scores of the other methods are the same, {again} regressions were fitted again')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--to', type=Path, required=True)
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    (check if a.check else prepare)(a.to)


if __name__ == '__main__':
    main()
