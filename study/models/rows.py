"""The rows that stored scores belong to.

Scores are stored without identifiers, by the position of a person in the task table. The fitting scripts skip a fit that is already
stored. If the table had been put in another order in between, a score would go to the wrong person and nothing would show it. The
scripts therefore write a note beside every score file, with a digest of the development rows, of the evaluation rows (values and
order), of the predictor sets and the coding of categories, and of the model configurations. They stop when a stored file and its
note do not match the data at hand. The audits read scores with load(), which stops at other rows, at another order of the rows, at
a score file without a note and at 2 files with different scores for the same fit. To read a file without a note nevertheless, when
it is known from elsewhere that its rows are right, set EXCHANGE_AUDIT_UNCHECKED=1.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

CONFIGURATIONS = Path(__file__).with_name('zoo.py')


def digest(frame):
    """SHA-256 of the column names and of every value, in the order of the rows."""
    h = hashlib.sha256(repr([str(c) for c in frame.columns]).encode())
    h.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return h.hexdigest()


def note(path):
    return path.with_name(path.name + '.rows.json')


def bind(path, development, evaluation, **setup):
    """Call before the first fit of a score file. Stops if the file holds scores of other rows, of another `setup` (what else decides a
    fit: the predictors and which of them are categories) or of other configurations."""
    now = dict(development=digest(development), evaluation=digest(evaluation),
               setup=hashlib.sha256(json.dumps(setup, sort_keys=True).encode()).hexdigest(),
               configurations=hashlib.sha256(CONFIGURATIONS.read_bytes()).hexdigest(), solved=os.environ.get('EXCHANGE_AUDIT_SOLVED') == '1')
    if path.exists():
        if not note(path).exists():
            raise SystemExit(f'{path} has no record of the rows that its scores belong to. Move it away and fit again.')
        old = json.loads(note(path).read_text())
        changed = [k for k in now if old.get(k) != now[k]]
        if changed:
            raise SystemExit(f'{path} was written with other {" and ".join(changed)}. Move it away and fit again.')
    note(path).write_text(json.dumps(now, indent=1))


def check(paths, evaluation, development=None):
    """Stops if a score file was written for other evaluation rows, or for the same rows in another order, and if it has no note. Give
    `development` as well when the file also holds scores of the rows in it."""
    now = dict(evaluation=digest(evaluation)) | ({} if development is None else dict(development=digest(development)))
    for path in paths:
        if not note(path).exists():
            if os.environ.get('EXCHANGE_AUDIT_UNCHECKED') == '1':
                continue
            raise SystemExit(f'{path} has no record of the rows that its scores belong to. Fit again (study/models/rows.py).')
        old = json.loads(note(path).read_text())
        if any(old[k] != v for k, v in now.items()):
            raise SystemExit(f'{path} holds scores of other rows, or of the same rows in another order. Fit again.')


def load(paths, evaluation, development=None):
    """The checked scores of one or more files, by key. A single array (.npy) takes its key from the name of the file. Stops if 2 files
    have different scores under the same key, as an old file beside a new one can."""
    paths, out = sorted(paths), {}
    check(paths, evaluation, development)
    for path in paths:
        if path.suffix == '.npy':
            new = {path.name.removesuffix('.npy'): np.load(path)}
        else:
            with np.load(path) as q:
                new = {k: q[k] for k in q.files}
        for k in out.keys() & new.keys():
            if not np.array_equal(out[k], new[k]):
                raise SystemExit(f'{path} and another file have different scores for {k}. Move the old file away.')
        out |= new
    return out
