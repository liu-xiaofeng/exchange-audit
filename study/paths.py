"""Folders that the analysis reads and writes.

Individual-level files never enter the repository. They live in the folder named by EXCHANGE_AUDIT_DATA (default: data/,
which git ignores). Aggregate tables go to results/, or to the folder named by EXCHANGE_AUDIT_RESULTS.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get('EXCHANGE_AUDIT_DATA', ROOT / 'data'))
RESULTS = Path(os.environ.get('EXCHANGE_AUDIT_RESULTS', ROOT / 'results'))
TASKS = DATA / 'tasks'                # one file per prediction task, one row per person
NACC = DATA / 'cohorts' / 'nacc_baseline.pkl'      # everyone eligible in NACC, with or without a recorded outcome
WORK = DATA / 'intermediate'          # large tables, and tables with very small groups, that are not released

for _folder in ('replacement', 'recurrence', 'meps', 'simulation'):
    (RESULTS / _folder).mkdir(parents=True, exist_ok=True)
