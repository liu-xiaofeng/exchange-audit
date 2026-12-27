# The analysis

Every step runs as a module from the repository root, for example `python -m study.audit.recurrence`. The [Makefile](../Makefile) holds the order. Aggregate tables go to [`results/`](../results). Task files, scores and working tables stay in the data folder ([docs/data.md](../docs/data.md)). All analyses are exploratory, and intervals are not adjusted for multiplicity.

## From a topic to its scripts

The figures of the paper combine the panels of `figures/draw.py`, which draws one figure per topic. `python -m study.figures.draw recurrence` draws one of them.

| Topic | Drawn by | Computed by |
|---|---|---|
| The audit, both models developed twice, and the seven counts | `figures/draw.py`: `exchange_audit` | drawings; the counts come from `audit/describe.py` |
| The five models | `figures/draw.py`: `five_models` | drawings only |
| 40 replacements: places moved, cases gained and lost | `figures/draw.py`: `places_and_cases`, `forty_replacements`, `tasks_by_model` | `audit/replacement.py`, `audit/pooling.py` |
| Every comparison, and the difference in AUC | `figures/capture_differences.py`, `figures/auc.py` | `audit/pooling.py` |
| One replacement in NACC, at every capacity | `figures/one_replacement.py` | `audit/replacement.py`, `audit/capacity_curve.py` |
| Moves that recur, also with less similar development samples | `figures/draw.py`: `recurrence`, `second_sample` | `audit/recurrence.py`, `audit/cross_method.py`, `audit/separate_units.py`, `audit/intervals.py`, `audit/pool_recurrence.py`, `meps/periods.py` |
| Uncertainty of the recurrence, and the method that is ahead on two halves | `figures/intervals.py`, `figures/paired_results.py` | `audit/intervals.py`, `audit/recurrence.py` |
| Cases gained and lost by the recurring moves, and what pairs of lists leave open | `figures/draw.py`: `recurring_cases` | `audit/intervals.py`, `audit/pairs_of_lists.py`, `audit/three_lists.py` |
| People without a recorded outcome | `figures/draw.py`: `unrecorded_outcomes` | `audit/candidate_pool.py`, `audit/pool_recurrence.py`; `results/nacc_unrecorded.csv` was counted from the NACC release while the cohort was built |
| Hospital stays: reasons for the stays gained with two training periods, a new training outcome, and places gained and lost | `figures/draw.py`: `hospital_stays` | `meps/panel24.py`, `meps/recurring_by_reason.py`, `meps/later_window.py`, `meps/window_pairs.py`, `meps/training_outcome.py`, `meps/july.py`, `meps/same_people.py`, `meps/group_pairs.py` |
| Added predictors | `figures/added_predictors.py` | `audit/yields.py`, `audit/added_predictors.py` |
| Meaning of the recurrence | `figures/simulation.py` | `simulation/preference.py` |
| Participants, calibration, cases who lose their place, the seven counts | `report/tables.py` | `audit/describe.py` |
| Transfers of places between groups | `report/tables.py`: `who_moves` | `audit/replacement.py`, with `audit/attributes.py` for the groups of NACC |
| The other tables, one file per topic in `output/tables/` | `report/tables.py` | the modules above, and `tasks/`, `audit/redrawn_centers.py`, `audit/convergence.py`, `meps/checks.py`, `meps/sensitivity.py`, `meps/time_window.py`, `meps/separate_lists.py`, `meps/sex_and_age.py` |
| Numbers in the text only | | `audit/sources.py`, `audit/pairs_with_shared_places.py`, `meps/scoring_order.py`, `simulation/precision.py` |
| Source Data | `report/source_data.py`, with the list of its sheets in `report/sheets.csv` | all of `results/` |

## The core

- `audit/core.py` turns scores into places. `Ranked(score, stratum).invite(capacity)` gives every person's chance of a place, with ties and fractional places shared, and accepts resampling weights, so a bootstrap draw needs no new sort.
- `audit/recurrence.py` compares the four lists of a split.
- `audit/exact.py` computes the same exchange in rational arithmetic. `audit/verify.py` compares it with the stored results.
- `models/zoo.py` holds one fixed configuration per method: `logistic`, `logistic_rcs` (restricted cubic splines), `boost`, `boost_cv` (tuned), `resnet`, `transformer` and `tabicl` (TabICLv2).
- `models/rows.py` writes a note beside every score file with a digest of its rows, their order, the predictors, the coding of categories and the model configurations. A fitting script that finds a file with another note, or without one, stops. Every script that reads stored scores does so through `rows.load`, which compares the note with the rows at hand. It stops when they differ, when the note is missing and when two files hold different scores for the same fit.
- `models/fit.py` fits on all development participants and on bootstrap resamples, `models/fit_halves.py` on the halves. `audit/redrawn_centers.py` and `meps/sensitivity.py` draw the development sample again and refit.

## Repeating the fits exactly

Every fit has a fixed seed. With the versions in [requirements.txt](../requirements.txt) and on the same machine, refits returned the stored scores. TabICLv2 is an exception in the hospital-stay task: five of 20 repeated fits on halves gave a slightly different list, by at most 0.9% of the places (`meps/scoring_order.py`). Leave `OMP_NUM_THREADS` and its relatives unset, so that every fit uses the number of threads of the paper: two for the random halves (`models/fit_halves.py`) and four for the other fits. With another number, logistic regression stops at a slightly different point. This can move places between people whose scores are almost equal, most easily in tasks with many correlated predictors. Another processor or GPU can cause differences of the same kind.

## Regressions solved to convergence

The default solver of scikit-learn stops before the exact solution. With `EXCHANGE_AUDIT_SOLVED=1` both regressions are solved by Newton steps in double precision, and the number of threads no longer matters. A fit stops with an error if a component of the gradient stays above 1e-10 per participant. `make solved` repeats the paper with them in a second data folder, `data_solved/` unless `SOLVED` names another:

1. `python -m study.models.solved_folder --to data_solved` links the task files, copies the scores of the other methods and copies the three tables that `make data` writes to `results/`. It leaves out the scores of `logistic` and `logistic_rcs`.
2. `make fit` and then `make audit` run with `EXCHANGE_AUDIT_SOLVED=1`, and with `EXCHANGE_AUDIT_DATA` and `EXCHANGE_AUDIT_RESULTS` set to the second folder and its `results/`. Of the stored scores only those of the two regressions are fitted again. Three supplementary analyses keep no scores and fit the other methods again as well: `audit/candidate_pool.py`, `audit/added_predictors.py` and `audit/boosting_rows.py`.
3. `python -m study.models.solved_folder --to data_solved --check` stops unless every regression has been fitted again with the other solver, on the same rows and predictors, and every other score is the same in both folders.
4. `python -m study.audit.convergence --data data_solved --results data_solved/results` writes the comparison to `results/replacement/`.
