# Data

No individual-level data are part of this repository. The analysis looks for them in the folder named by `EXCHANGE_AUDIT_DATA` (default `data/`, which git ignores).

## Public sources

`make data` downloads these files, checks their SHA-256 values and builds the task files. Please read the terms of each source first.

| Task | Source | Script |
|---|---|---|
| `support_mort` | SUPPORT2, [Vanderbilt University Department of Biostatistics](https://hbiostat.org/data) | `study/tasks/support2.py` |
| `gusto_mort` | GUSTO-I, [Vanderbilt University Department of Biostatistics](https://hbiostat.org/data) | `study/tasks/gusto.py` |
| `diab_readmit` | [Diabetes 130-US hospitals](https://archive.ics.uci.edu/dataset/296), UCI Machine Learning Repository | `study/tasks/diabetes.py` |
| `nhanes_mort` | [NHANES](https://wwwn.cdc.gov/nchs/nhanes/) 1999 to 2014 and the [2019 public-use linked mortality files](https://www.cdc.gov/nchs/linked-data/mortality-files/index.html), NCHS | `study/tasks/nhanes.py` |
| `meps_admit`, `meps_other`, Panel 24 | [MEPS](https://meps.ahrq.gov) longitudinal files of panels 13 to 24 and inpatient event files 2009 to 2020, AHRQ | `study/tasks/meps*.py` |

## Sources under a data use agreement

| Task | Source | Access | Script |
|---|---|---|---|
| `nacc_dem`, `nacc_faq` | National Alzheimer's Coordinating Center | [NACC Data Front Door](https://www.naccdata.org/data-front-door) | none, see below |
| `a4_amyloid` | A4 and LEARN studies | [A4 study data](https://www.a4studydata.org) | `study/tasks/a4.py` |
| `habshd_amyloid` | Health and Aging Brain Study–Health Disparities | [Institute for Translational Research, UNT Health](https://www.unthealth.edu/institute-for-translational-research) | `study/tasks/habshd.py` |
| `ideas_amyloid` | Imaging Dementia–Evidence for Amyloid Scanning | [Image and Data Archive, LONI](https://ida.loni.usc.edu/login.jsp?project=IDEAS) | `study/tasks/ideas.py` |

The cohorts, outcomes and predictors are defined in the supplement of the paper. With access to the records, put the tables of a study in the folder below, with one download of each table, and run `make data-a4`, `make data-habshd` or `make data-ideas`. The scripts write the task files and print counts only. [`results/tasks.csv`](../results/tasks.csv) gives the participants and cases that each file should hold.

| Folder | Tables |
|---|---|
| `<data>/controlled/a4` | `A4_<table>_PRV2_*.csv` for the tables SUBJINFO, REGISTRY, PTDEMOG, PETVADATA, MMSE, COGLOGIC, COGDIGIT, COGFCSR16, SPPACC, CFI, CFISP, FAMHXPAR and FAMHXSIB |
| `<data>/controlled/habshd` | The clinical tables `<table>_*.csv` for interviewdemographics, residence, mmse, consensuscdr, dx, gds, totals, trails, dsst and genomics, the plasma values `RP_HD_7_Biomarkers.xlsx`, and the scans `HABS_HD_RP_8_FBB_PET_data_BraskieLab_20260501.xlsx` |
| `<data>/controlled/ideas` | `IDEAS_ORIGINAL_DATA_*.csv` |

For NACC, write a task file in the format below, and every later step runs unchanged. Two choices do not follow from the records alone: 2,508 participants of our earlier work were left out, and the 28 centers of that work formed the development sample. These lists are not part of the repository, so a cohort built without them has the same definitions and other participants.

`study/audit/candidate_pool.py`, `study/audit/pool_recurrence.py`, `study/audit/describe.py` and, for the two NACC tasks, `study/audit/replacement.py` also read `<data>/cohorts/nacc_baseline.pkl`, a pandas pickle with one row for each NACC participant who was eligible at baseline, whether or not the outcome was recorded:

| Column | Content |
|---|---|
| `site` | Center |
| `new_site` | True for the evaluation centers |
| `age`, `female`, `education` | Age and years of education at baseline, and 1 for women |
| `dx0` | Baseline diagnosis, 0 normal cognition, 1 impairment without dementia, 2 dementia |
| `x` | CDR-SB score at baseline |
| `mmse0`, `moca0`, `faq0` | MMSE, MoCA and FAQ scores at baseline, NaN for missing |
| `dem60`, `faq60` | Dementia (0 or 1) and FAQ score at 5 years, NaN when not recorded |
| `follow_up` | Why the diagnosis at 5 years is not recorded: `died` by the end of the window, `open` when the window ends after the last visit of the release, `later` with a later visit only, `none` without a visit in the window or after it. Any other value when it is recorded. Without this column, `pool_recurrence.py` does not divide the places lost twice by reason |
| `race` | `White`, `Black`, `Hispanic` (of any race), `Asian` or `Other or multiple` at the first visit, NaN when not recorded. It describes the participants and the transfers of places between groups |

The rows with a recorded outcome have to stand in the order of `nacc_dem.pkl` and `nacc_faq.pkl`; the scripts check this. [`results/nacc_unrecorded.csv`](../results/nacc_unrecorded.csv) divides the 8,578 participants of these centers without a recorded outcome by the reason.

## Task files

`<data>/tasks/<task>.pkl` is a pandas pickle with one row per person.

| Column | Content |
|---|---|
| `y` | Outcome, 0 or 1 |
| `split` | `dev` or `test` |
| `group` | Integer stratum within which places are allocated, 0 for a single list |
| `cluster` | Resampling unit (center, practice, sampling unit), or −1 |
| `attr_age`, `attr_sex`, `attr_race` | Sex or gender, age, and race or ethnicity as the source records them, for the analysis of places by group. Race and ethnicity are never predictors. `attr_race` is empty in the NACC files, whose groups come from `nacc_baseline.pkl`, and in GUSTO-I, which does not record it |
| `x_<name>` | Predictors as floats, NaN for missing. Categorical predictors are integer codes |
| `aux_<name>` | Columns that one later analysis needs and no model sees. `habshd_amyloid` has `aux_lag_months`, the calendar months from the linked clinical visit to the scan (0 for the same month) |

`<task>.json` next to it holds `feature_sets` (ordered, nested lists of predictors, usually `base` and `full`), `categorical`, the participant flow and the source files.

## TabICLv2 weights

The study uses `tabicl` 2.1.0 with the frozen classifier of 12 February 2026 in Safetensors format ([general-forecast/tabicl-v2-classifier](https://huggingface.co/general-forecast/tabicl-v2-classifier), a conversion of the [official checkpoint](https://huggingface.co/jingang/TabICL)). Save the file as `<data>/weights/tabicl-v2-classifier.safetensors` or point `TABICL_WEIGHTS` to it. Its SHA-256 value is checked before use.

## Released files

`results/` holds aggregates only: counts, shares, differences and intervals. Transfers of places between groups are released for the comparisons of the paper. The full table is written to `<data>/intermediate` because some of its groups hold only a few people.
