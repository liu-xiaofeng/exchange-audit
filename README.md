# Exchange audit

**An audit of what changes when one prediction model replaces another at a fixed number of places**

Many clinical prediction models decide who gets something scarce: a follow-up visit, a scan, a place in a care program. When such a model is replaced, its successor is judged by average accuracy. That does not show how many people gain or lose a place, whether they would do so again if the models were developed on other patients, or whether the cases gained are the ones the program is for.

The exchange audit answers these questions at a fixed number of places. This repository holds

- **`exchange_audit`**, a small tool that audits your own models from a CSV file of scores (Python standard library only), and
- **`study/`**, the analysis of the paper: 10 prediction tasks from 9 sources, with logistic regression replaced by boosted trees, a residual network, a Transformer and a tabular foundation model.

![The exchange audit: the places that change hands when one model replaces another, both models developed twice to see which changes recur, two sets of future cases that every pair of lists fits equally well, and the seven counts of cases that tell them apart](docs/overview.png)

## Audit your own models

```bash
pip install git+https://github.com/liu-xiaofeng/exchange-audit
exchange-audit --capacity 0.2 scores.csv
```

**With one score per model**, for example for a purchased model, `scores.csv` has the columns `candidate`, `stratum`, `outcome`, `reference` and `new`. The audit reports how many places move, and the cases gained and lost. Leave the outcome blank for people in whom it is not recorded; they still competed for the places.

**With both models developed twice**, on two disjoint halves of the development data, it also shows which moves recur. Score the same evaluation participants with all four models and use the columns `reference_1`, `new_1`, `reference_2` and `new_2`. Give one file per split:

```bash
exchange-audit --capacity 0.2 split1.csv split2.csv
```

If the new method were interchangeable with the current one, moves that recur and moves that reverse would be equally frequent on average. An excess of the first over the second therefore points to a systematic preference of the new method for some people over others. In a single split it can arise by chance, and the splits of one development sample are not independent; [docs/tool.md](docs/tool.md#reading-the-recurrence) says what makes the evidence stronger. The excess describes the exchange as a whole and does not mark single moves as systematic. Three invented examples in [`examples/`](examples) have the same counts of places and cases. In the first the same people move again, in the second other people move, and in the third the move is reversed. [docs/tool.md](docs/tool.md) describes every column and output.

The output also has the share of the cases on the current list who lose their place, and seven numbers of cases from which readers can check the cases gained and lost by the recurring moves. `--table` adds the number of people by their change on the two halves.

## See it on public data

This downloads SUPPORT2, develops both methods on the halves of 10 splits and runs the audit. It takes less than a minute on a CPU.

```bash
git clone https://github.com/liu-xiaofeng/exchange-audit && cd exchange-audit
pip install -r requirements.txt
python -m examples.support2
```

```
Boosting replaces logistic regression in SUPPORT2, 3,587 evaluation patients, 717 places
  places that change hands       370 of 1,000
  moves that recur                25%
  moves that reverse               9%
  recurring moves               41.4 deaths among those who gain a place twice, 39.9 among those who lose it twice
```

## Main findings

| Topic | Result | Tables |
|---|---|---|
| Places moved and cases gained | A median of 221 of 1,000 places, for a net gain of 3.7 cases (40 replacements) | [`results/replacement`](results/replacement) |
| Cases on the current list who lose their place | A median of 14% (3% to 31%) | [`displaced_cases.csv`](results/replacement/displaced_cases.csv) |
| Moves that recur when both models are developed on other participants | A median of 24% of the moves recur and 5% reverse. In the first split of every task more moves recurred than reversed in all nine independent sources, for each of the four methods | [`recurrence.csv`](results/recurrence/recurrence.csv), [`sources.csv`](results/recurrence/sources.csv) |
| Recurring moves in the exchange of the models developed on all data | These models make a median of 76% of the recurring moves as well, against 31% of the moves of one half only. In an average split, the recurring moves are a median of 19% of this exchange, and more than half of it only in hospital stays (50% to 61%) | [`full_development.csv`](results/recurrence/full_development.csv) |
| Cases brought by the recurring moves | They need not add cases. Developed on halves, the same foundation model moved about 26% of places in dementia follow-up and in hospital stays. The recurring moves brought −0.1 net cases per 1,000 places in the first, among people with a recorded outcome, and 15.0 in the second | [`intervals.csv`](results/recurrence/intervals.csv) |
| Lists compared in pairs | They are not enough. In all 40 replacements the tables of every pair, kept by outcome and allocation group, leave open whether the recurring moves gain or lose cases. They still do so in 36 when the tables are also kept by sex or gender, in 30 with third of age as well, and in 34 with the number of people with each pattern of the four lists instead. Six counts of cases give the net number: those on both current lists, on both new lists and on each of the four sets of three lists. A seventh, the cases on all four, gives the gains and the losses | [`pairs_of_lists.csv`](results/recurrence/pairs_of_lists.csv), [`seven_counts_splits.csv`](results/recurrence/seven_counts_splits.csv) |
| Recorded outcomes of the people who lose a place | Often missing. Of 11,571 people eligible at 18 memory clinics, 8,578 (74%) had no diagnosis recorded at 5 years. When a Transformer replaced the regression for all of them, within clinical stages, people without a diagnosis held 79% of the places lost on both halves. Of the people on both lists of the regression, 18% of those without and 17% of those with a diagnosis lost their place twice (difference 1.2 percentage points, 95% CI −4.5 to 7.4). This difference was clearly above 0 in two of 12 combinations of method and allocation rule | [`nacc_unrecorded.csv`](results/nacc_unrecorded.csv), [`all_eligible.csv`](results/recurrence/all_eligible.csv) |
| Purpose of the program | The cases gained need not be the intended ones. Of those 15.0 net cases, 13.4 were people admitted only to give birth. With only the stays from July to December counted, they were 4.5 when the models had been trained on the whole year and 0.9 when they had been trained on these months (difference −3.6, 95% CI −5.9 to −1.8). The net number of cases with another stay did not clearly change, but fewer places changed hands on both halves (107 instead of 175 per 1,000 were gained twice). People with another stay held 9.5 instead of 11.2 of the places gained twice, not clearly fewer but a larger percentage (8.9% instead of 6.4%, and 11.6% instead of 6.8% in a later sample). The tables of every two of the eight lists of each split leave open whether this percentage rose or fell: they agree with changes from −3.1 to 9.5 points and, in the later sample, from −1.8 to 12.0 | [`recurring_by_reason.csv`](results/meps/recurring_by_reason.csv), [`later_window_contrasts.csv`](results/meps/later_window_contrasts.csv), [`later_window_pairs_pooled.csv`](results/meps/later_window_pairs_pooled.csv) |
| Another training outcome instead of another method | Over the whole year, training the current regression on the other stays reached 972 instead of 905 of 1,729 people, 3.2 percentage points more than changing the algorithm. From July to December neither change had a clear advantage | [`july_contrasts.csv`](results/meps/july_contrasts.csv) |
| People who lose their place repeatedly | With the models of two separate sets of years, this retraining took the place of 45 people with a stay other than for birth both times, 44 of them women. Of the 96 who gained a place both times, 84 were men. With training and evaluation from July to December, retraining reached 511 instead of 490 of 929 people, 52 more men and 31 fewer women. Of the 36 who lost their place, 24 also lost it both times with the models of the two sets of years. Of these, 23 were women, among them 16 of the 29 women aged 18 to 44 on both lists before. In a later sample five of 10 lost it both times | [`same_people.csv`](results/meps/same_people.csv), [`group_pairs.csv`](results/meps/group_pairs.csv) |
| Transfers of places between groups | The largest net transfer in a replacement was a median of 2.0% of all places by sex or gender, 2.0% by age and 1.1% by race or ethnicity | [`places_by_group.csv`](results/replacement/places_by_group.csv) |

`make test` recomputes these numbers from the released tables.

## Reproduce the paper

| Command | Purpose | Needs |
|---|---|---|
| `make paper` | Draws the figures and writes the tables and Source Data to `output/` | this repository |
| `make data` | Downloads the 5 public sources and builds their task files | internet access |
| `make fit` | Fits every model on all development data, on refits and on halves | GPU, TabICLv2 weights |
| `make audit` | Runs every audit and writes `results/` | the fitted models |
| `make solved` | Repeats the fits and audits with the two regressions solved to convergence | the fitted models |
| `make verify` | Checks the stored comparisons with exact rational arithmetic | the fitted models |

One task can be run alone, for example `make data-support2 fit-support_mort audit-recurrence-support_mort`. Its results go to `data/intermediate/parts/`.

NACC, A4 and LEARN, HABS-HD and IDEAS are available from their studies under data use agreements. The scripts that build the task files of the last three are included, and the NACC file is described. [docs/data.md](docs/data.md) says where each source comes from and what the task files look like. The analysis was run with Python 3.12 and the versions in [requirements.txt](requirements.txt).

## Layout

```
exchange_audit/     the stand-alone tool
examples/           three invented examples, and the audit of SUPPORT2 from download to result
study/              the analysis of the paper
  tasks/              source tables → one task file each
  models/             the fixed model configurations, fits on all data and on halves
  audit/              places moved, recurrence, pooling, sensitivity analyses
  meps/               reasons for hospital stays, training outcomes, the later survey panel
  simulation/         the recurrence in a synthetic population
  figures/, report/   figures, tables, Source Data
results/            aggregate tables behind every figure and table, and Source_Data.xlsx
docs/               the tool and the data
tests/
```

[study/README.md](study/README.md) names the scripts behind every figure and table.

No individual-level record, score or fitted model is included.

## Citation

See [CITATION.cff](CITATION.cff). The code is released under the [MIT license](LICENSE).
