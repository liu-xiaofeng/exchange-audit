# The `exchange-audit` tool

The tool compares the current model with a new one when a fixed number of places is available. It needs Python 3.9 or later and nothing else.

```bash
exchange-audit --capacity 0.4 examples/same.csv        # or: python -m exchange_audit ...
```

## The three examples

Five invented people compete for two places. All but A are cases. In every file the change of method moves one place on each half and adds no case, and developing either model again moves one place. These counts cannot tell the files apart.

| File | First half | Second half | Moves that recur | Moves that reverse |
|---|---|---|---:|---:|
| `same.csv` | AB to AC | BD to CD | 100% | 0% |
| `different.csv` | AB to AC | AD to AE | 0% | 0% |
| `opposite.csv` | AB to AC | AC to AB | 0% | 100% |

## Input

| Column | Meaning |
|---|---|
| `candidate` | Key that is unique within the file |
| `stratum` | Group within which places are allocated (one value for a single list) |
| `outcome` | 1 for a case, 0 otherwise, blank when it is not recorded. The column may be left out: places are then counted without cases |
| `reference`, `new` | **Two lists.** Scores of the current and the new model |
| `reference_1`, `new_1` | **Four lists.** Scores of the two models developed on the first half |
| `reference_2`, `new_2` | Scores of the two models developed on the second half |

Both models have to be developed on each half. If one fixed list stands in for the current model on both halves, nobody can move in opposite ways, whatever the new model does. The tool refuses such a file. If the scores differ but the two lists of a model are the same, the output carries a note.

People without a recorded outcome should stay in the file. They competed for the places, and without them other people would seem to be invited. They are not counted as cases, and the places that they gain or lose are reported next to the cases. The true net number of cases then lies between `net_cases` minus `unrecorded_lost` and `net_cases` plus `unrecorded_gained`.

Higher scores are served first. Every stratum receives capacity times its size in expected places, and people tied at the cut-off share what is left. Only totals are printed.

### A group of people, or one kind of case

To count the cases of one group, such as women aged 45 or older, or of one kind, such as stays other than childbirth, keep everybody in the file with the same strata and scores and change only `outcome`: 1 for a case of the group, blank for someone in the group whose outcome is not recorded, and 0 for everybody else. Fields that count cases then refer to the group, and fields that count places still refer to the whole list. Removing the other people, or putting the group in `stratum`, would answer another question, because the group would then compete for places of its own.

## Output

| Field | Meaning |
|---|---|
| `exchange`, `halves` | Places moved, cases gained, lost and net, and net cases per 100 places moved. `cases_on_reference` and `cases_on_new` are the cases on the two lists, and `cases_lost_pct` is the share of the first who lose their place |
| `redeveloped_reference`, `redeveloped_new` | Places that move when the same model is developed on the other half |
| `same_pct_of_moved`, `opposite_pct_of_moved` | Share of the moves on one half that the other half repeats or reverses. Over several splits these are ratios of sums |
| `recurring_gain_weight`, `recurring_loss_weight` | Places gained, and places lost, on both halves. They need not be equal |
| `recurring_cases_gained`, `recurring_cases_lost`, `recurring_net_contribution` | The cases among these people |
| `cases_on_both_reference`, `cases_on_both_new`, `cases_on_both_new_and_reference_1`, `cases_on_both_new_and_reference_2`, `cases_on_both_reference_and_new_1`, `cases_on_both_reference_and_new_2`, `cases_on_all_four` | Seven numbers of cases, each on several lists at once. The first six give the recurring net cases. With the seventh the cases gained and the cases lost follow as well |
| `outcome_not_recorded`, `unrecorded_gained`, `unrecorded_lost`, `recurring_unrecorded_gained`, `recurring_unrecorded_lost` | Present when some outcomes are blank: the number of these people, and the places that they gain or lose, on one half and on both |
| `distance_contrast`, `product_contrast` | Moves that recur minus moves that reverse, in places, and the same quantity from the products of the changes in invitation probability |
| `table` | Present with `--table`: people by their change on the first and on the second half |
| `notes` | Present when the current or the new model gives the same list on both halves, so that no place can move in opposite ways |

### Seven numbers of cases

The cases who gain a place on both halves are the cases on both new lists, minus those who are also on the first current list, minus those who are also on the second, plus those on all four. The cases who lose a place on both halves follow in the same way from the current lists. Numbers of cases on every pair of lists are not enough. Whoever reports the seven numbers lets readers check the gains and the losses, and no individual record has to be shared.

### A table of the changes

`--table` adds the number of people by their change on the two halves:

```bash
exchange-audit --capacity 0.4 --table examples/same.csv
```

`table["cases"]["gain"]["loss"]` holds the cases who gain a place on the first half and lose it on the second. There is one table for the cases, one for the others and, when some outcomes are blank, one for the people without a recorded outcome. Without any outcome there is a single table, `all`. Everybody in the file is counted in one of the nine cells, and people who share a place count in parts. A cell can stand for very few people, so check the terms of your data before you share it.

## Reading the recurrence

The two shares are equal on average when the methods are interchangeable, but they are not zero: unrelated changes also coincide by chance. In one split the first can exceed the second by chance.

The excess of the first over the second describes the models at hand. Its mean over independent development samples is zero when the methods are interchangeable, so an excess points to a systematic preference of the new method for some people over others. How sure this is depends on the development samples:

- The splits of one sample reuse its participants. Ten splits with an excess are not ten independent results.
- An interval from resampled evaluation participants holds the fitted models fixed. It shows how the excess varies with the people evaluated and does not test whether the methods are interchangeable. The tool gives no interval; `study/audit/intervals.py` shows how the paper computes one.
- Stronger evidence comes from independent sources, because a single split of interchangeable methods gives an excess with a probability of at most one half. `study/audit/sources.py` counts the signs in the nine sources of the paper. Development samples that are drawn again help as well (`study/audit/redrawn_centers.py`).

An excess does not say why a person is favored, and a recurring move need not add a case: compare `recurring_cases_gained` with `recurring_cases_lost`. Their difference depends on the case rates of the places gained and lost, and also on how many places are gained and lost twice (`recurring_gain_weight`, `recurring_loss_weight`).

The two contrasts are equal when all places are whole. When people share places, `product_contrast` compares the mean chance of each person, and `distance_contrast` also responds to how that chance varies. The supplement of the paper gives both expectations.

## From Python

```python
from exchange_audit import audit, changes_table, compare, recurring_cases, summarize

# outcomes and strata: one entry per person; four lists of scores in the order
# reference on half 1, new on half 1, reference on half 2, new on half 2
halves, counts = compare(outcomes, strata, [ref_1, new_1, ref_2, new_2], capacity=0.2)
summary = summarize([counts])          # one entry per split

recurring_cases(counts)                # cases gained, lost and net on both halves, from the seven numbers of cases alone
changes_table(outcomes, strata, [ref_1, new_1, ref_2, new_2], capacity=0.2)
audit(["split1.csv", "split2.csv"], capacity=0.2, table=True)      # what the command prints, as a dictionary
```

As in the command, every person needs four finite scores and an outcome of 0, 1 or `None` (not recorded; NaN is read in the same way). Lists, arrays and columns of a table are read row by row, so row *i* has to be the same person in all of them. Columns that carry an index, as in pandas, are refused when their indexes differ. Everybody needs a stratum. When no outcome is recorded, all numbers of cases are left out. `compare` warns when one of the models has the same list on both halves, because no place can then move in opposite ways.
