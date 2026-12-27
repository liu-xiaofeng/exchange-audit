"""The audit from public data to result, on a CPU: gradient boosting replaces logistic regression in SUPPORT2.

    python -m examples.support2 [--splits 10]

Death by day 180 among seriously ill inpatients, 20% of places within diagnosis and decade of age. The script downloads
SUPPORT2, builds the task file of the paper, develops both methods on the 2 halves of every split and hands the 4 lists to
the stand-alone tool. With 10 splits the shares are those of the paper (results/recurrence/recurrence.csv).
"""
import argparse

from exchange_audit import compare, summarize
from study.models.fit_halves import halves
from study.models.zoo import FIT, load_task
from study.paths import TASKS
from study.tasks import support2

CAPACITY = 0.20


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--splits', type=int, default=10)
    n = p.parse_args().splits
    if not (TASKS / 'support_mort.pkl').exists():
        support2.main()
    frame, meta = load_task('support_mort')
    columns, dev, test = meta['feature_sets']['full'], frame[frame.split == 'dev'], frame[frame.split == 'test']
    categorical, y = [c for c in meta['categorical'] if c in columns], dev.y.to_numpy()
    counts = []
    for split in range(1, n + 1):
        lists = []                                   # reference and new method on half 1, then on half 2
        for h, rows in enumerate(halves(y, split)):
            for method in ('logistic', 'boost'):
                score = FIT[method](dev.iloc[rows][columns].reset_index(drop=True), y[rows], test[columns], categorical,
                                    seed=10 * split + h, split_seed=380000 + 10 * split + h)
                lists.append(score.astype('float32').tolist())
        counts.append(compare(test.y.tolist(), test.group.tolist(), lists, CAPACITY)[1])
        print(f'split {split} of {n}', flush=True)
    s = summarize(counts)
    places = CAPACITY * len(test)
    print(f"""
Boosting replaces logistic regression in SUPPORT2, {len(test):,} evaluation patients, {places:,.0f} places
  places that change hands      {1000 * s['mean_moved'] / places:4.0f} of 1,000
  moves that recur              {s['same_pct_of_moved']:4.0f}%
  moves that reverse            {s['opposite_pct_of_moved']:4.0f}%
  recurring moves               {s['recurring_cases_gained']:4.1f} deaths among those who gain a place twice, {s['recurring_cases_lost']:.1f} among those who lose it twice""")


if __name__ == '__main__':
    main()
