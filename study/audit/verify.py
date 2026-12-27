"""Independent check of the exchange audit with exact rational arithmetic (exact.py).

    python -m study.audit.verify [--tasks ...]

For every task and every main comparison at each capacity, the share of places moved, the cases gained
and lost and the net change from the stored table must equal the exact values. Prints counts only.
"""
import argparse

import pandas as pd

from study.audit.exact import compare
from study.audit.replacement import scores
from study.models.zoo import load_task
from study.paths import RESULTS


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tasks', nargs='*')
    a = p.parse_args()
    primary = pd.read_csv(RESULTS / 'replacement/primary.csv')
    worst, checked = 0.0, 0
    for task in (a.tasks or sorted(primary.task.unique())):
        frame, _ = load_task(task)
        t = frame[frame.split == 'test'].reset_index(drop=True)
        s = scores(task)
        every = primary[primary.task == task]
        rows = every[every.kind != 'algorithm_mean']
        exact_net = {}
        for r in rows.itertuples():
            new, ref = s[f'{r.set_new}|{r.model_new}|0'], s[f'{r.set_ref}|{r.model_ref}|0']
            exact = compare(t.y.to_numpy(float), t.group.to_numpy(), new, ref, capacity=str(r.alpha))
            exact_net[r.alpha, r.set_new, r.model_new, r.model_ref] = float(exact['net'])
            for mine, theirs in ((r.gain, exact['gain']), (r.loss, exact['loss']), (r.net, exact['net']),
                                 (r.share, exact['share']), (r.places, exact['slots'])):
                worst = max(worst, abs(mine - theirs))
            assert abs(r.people_up - exact['up']) < 1e-6 and abs(r.people_down - exact['down']) < 1e-6
            assert abs(r.cases_changed - exact['affected']) < 1e-6
            checked += 1
        # the joint mean of the 4 algorithm replacements equals the mean of their exact values
        for r in every[every.kind == 'algorithm_mean'].itertuples():
            four = [exact_net[r.alpha, r.set_new, m, r.model_ref] for m in ('boost', 'resnet', 'transformer', 'tabicl')]
            worst = max(worst, abs(r.net - sum(four) / 4), abs(r.capture_diff - sum(four) / 4 / r.cases))
            checked += 1
        print(task, len(every), 'comparisons agree', flush=True)
    assert worst < 1e-6, worst
    print('checked', checked, 'comparisons; largest absolute difference', f'{worst:.2e}')


if __name__ == '__main__':
    main()
