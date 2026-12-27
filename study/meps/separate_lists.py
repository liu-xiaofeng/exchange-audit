"""MEPS with one list for each evaluation panel. Aggregate outputs only.

    python -m study.meps.separate_lists [--draws 2000]

Panels 22 and 23 have the outcome years 2018 and 2019 and share one list in the main analysis. Here 20% of places are
allocated within each panel, with the same fitted models. Writes results/meps/separate_lists.csv, one row per rule.
"""
import argparse
import os

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '4')
import numpy as np
import pandas as pd

from study.audit.core import Ranked, resampling_weights
from study.audit.intervals import directed
from study.meps.refit import panels
from study.meps.same_people import follow
from study.meps.sensitivity import METHODS, OUTCOMES, people, period_scores
from study.meps.sex_and_age import ALPHA, ERAS
from study.meps.training_outcome import SAMPLES
from study.models.fit_halves import SPLITS
from study.models.rows import load
from study.models.zoo import load_task
from study.paths import DATA, RESULTS


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    s, q = people(SAMPLES[0]), period_scores()
    frame, _ = load_task('meps_admit')
    panel = panels(frame)[(frame.split == 'test').to_numpy()]
    assert set(panel) == {22, 23}
    half = load((DATA / 'scores_halves').glob('meps_admit.*.part.npz'), frame[frame.split == 'test'].reset_index(drop=True))
    target, any_ = s['target'].astype(float), (s['target'] + s['birth']).astype(float)
    young, old = s['women'] & s['young'], s['women'] & ~s['young']
    rows = []
    for rule, g in (('one list', np.zeros(len(panel), int)), ('one list per panel', panel)):
        r = {k: Ranked(v, g) for k, v in s['stored'].items()}
        u = {k: v.invite(ALPHA) for k, v in r.items()}
        ref, new = u['any', 'logistic'], u['other', 'logistic']
        rng, done, boot = np.random.default_rng(37), 0, []
        while done < a.draws:
            w = resampling_weights(len(panel), 50, rng, s['cluster']).astype(float)
            done += len(w)
            boot.append(100 * ((w * (r['other', 'logistic'].invite(ALPHA, w) - r['any', 'logistic'].invite(ALPHA, w))) @ target) / (w @ target))
        lo, hi = np.quantile(np.concatenate(boot), [0.025, 0.975])
        birth = [((u['any', m] - ref) @ s['birth']) / ((u['any', m] - ref) @ any_) for m in METHODS]
        tot = np.zeros(6)
        for k in range(1, SPLITS + 1):
            a1, b1, a2, b2 = (Ranked(half[f'{m}|{k}|{h}|main'], g).invite(ALPHA) for h in (0, 1) for m in ('logistic', 'tabicl'))
            up, down, opp = directed(a1, b1, a2, b2)
            tot += [(np.abs(b1 - a1) + np.abs(b2 - a2)).sum() / 4, (up + down).sum() / 2, opp.sum() / 2, any_ @ up, any_ @ down, a1.sum()]
        z = follow(*(Ranked(q[f'{e}|{o}|logistic'][s['part']], g).invite(ALPHA) for e in ERAS for o in OUTCOMES)) * target
        rows.append(dict(rule=rule, places=ref.sum(), places_22=ref[panel == 22].sum(), target_cases=target.sum(), reached_any=ref @ target, reached_target=new @ target,
                         capture=100 * (new - ref) @ target / target.sum(), capture_lo=lo, capture_hi=hi, birth_share_min=100 * min(birth), birth_share_max=100 * max(birth),
                         tabicl_moved=100 * tot[0] / tot[5], tabicl_same=100 * tot[1] / tot[0], tabicl_opposite=100 * tot[2] / tot[0], tabicl_net=1000 * (tot[3] - tot[4]) / tot[5],
                         young_on_both=z[0, young].sum(), young_lost_first=z[1, young].sum(), young_lost_second=z[2, young].sum(), young_lost_both=z[3, young].sum(),
                         women_on_both=z[0, s['women']].sum(), women_lost_both=z[3, s['women']].sum(), men_on_both=z[0, ~s['women']].sum(), men_lost_both=z[3, ~s['women']].sum(),
                         old_before=ref[old] @ target[old], old_after=new[old] @ target[old], old_gained_both=z[7, old].sum(), old_lost_both=z[3, old].sum()))
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / 'meps/separate_lists.csv', index=False)
    print(d.round(3).T.to_string(header=False))


if __name__ == '__main__':
    main()
