"""Meaning of the 2 recurrences. A synthetic population; no study data.

Candidates have a shared score x and a stable trait v. The reference ranks by x plus an error, the new method by
x plus a stable preference for v plus an error of its own; the errors are drawn anew on each development half. The
variance of the difference between the 2 scores is fixed at V, and rho is the part of it that is the stable preference:
    preference sd = sqrt(rho V),  error sd of each score = sqrt((1 - rho) V / 2).
Outcome risk: either v is unrelated to the outcome, or it adds to the log-odds with the weight the new method gives it.
Writes results/simulation/preference.csv.
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from study.paths import RESULTS

N, ALPHA, REPS = 200_000, 0.20, 5


def top(score):
    u = np.zeros(len(score))
    u[np.argpartition(-score, int(ALPHA * len(score)))[:int(ALPHA * len(score))]] = 1.0
    return u


def lists(x, v, err, rho, V):
    pref, sd = np.sqrt(rho * V), np.sqrt((1 - rho) * V / 2)
    return [(top(x + sd * err[h][0]), top(x + pref * v + sd * err[h][1])) for h in (0, 1)]


def main():
    rng = np.random.default_rng(41)
    draw = lambda: (1.25 * rng.normal(size=N), rng.normal(size=N), rng.normal(size=(2, 2, N)))
    pops = [draw() for _ in range(REPS)]
    # V is set so that a change of method moves 23% of places when nothing about it is stable, as in the median comparison
    share = lambda V: np.mean([np.clip(b - a, 0, None).sum() for a, b in lists(*pops[0], 0.0, V)]) / (ALPHA * N) - 0.23
    V = brentq(share, 0.01, 4.0, xtol=1e-3)
    rows = []
    for rho in np.round(np.linspace(0, 1, 21), 2):
        for x, v, err in pops:
            (a1, b1), (a2, b2) = lists(x, v, err, rho, V)
            u, w = b1 - a1, b2 - a2
            K = ALPHA * N
            up, down, opp = (u > 0) & (w > 0), (u < 0) & (w < 0), u * w < 0
            moved = (np.abs(u) + np.abs(w)).sum() / (4 * K)
            row = dict(rho=rho, moved=moved, same=(up.sum() + down.sum()) / (2 * K), opposite=opp.sum() / (2 * K))
            for name, risk in (('unrelated', expit(-2.6 + x)), ('informative', expit(-2.6 + x + np.sqrt(rho * V) * v))):
                row[f'recurring_net_{name}'] = 1000 * (risk[up].sum() - risk[down].sum()) / K
                row[f'net_{name}'] = 1000 * ((risk * u).sum() + (risk * w).sum()) / (2 * K)
            rows.append(row)
    d = pd.DataFrame(rows).groupby('rho', as_index=False).mean()
    d['same_share'], d['opposite_share'] = 100 * d.same / d.moved, 100 * d.opposite / d.moved
    d.to_csv(RESULTS / 'simulation/preference.csv', index=False)
    print('V', round(V, 3))
    print(d.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
