"""Two methods that rank by the same score with errors of different size. Synthetic population only.

The population, the capacity and V are those of study/simulation/preference.py. The reference has error variance f V and the
new method (1 - f) V, so that the variance of the difference between the 2 scores stays V; f = 0.5 is the case of
interchangeable methods. Neither method has a preference for any trait. Writes results/simulation/precision.csv.
"""

import numpy as np
import pandas as pd
from scipy.special import expit

from study.simulation.preference import ALPHA, N, REPS, top
from study.paths import RESULTS

V = 0.0
if __name__ == '__main__':
    from scipy.optimize import brentq
    rng = np.random.default_rng(41)
    pops = [(1.25 * rng.normal(size=N), rng.normal(size=N), rng.normal(size=(2, 2, N))) for _ in range(REPS)]
    lists = lambda x, err, f, V: [(top(x + np.sqrt(f * V) * err[h][0]), top(x + np.sqrt((1 - f) * V) * err[h][1])) for h in (0, 1)]
    share = lambda V: np.mean([np.clip(b - a, 0, None).sum() for a, b in lists(pops[0][0], pops[0][2], 0.5, V)]) / (ALPHA * N) - 0.23
    V = brentq(share, 0.01, 4.0, xtol=1e-3)
    rows = []
    for f in (0.5, 0.6, 2 / 3, 0.75, 0.8, 0.9, 1.0):
        for x, _, err in pops:
            (a1, b1), (a2, b2) = lists(x, err, f, V)
            u, w, risk, K = b1 - a1, b2 - a2, expit(-2.6 + x), ALPHA * N
            moved = (np.abs(u) + np.abs(w)).sum() / (4 * K)
            up, down = (u > 0) & (w > 0), (u < 0) & (w < 0)
            rows.append(dict(reference_error=f, moved=100 * moved, same_share=100 * (u * w > 0).sum() / (2 * K) / moved,
                             opposite_share=100 * (u * w < 0).sum() / (2 * K) / moved,
                             recurring_net_per1000=1000 * (risk[up].sum() - risk[down].sum()) / K,
                             net_per1000=1000 * (risk * (u + w)).sum() / (2 * K)))
    d = pd.DataFrame(rows).groupby('reference_error', as_index=False).mean()
    d.to_csv(RESULTS / 'simulation/precision.csv', index=False)
    print('V', round(V, 3)); print(d.round(2).to_string(index=False))
