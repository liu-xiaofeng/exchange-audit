"""Exchange audit under limited capacity: places moved, cases gained and lost, within-stratum AUC.

Everything depends on the order of scores inside each stratum. Ties share the remaining
places equally and count one half in the AUC. All functions accept resampling weights so
that a bootstrap draw needs no re-sorting. NumPy only.
"""
import numpy as np


class Ranked:
    """One model's scores sorted inside strata, prepared once and reused for every draw."""

    def __init__(self, score, group):
        s = np.asarray(score, dtype=float)
        g = np.asarray(group)
        if s.ndim != 1 or len(s) != len(g) or not np.isfinite(s).all():
            raise ValueError('one finite score per person is required')
        gid = np.unique(g, return_inverse=True)[1].ravel()
        self.n = len(s)
        self.order = np.lexsort((-s, gid))            # by stratum, then descending score
        gs, ss = gid[self.order], s[self.order]
        new_group = np.r_[True, gs[1:] != gs[:-1]]
        new_block = new_group | np.r_[True, ss[1:] != ss[:-1]]
        self.group_start = np.flatnonzero(new_group)
        self.block_start = np.flatnonzero(new_block)
        self.block_of = np.cumsum(new_block) - 1       # tie block of each sorted position
        self.group_of = np.cumsum(new_group) - 1       # stratum of each sorted position
        self.block_group = self.group_of[self.block_start]

    def _sorted(self, a):
        return np.asarray(a, dtype=float)[..., self.order]

    def invite(self, alpha, weight=None):
        """Invitation probability of every person, in the original order.

        weight: None, or an array (..., n) of resampling multiplicities.
        """
        w = np.ones(self.n) if weight is None else np.asarray(weight, dtype=float)
        ws = self._sorted(w)
        cum = np.cumsum(ws, axis=-1)
        before = cum - ws                              # weight ahead of each position
        group_before = before[..., self.group_start]   # weight ahead of each stratum
        block_before = before[..., self.block_start]
        block_weight = np.add.reduceat(ws, self.block_start, axis=-1)
        group_weight = np.add.reduceat(ws, self.group_start, axis=-1)
        higher = block_before - group_before[..., self.block_group]
        budget = alpha * group_weight[..., self.block_group]
        with np.errstate(divide='ignore', invalid='ignore'):
            u_block = np.clip((budget - higher) / block_weight, 0.0, 1.0)
        u_block = np.where(block_weight > 0, u_block, 0.0)
        out = np.empty_like(ws)
        out[..., self.order] = u_block[..., self.block_of]
        return out

    def auc(self, y, weight=None):
        """Pair-weighted within-stratum AUC with half credit for ties."""
        y = np.asarray(y, dtype=float)
        w = np.ones(self.n) if weight is None else np.asarray(weight, dtype=float)
        ws, ys = self._sorted(w), y[self.order]
        w1, w0 = ws * ys, ws * (1 - ys)
        cum0 = np.cumsum(w0, axis=-1)
        end = np.r_[self.block_start[1:], self.n] - 1  # last sorted position of each block
        block0_end = cum0[..., end]                    # controls up to the end of each block
        block0 = np.add.reduceat(w0, self.block_start, axis=-1)
        block1 = np.add.reduceat(w1, self.block_start, axis=-1)
        g_end = np.r_[self.group_start[1:], self.n] - 1
        group0_end = cum0[..., g_end]                  # controls up to the end of each stratum
        below = group0_end[..., self.block_group] - block0_end
        wins = (block1 * (below + 0.5 * block0)).sum(-1)
        group1 = np.add.reduceat(w1, self.group_start, axis=-1)
        group0 = np.add.reduceat(w0, self.group_start, axis=-1)
        pairs = (group1 * group0).sum(-1)
        return wins / pairs


def audit(y, new, ref, alpha, weight=None):
    """Paired comparison of 2 Ranked models. Returns arrays over the leading axes of weight."""
    y = np.asarray(y, dtype=float)
    w = np.ones(len(y)) if weight is None else np.asarray(weight, dtype=float)
    a, b = new.invite(alpha, weight), ref.invite(alpha, weight)
    d = a - b
    up, down = np.clip(d, 0, None), np.clip(-d, 0, None)
    places = (w * a).sum(-1)
    moved = (w * up).sum(-1)
    gain, loss = (w * y * up).sum(-1), (w * y * down).sum(-1)
    cases = (w * y).sum(-1)
    auc_new, auc_ref = new.auc(y, weight), ref.auc(y, weight)
    with np.errstate(divide='ignore', invalid='ignore'):
        exchange = np.where(moved > 0, (gain - loss) / moved, 0.0)
    tol = 1e-12
    return dict(n=w.sum(-1), cases=cases, places=places, moved=moved, share=moved / places,
                people_up=(w * (d > tol)).sum(-1), people_down=(w * (d < -tol)).sum(-1),
                cases_changed=(w * y * (np.abs(d) > tol)).sum(-1),
                gain=gain, loss=loss, net=gain - loss, capture_new=(w * y * a).sum(-1) / cases,
                capture_ref=(w * y * b).sum(-1) / cases, capture_diff=(gain - loss) / cases,
                exchange=exchange, auc_new=auc_new, auc_ref=auc_ref, auc_diff=auc_new - auc_ref)


def resampling_weights(n, draws, rng, cluster=None, stratum=None, chunk=None):
    """Bootstrap multiplicities, shape (draws, n).

    Without clusters: participants with replacement. With clusters: whole clusters with
    replacement. With clusters and survey strata: m - 1 of the m units of each stratum,
    scaled by m / (m - 1) (Rao and Wu); a stratum with 1 unit is kept as it is.
    """
    if cluster is None:
        return rng.multinomial(n, np.full(n, 1.0 / n), size=draws).astype(np.float32)
    cl = np.unique(np.asarray(cluster), return_inverse=True)[1].ravel()
    k = cl.max() + 1
    if stratum is None:
        counts = rng.multinomial(k, np.full(k, 1.0 / k), size=draws).astype(np.float32)
        return counts[:, cl]
    st = np.asarray(stratum)
    first = np.zeros(k, dtype=int)
    first[cl] = np.arange(n)
    unit_stratum = st[first]
    counts = np.ones((draws, k), dtype=np.float32)
    for s in np.unique(unit_stratum):
        units = np.flatnonzero(unit_stratum == s)
        m = len(units)
        if m > 1:
            c = rng.multinomial(m - 1, np.full(m, 1.0 / m), size=draws)
            counts[:, units] = c * (m / (m - 1))
    return counts[:, cl]


def interval(values, level=0.95):
    lo, hi = np.nanquantile(values, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return lo, hi


def bootstrap(y, models, pairs, alpha, draws=2000, seed=37, cluster=None, stratum=None, chunk=100):
    """Percentile intervals for every pair (new, ref) of the dict models = {name: Ranked}."""
    rng = np.random.default_rng(seed)
    keys = ('share', 'gain', 'loss', 'net', 'capture_diff', 'auc_diff', 'exchange', 'capture_new',
            'capture_ref', 'auc_new', 'auc_ref')
    store = {p: {k: [] for k in keys} for p in pairs}
    done = 0
    while done < draws:
        b = min(chunk, draws - done)
        w = resampling_weights(len(y), b, rng, cluster, stratum)
        for p in pairs:
            r = audit(y, models[p[0]], models[p[1]], alpha, w)
            for k in keys:
                store[p][k].append(r[k])
        done += b
    return {p: {k: np.concatenate(v) for k, v in s.items()} for p, s in store.items()}
