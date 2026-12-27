"""The model zoo. One fixed configuration for every task.

Each fit_* function receives development predictors and outcomes plus evaluation predictors and
returns evaluation scores on the log-odds scale. Only the order of scores is used downstream.
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from study.paths import DATA, TASKS

MODELS = ('logistic', 'boost', 'resnet', 'transformer', 'tabicl')
NET_SEEDS = (33173, 33241, 33331)
LEARNING_RATE = {'transformer': 7e-4, 'resnet': 1e-3}
warnings.filterwarnings('ignore', message="'C' was deprecated", category=FutureWarning)    # scikit-learn 1.10


def stopping_split(n, seed, groups=None, share=0.15):
    """Rows held out for early stopping.

    In a bootstrap resample the split is made on distinct participants, so that copies of
    one participant never sit on both sides. Without duplicates this is a random split of rows.
    """
    rng = np.random.default_rng(seed)
    if groups is None or len(np.unique(groups)) == n:
        order = rng.permutation(n)
        cut = int(round(share * n))
        return order[cut:], order[:cut]
    ids = rng.permutation(np.unique(groups))
    held = np.isin(groups, ids[:int(round(share * len(ids)))])
    return np.flatnonzero(~held), np.flatnonzero(held)


class Prep:
    """Encodings estimated on the development rows only."""

    def __init__(self, x, categorical):
        self.cols = list(x.columns)
        self.cat = [c for c in self.cols if c in set(categorical)]
        self.num = [c for c in self.cols if c not in set(categorical)]
        xn = x[self.num].to_numpy(dtype=float)
        if not np.isfinite(xn).any(0).all():
            raise ValueError('a predictor is entirely missing in the development rows')
        self.median = np.nanmedian(xn, axis=0)
        self.mean = np.nanmean(xn, axis=0)
        self.sd = np.nanstd(xn, axis=0)
        self.sd[self.sd < 1e-10] = 1.0
        filled = np.where(np.isnan(xn), self.median, xn)
        self.fmean, self.fsd = filled.mean(0), filled.std(0)
        self.fsd[self.fsd < 1e-10] = 1.0
        self.has_missing = np.isnan(xn).any(0)
        self.levels = {}
        for c in self.cat:
            v = x[c].dropna()
            share = v.value_counts(normalize=True)
            self.levels[c] = [k for k in share.index[:30] if share[k] >= 0.005]
        self.cat_missing = {c: bool(x[c].isna().any()) for c in self.cat}

    def _onehot(self, x):
        parts = []
        for c in self.cat:
            v = x[c].to_numpy(dtype=float)
            parts += [(v == k).astype(np.float32) for k in self.levels[c]]
            if self.cat_missing[c]:
                parts.append(np.isnan(v).astype(np.float32))
        return np.column_stack(parts) if parts else np.zeros((len(x), 0), np.float32)

    def linear(self, x):
        xn = x[self.num].to_numpy(dtype=float)
        miss = np.isnan(xn)
        z = (np.where(miss, self.median, xn) - self.fmean) / self.fsd
        return np.column_stack([z, miss[:, self.has_missing].astype(float), self._onehot(x)]).astype(np.float32)

    def neural(self, x):
        """Standardized values with 0 for missing, and the matching missingness mask."""
        xn = x[self.num].to_numpy(dtype=float)
        miss = np.isnan(xn)
        z = np.clip((xn - self.mean) / self.sd, -5.0, 5.0)
        z[miss] = 0.0
        hot = self._onehot(x)
        values = np.column_stack([z, hot]).astype(np.float32)
        mask = np.column_stack([miss, np.zeros_like(hot)]).astype(np.float32)
        return values, mask

    def tree(self, x):
        out = x[self.num + self.cat].to_numpy(dtype=float).copy()
        for j, c in enumerate(self.cat, start=len(self.num)):
            v = out[:, j]
            code = np.full(len(v), float(len(self.levels[c])))     # pooled rare levels
            for k, level in enumerate(self.levels[c]):
                code[v == level] = k
            code[np.isnan(v)] = np.nan
            out[:, j] = code
        flags = np.r_[np.zeros(len(self.num), bool), np.ones(len(self.cat), bool)]
        return out, flags


def regression(x, y, max_iter):
    """L2-penalized logistic regression with the default solver and tolerance of scikit-learn, as in the paper.

    The default stops a little before the solution. With EXCHANGE_AUDIT_SOLVED=1 both regressions are solved by Newton steps in
    double precision (study/audit/convergence.py shows the difference that this makes).
    """
    from sklearn.linear_model import LogisticRegression
    if os.environ.get('EXCHANGE_AUDIT_SOLVED') == '1':
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        model = LogisticRegression(C=1.0, solver='newton-cholesky', tol=1e-10, max_iter=200).fit(x, y)
        off = model.predict_proba(x)[:, 1] - y
        gradient = max(np.abs(x.T @ off + model.coef_[0]).max(), abs(off.sum())) / len(y)
        if gradient > 1.001e-10:
            raise ArithmeticError(f'the regression is not solved: a component of the gradient is {gradient:.1e} per participant')
        return model
    return LogisticRegression(C=1.0, max_iter=max_iter).fit(x, y)


def fit_logistic(xd, yd, xt, categorical, seed=0, **_):
    prep = Prep(xd, categorical)
    model = regression(prep.linear(xd), yd, 5000)
    return model.decision_function(prep.linear(xt))


def _rcs(x, knots):
    """Restricted cubic spline basis: the variable and len(knots) - 2 nonlinear terms."""
    k = np.asarray(knots, float)
    cube = lambda v: np.clip(v, 0, None) ** 3
    out = [x]
    for j in range(len(k) - 2):
        out.append((cube(x - k[j]) - cube(x - k[-2]) * (k[-1] - k[j]) / (k[-1] - k[-2])
                    + cube(x - k[-1]) * (k[-2] - k[j]) / (k[-1] - k[-2])) / (k[-1] - k[0]) ** 2)
    return np.column_stack(out)


def fit_logistic_rcs(xd, yd, xt, categorical, seed=0, **_):
    """Logistic regression with splines for continuous predictors and sex by age."""
    prep = Prep(xd, categorical)
    xn = xd[prep.num].to_numpy(dtype=float)
    knots = {}
    for j, c in enumerate(prep.num):
        v = xn[:, j][~np.isnan(xn[:, j])]
        if len(np.unique(v)) >= 10:
            q = np.quantile(v, [0.05, 0.35, 0.65, 0.95])
            if (np.diff(q) > 0).all():
                knots[c] = q
    age = next((c for c in ('x_age', 'x_age_band_mid') if c in prep.num), None)
    sex = 'x_female' if 'x_female' in prep.num else None

    def design(x):
        a = x[prep.num].to_numpy(dtype=float)
        miss = np.isnan(a)
        a = np.where(miss, prep.median, a)
        parts, terms = [], {}
        for j, c in enumerate(prep.num):
            terms[c] = _rcs(a[:, j], knots[c]) if c in knots else a[:, [j]]
            parts.append(terms[c])
        if age and sex:
            parts.append(terms[age] * terms[sex])
        return np.column_stack(parts + [miss[:, prep.has_missing].astype(float), prep._onehot(x)])

    a, b = design(xd), design(xt)
    mean, sd = a.mean(0), a.std(0)
    sd[sd < 1e-10] = 1.0
    model = regression((a - mean) / sd, yd, 10000)
    return model.decision_function((b - mean) / sd)


def fit_boost(xd, yd, xt, categorical, seed=0, groups=None, split_seed=None, **_):
    from sklearn.ensemble import HistGradientBoostingClassifier
    prep = Prep(xd, categorical)
    a, flags = prep.tree(xd)
    yd = np.asarray(yd)
    model = HistGradientBoostingClassifier(
        learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=25, l2_regularization=2.0, max_iter=1000,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=seed,
        categorical_features=flags if flags.any() else None)
    if split_seed is None and (groups is None or len(np.unique(groups)) == len(yd)):
        model.fit(a, yd)                      # internal random 15% of rows
    else:
        train, held = stopping_split(len(yd), seed if split_seed is None else split_seed, groups)
        model.fit(a[train], yd[train], X_val=a[held], y_val=yd[held])
    return model.decision_function(prep.tree(xt)[0])


def _build(kind, width):
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 192), nn.GELU(), nn.Dropout(0.15),
                                      nn.Linear(192, 96), nn.Dropout(0.15))

        def forward(self, x):
            return x + self.body(x)

    class ResNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(2 * width, 96), Block(), Block(), Block(), nn.LayerNorm(96),
                                     nn.Linear(96, 1))

        def forward(self, values, mask):
            return self.net(torch.cat([values, mask], 1)).squeeze(-1)

    class Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.randn(width, 32) * 0.1)
            self.offset = nn.Parameter(torch.randn(width, 32) * 0.1)
            self.missing = nn.Parameter(torch.randn(width, 32) * 0.1)
            self.cls = nn.Parameter(torch.randn(1, 1, 32) * 0.1)
            layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.10, activation='gelu', batch_first=True,
                                               norm_first=True)
            self.layers = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.readout = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 1))

        def forward(self, values, mask):
            tokens = values.unsqueeze(-1) * self.scale + self.offset + mask.unsqueeze(-1) * self.missing
            h = self.layers(torch.cat([self.cls.expand(len(values), -1, -1), tokens], 1))
            return self.readout(h[:, 0]).squeeze(-1)

    return ResNet() if kind == 'resnet' else Transformer()


def _fit_net(kind, xd, yd, xt, categorical, seed=0, device='cuda:0', groups=None, split_seed=None, **_):
    import torch
    from torch.nn import functional as F
    prep = Prep(xd, categorical)
    vd, md = prep.neural(xd)
    vt, mt = prep.neural(xt)
    n = len(yd)
    train, val = stopping_split(n, seed if split_seed is None else split_seed, groups)
    dev = torch.device(device)
    to = lambda a: torch.as_tensor(a, device=dev)
    vd_, md_, yd_ = to(vd), to(md), to(np.asarray(yd, np.float32))
    vt_, mt_ = to(vt), to(mt)
    val_, train_ = to(val), to(train)
    batch = 1024 if n > 50000 else 256
    total = np.zeros(len(xt))

    @torch.inference_mode()
    def infer(net, v, m):
        net.eval()
        return torch.cat([net(v[i:i + 8192], m[i:i + 8192]) for i in range(0, len(v), 8192)])

    epochs = []
    for k, s in enumerate(NET_SEEDS):
        torch.manual_seed(s + 1000 * seed)
        gen = torch.Generator(device=dev).manual_seed(s + 1000 * seed)
        net = _build(kind, vd.shape[1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE[kind], weight_decay=1e-4)
        best, best_epoch, state = np.inf, 0, None
        for epoch in range(1, 101):
            net.train()
            perm = train_[torch.randperm(len(train_), generator=gen, device=dev)]
            for i in range(0, len(perm), batch):
                ix = perm[i:i + batch]
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(net(vd_[ix], md_[ix]), yd_[ix])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            v = float(F.binary_cross_entropy_with_logits(infer(net, vd_[val_], md_[val_]), yd_[val_]))
            if v < best - 1e-5:
                best, best_epoch = v, epoch
                state = {a: b.detach().clone() for a, b in net.state_dict().items()}
            if epoch - best_epoch >= 8:
                break
        net.load_state_dict(state)
        total += infer(net, vt_, mt_).double().cpu().numpy()
        epochs.append(best_epoch)
    return total / len(NET_SEEDS)


def fit_resnet(*a, **k):
    return _fit_net('resnet', *a, **k)


def fit_transformer(*a, **k):
    return _fit_net('transformer', *a, **k)


_TABICL = {}


def fit_tabicl(xd, yd, xt, categorical, seed=0, device='cuda:0', **_):
    """Frozen TabICLv2 classifier (12 February 2026 weights), development rows as context."""
    os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1')
    import hashlib
    import json
    import torch
    from safetensors import safe_open
    from scipy.special import logit
    from tabicl import TabICLClassifier
    from tabicl._model import TabICL

    path = Path(os.environ.get('TABICL_WEIGHTS', DATA / 'weights' / 'tabicl-v2-classifier.safetensors'))
    digest = '58f5fc1f276744f721974079c19d2f67efacc39083c54483fe3feba52297d253'

    class Local(TabICLClassifier):
        def _load_model(self):
            if 'ok' not in _TABICL:
                with path.open('rb') as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                        raise ValueError('unexpected tensor file')
                _TABICL['ok'] = True
            with safe_open(path, framework='pt', device='cpu') as source:
                self.model_config_ = json.loads(source.metadata()['config'])
                self.model_path_ = path
                self.model_ = TabICL(**self.model_config_)
                self.model_.load_state_dict({k: source.get_tensor(k) for k in source.keys()}, strict=True)
                self.model_.eval()

    prep = Prep(xd, categorical)
    a, b = prep.linear(xd), prep.linear(xt)
    yd = np.asarray(yd).astype(int)
    if len(a) > 50000:
        keep = np.random.default_rng(37 + seed).choice(len(a), 50000, replace=False)
        a, yd = a[keep], yd[keep]
    torch.manual_seed(31021 + seed)
    model = Local(model_path=path, allow_auto_download=False, n_estimators=4, batch_size=1,
                  random_state=31021 + seed, device=device, n_jobs=4)
    model.fit(a, yd)
    p = np.concatenate([model.predict_proba(b[i:i + 4096])[:, 1] for i in range(0, len(b), 4096)]).astype(float)
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


def fit_boost_cv(xd, yd, xt, categorical, seed=0, info=None, **_):
    """Boosting tuned by 5-fold cross-validated log loss on the development sample."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import log_loss
    prep = Prep(xd, categorical)
    a, flags = prep.tree(xd)
    rng = np.random.default_rng(370 + seed)
    grid = [(lr, leaves, leaf, l2) for lr in (0.03, 0.1) for leaves in (7, 15, 31) for leaf in (10, 25, 50)
            for l2 in (0.0, 2.0, 10.0)]
    def make(lr, leaves, leaf, l2):
        return HistGradientBoostingClassifier(
            learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=leaf, l2_regularization=l2, max_iter=1000,
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=seed,
            categorical_features=flags if flags.any() else None)

    losses = []
    for j in rng.choice(len(grid), 12, replace=False):
        p = cross_val_predict(make(*grid[j]), a, yd, cv=StratifiedKFold(5, shuffle=True, random_state=37),
                              method='predict_proba', n_jobs=5)[:, 1]
        losses.append((float(log_loss(yd, p)), tuple(grid[j])))
    best, chosen = min(losses, key=lambda t: t[0])
    if info is not None:
        info.update(chosen=dict(zip(('learning_rate', 'max_leaf_nodes', 'min_samples_leaf', 'l2'), chosen)),
                    loss=best, position=1 + [c for _, c in losses].index(chosen), last=losses[-1][1],
                    losses=[l for l, _ in losses])
    return make(*chosen).fit(a, yd).decision_function(prep.tree(xt)[0])


FIT = {'logistic': fit_logistic, 'boost': fit_boost, 'resnet': fit_resnet, 'transformer': fit_transformer,
       'tabicl': fit_tabicl, 'boost_cv': fit_boost_cv, 'logistic_rcs': fit_logistic_rcs}
REFITS = {'logistic': 10, 'boost': 10, 'resnet': 5, 'transformer': 5, 'tabicl': 5, 'boost_cv': 0, 'logistic_rcs': 10}


def load_task(name):
    import json
    frame = pd.read_pickle(TASKS / f'{name}.pkl')
    meta = json.loads((TASKS / f'{name}.json').read_text())
    return frame, meta
