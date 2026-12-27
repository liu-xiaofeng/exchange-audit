"""MEPS: sensitivity of the results on training outcome and childbirth.

    python -m study.meps.sensitivity [--draws 2000] [--refits 1000] [--parts methods spline ranks refits]

methods  the people who lose, or gain, a place with the models of both calendar periods when each method is trained on the
         target instead of any stay, by sex and for women aged 18 to 44 (6 methods); and whether those who lose a place twice
         also lose it with the models developed on all panels
spline   the net cases of the 4 methods, divided into only stays to give birth and target cases, against the spline regression
ranks    how far the ranks on the 2 original lists explain the overlap of the 2 groups of women who lose a place
refits   linear logistic regression fitted again to redrawn sampling units of the development panels, evaluation sample fixed
20% capacity in a single list of all adults. Aggregate outputs only: results/meps/by_method.csv, against_spline.csv, ranks.csv and
redrawn_units.csv.
"""
import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import numpy as np
import pandas as pd

from study.audit.core import Ranked, resampling_weights
from study.meps.refit import TASK, panels, stored
from study.meps.same_people import COUNTS, follow
from study.meps.sex_and_age import ALPHA, ERAS, LIMIT
from study.meps.training_outcome import METHODS, SAMPLES, sample
from study.models.zoo import FIT, load_task
from study.paths import DATA, RESULTS

OUTCOMES = ('any', 'other')


def people(name):
    """Target cases, sex, age and sampling unit of an evaluation sample, and its rows in the scores of the 2 periods."""
    y, names, cluster, stored = sample(name, 'stored')
    frame, _ = load_task('meps_admit')
    test = frame[frame.split == 'test'].reset_index(drop=True)
    t = test if name == SAMPLES[0] else pd.read_pickle(DATA / 'tasks' / 'meps_p24.pkl')
    part = slice(0, len(test)) if name == SAMPLES[0] else slice(len(test), None)
    assert len(t) == len(y)
    return dict(target=y[:, names.index('target')], birth=y[:, names.index('birth')], women=t.x_female.to_numpy() == 1,
                young=t.x_age.to_numpy(float) < LIMIT, cluster=cluster, stored=stored, part=part)


def period_scores():
    return stored('era')


def lists(q, part, method):
    n = len(range(*part.indices(len(next(iter(q.values()))))))
    return [Ranked(q[f'{e}|{o}|{method}'][part], np.zeros(n, int)).invite(ALPHA) for e in ERAS for o in OUTCOMES]


def by_method(name):
    s, q, rows = people(name), period_scores(), []
    for m in ('logistic', 'logistic_rcs', *METHODS):
        z = follow(*lists(q, s['part'], m)) * s['target']
        old, new = (Ranked(s['stored'][(o, m)], np.zeros(len(s['target']), int)).invite(ALPHA) for o in OUTCOMES)
        full = np.clip(old - new, 0, None) * s['target']                    # loses a place when both are developed on all panels
        for group, keep in (('all', slice(None)), ('women', s['women']), ('women 18-44', s['women'] & s['young']), ('men', ~s['women'])):
            rows.append(dict(sample=name, model=m, group=group, **dict(zip(COUNTS, z[:, keep].sum(1))),
                             lost_full=full[keep].sum(), lost_both_and_full=np.minimum(z[3], full)[keep].sum()))
    return rows


def against_spline(job):
    """The same columns for the linear and for the spline reference."""
    name, draws = job
    s = people(name)
    n = len(s['target'])
    r = {m: Ranked(s['stored'][('any', m)], np.zeros(n, int)) for m in ('logistic', 'logistic_rcs', *METHODS)}
    Y = np.stack([s['birth'], s['target'], s['birth'] + s['target']], 1).astype(float)
    rng, store = np.random.default_rng(37), []
    for k in range(0, draws, 50):
        w = resampling_weights(n, min(50, draws - k), rng, s['cluster']).astype(float)
        u = {m: v.invite(ALPHA, w) for m, v in r.items()}
        store.append((w @ Y, {(ref, m): (w * (u[m] - u[ref])) @ Y for ref in ('logistic', 'logistic_rcs') for m in METHODS}))
    cases = np.concatenate([c for c, _ in store])
    u, rows = {m: v.invite(ALPHA) for m, v in r.items()}, []
    for ref in ('logistic', 'logistic_rcs'):
        for m in METHODS:
            d, z = u[m] - u[ref], np.concatenate([q[ref, m] for _, q in store])
            up, down = np.clip(d, 0, None) @ Y, np.clip(-d, 0, None) @ Y
            row = dict(sample=name, reference=ref, model=m, moved=np.clip(d, 0, None).sum(), new_birth=up[0], new_target=up[1], old_birth=down[0], old_target=down[1],
                       net_birth=up[0] - down[0], net_target=up[1] - down[1], birth_share=(up[0] - down[0]) / (up[2] - down[2]))
            for label, point, v in (('birth_minus_target', d @ Y[:, 0] - d @ Y[:, 1], z[:, 0] - z[:, 1]), ('capture_any', 100 * d @ Y[:, 2] / Y[:, 2].sum(), 100 * z[:, 2] / cases[:, 2]),
                                    ('capture_target', 100 * d @ Y[:, 1] / Y[:, 1].sum(), 100 * z[:, 1] / cases[:, 1])):
                row.update({label: point, label + '_lo': np.quantile(v, 0.025), label + '_hi': np.quantile(v, 0.975)})
            rows.append(row)
    return rows


def ranks(name):
    """Expected overlap of the 2 losing groups if they were independent, overall and within bins of rank on both original lists."""
    s, q = people(name), period_scores()
    a1, b1, a2, b2 = lists(q, s['part'], 'logistic')
    z = follow(a1, b1, a2, b2)
    keep = (s['target'] * s['women'] * s['young'] * z[0]) > 0
    first, second, both = z[1, keep], z[2, keep], z[3, keep]
    place = [pd.Series(-q[f'{e}|any|logistic'][s['part']]).rank(method='first').to_numpy()[keep] / len(a1) for e in ERAS]
    rows = []
    for width in (0.20, 0.10, 0.05, 0.04, 0.02):
        code = pd.Series(list(zip(*(np.ceil(np.round(v / width, 9)).astype(int) for v in place))))
        g = pd.DataFrame(dict(code=code, first=first, second=second)).groupby('code')
        expected = float((g['first'].sum() * g['second'].sum() / g.size()).sum())
        rows.append(dict(sample=name, women=int(keep.sum()), lost_first=first.sum(), lost_second=second.sum(), lost_both=both.sum(),
                         rank_lost_twice_first=100 * np.median(place[0][both > 0]), rank_lost_twice_second=100 * np.median(place[1][both > 0]),
                         rank_others_first=100 * np.median(place[0][both == 0]), rank_others_second=100 * np.median(place[1][both == 0]),
                         bin_width_percent=100 * width, bins=len(g), expected_both=expected))
    return rows


class Refit:
    """Everything a worker needs, loaded once."""
    data = None


def refit(i):
    if Refit.data is None:
        warnings.filterwarnings('ignore', category=FutureWarning)
        frames = {o: load_task(TASK[o]) for o in OUTCOMES}
        frame, meta = frames['any']
        cols = meta['feature_sets']['full']
        cat = [c for c in meta.get('categorical', []) if c in cols]
        panel = panels(frame)
        new = pd.read_pickle(DATA / 'tasks' / 'meps_p24.pkl')
        x = pd.concat([frame.loc[(frame.split == 'test').to_numpy(), cols], new[cols]], ignore_index=True)
        rows = [np.flatnonzero((panel >= lo) & (panel <= hi)) for lo, hi in ((13, 16), (18, 21))]
        unit = frame.cluster.to_numpy()
        ids = np.unique(unit[np.concatenate(rows)])
        q = period_scores()
        s = {n: people(n) for n in SAMPLES}
        base = {n: follow(*lists(q, s[n]['part'], 'logistic'))[3] for n in SAMPLES}
        Refit.data = frame[cols], cat, {o: frames[o][0].y.to_numpy() for o in OUTCOMES}, x, rows, np.searchsorted(ids, unit).clip(0, len(ids) - 1), len(ids), s, base
    X, cat, y, x, rows, code, k, s, base = Refit.data
    times = np.ones(k, int) if i == 0 else np.random.default_rng(4500 + i).multinomial(k, np.full(k, 1 / k))
    scores = {}
    for e, r in zip(ERAS, rows):
        r = np.repeat(r, times[code[r]])
        d = X.iloc[r].reset_index(drop=True)
        for o in OUTCOMES:
            scores[f'{e}|{o}|logistic'] = FIT['logistic'](d, y[o][r], x, cat, seed=0).astype(np.float32)
    out = []
    for n in SAMPLES:
        v = s[n]
        z = follow(*lists(scores, v['part'], 'logistic'))
        if i == 0:
            assert np.allclose(z[3], base[n], atol=1e-6)
        q = z * v['target']
        young = v['women'] & v['young']
        out.append(dict(sample=n, draw=i, units=k, women_on_both=q[0, v['women']].sum(), women_lost_twice=q[3, v['women']].sum(),
                        men_on_both=q[0, ~v['women']].sum(), men_lost_twice=q[3, ~v['women']].sum(), women_gained_twice=q[7, v['women']].sum(),
                        men_gained_twice=q[7, ~v['women']].sum(), young_lost_twice=q[3, young].sum(),
                        young_lost_twice_as_before=(np.minimum(z[3], base[n]) * v['target'])[young].sum()))
    return out


def summarize(d):
    d = d.assign(women_rate=100 * d.women_lost_twice / d.women_on_both, men_rate=100 * d.men_lost_twice / d.men_on_both)
    d['rate_difference'] = d.women_rate - d.men_rate
    rows = []
    for n, x in d.groupby('sample', sort=False):
        z = x[x.draw > 0]
        r = dict(sample=n, units=int(x.units.iloc[0]), draws=len(z), women_rate_higher=int((z.rate_difference > 0).sum()),
                 more_men_gain_twice=int((z.men_gained_twice > z.women_gained_twice).sum()))
        for k in x.columns.drop(['sample', 'draw', 'units']):
            r.update({k: float(x[k][x.draw == 0].iloc[0]), k + '_median': z[k].median(), k + '_p05': z[k].quantile(0.05), k + '_p95': z[k].quantile(0.95)})
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--draws', type=int, default=2000)
    p.add_argument('--refits', type=int, default=1000)
    p.add_argument('--parts', nargs='*', default=['methods', 'spline', 'ranks', 'refits'])
    p.add_argument('--workers', type=int, default=12)
    a = p.parse_args()
    pd.set_option('display.width', 250)
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = {}
        if 'methods' in a.parts:
            jobs['by_method'] = ex.map(by_method, SAMPLES)
        if 'spline' in a.parts:
            jobs['against_spline'] = ex.map(against_spline, [(n, a.draws) for n in SAMPLES])
        if 'ranks' in a.parts:
            jobs['ranks'] = ex.map(ranks, SAMPLES)
        if 'refits' in a.parts:
            jobs['redrawn_units'] = ex.map(refit, range(a.refits + 1), chunksize=5)
        for name, rows in jobs.items():
            d = pd.DataFrame(sum(rows, []))
            d = summarize(d) if name == 'redrawn_units' else d
            d.to_csv(RESULTS / f'meps/{name}.csv', index=False)
            print(name)
            print((d.T if name == 'redrawn_units' else d.round(2)).to_string(), flush=True)


if __name__ == '__main__':
    main()
