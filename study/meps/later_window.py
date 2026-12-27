"""MEPS: the cases of the recurring moves under a later follow-up window.

    python -m study.meps.later_window --fit --outcome year --device cuda:0 [--part 0 2]
    python -m study.meps.later_window [--draws 2000]

The first-year information is complete only at the third interview, which falls in the outcome year. Linear logistic
regression and TabICLv2 are fitted to random halves of development panels 13 to 21 (10 splits, expenditure left out) with 3
outcomes, each used for training and evaluation:
  year   any stay in the outcome year (control: only the expenditure is left out)
  after  a stay that began after the month of the third interview
  late   a stay that began between July and December, among people whose third interview was by June
The lists of the first are also counted with the 2 later outcomes, without fitting again. Recurring cases per 1,000 places are
divided into people with only stays to give birth and people with another stay, for panels 22 and 23 in 1 list and with a list
for each panel, and for Panel 24. 20% capacity, 2,000 resamples of sampling units, fitted models fixed. For a later outcome,
training on it is compared with training on the whole year, with the same people, the same cases and the same resamples: the net
cases, the people who gain a place twice and who lose one twice, and the cases among them. For comparison, the cases among the
people who gain a place on a single half are given too. The months in which the births of the people who gain a place twice in
the main analysis began are counted as well.
Scores go to <data>/scores_window. Writes results/meps/later_window.csv, later_window_contrasts.csv, birth_months.csv and
later_window_people.csv.
Aggregate outputs only.
"""
import argparse
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '2')
import numpy as np
import pandas as pd

from study.audit.core import Ranked, resampling_weights
from study.audit.intervals import directed
from study.audit.recurrence import PRED
from study.meps.refit import EXPENDITURE
from study.meps.time_window import FOLDER, read
from study.meps.training_outcome import SAMPLES
from study.models.fit_halves import SPLITS, halves
from study.models.rows import bind, check, load
from study.models.zoo import FIT, load_task
from study.paths import DATA, RESULTS
from study.tasks import common as util
from study.tasks import meps as base
from study.tasks import meps_panel24 as p24
from study.tasks import meps_reasons as reasons

ALPHA, T = 0.20, RESULTS / 'meps'
FOLD = DATA / 'scores_window'
METHODS = ('logistic', 'tabicl')
OUTCOMES = ('year', 'after', 'late')
SETS = (('year', 'year'), ('year', 'after'), ('year', 'late'), ('after', 'after'), ('late', 'late'))      # trained on, counted with
EACH = SAMPLES[0] + ', a list for each'                            # 20% of the places in each of the 2 panels
LISTS = (SAMPLES[0], EACH, SAMPLES[1])


def stays(job):
    """Per eligible person of a panel, in the order of the task files: outcomes and the month of the first birth."""
    name, panel, year = job
    if panel == 24:
        events, people = (util.unzip(p24.archive_of(k), FOLDER / 'extracted') for k in ('h220d', 'h225'))
    else:
        events = next((FOLDER / 'events' / 'extracted').glob(f'{reasons.EVENTS[year + 1]}.*'))
        people = next((FOLDER / 'extracted').glob(f'{name}.*'))
    e = read(events, ['DUPERSID', 'PANEL', 'RSNINHOS', 'IPBEGYR', 'IPBEGMM'])
    d = read(people, ['DUPERSID', 'YEARIND', 'INSCPYR1', 'INSCPYR2', 'AGEY1X', 'SEX', 'IPDISY2', 'ENDRFM3', 'ENDRFY3'])
    d = d[(d.YEARIND == 1) & (d.INSCPYR1 == 1) & (d.INSCPYR2 == 1) & (d.AGEY1X >= 18) & (d.IPDISY2 >= 0)].sort_values('DUPERSID', kind='stable')
    known = (d.ENDRFY3 == year + 1) & d.ENDRFM3.between(1, 12)
    d = d.assign(month3=d.ENDRFM3.where(known))
    e = e[(e.PANEL == panel) & e.DUPERSID.isin(set(d.DUPERSID))].join(d.set_index('DUPERSID').month3, on='DUPERSID')
    assert len(e) == int(d.IPDISY2.sum()) and not (e.IPBEGMM > 12).any()
    begun, birth = e.IPBEGYR == year + 1, e.RSNINHOS == reasons.BIRTH
    windows = dict(year=pd.Series(True, e.index), after=begun & (e.IPBEGMM > e.month3), late=begun & (e.IPBEGMM > 6) & (e.month3 <= 6))
    out = dict(panel=panel, age=d.AGEY1X.to_numpy(), female=(d.SEX == 2).to_numpy())
    for k, v in windows.items():
        a, t = (d.DUPERSID.isin(set(e.DUPERSID[m])).to_numpy() for m in (v, v & ~birth))
        out |= {k: a, k + '_target': t, k + '_eligible': np.ones(len(d), bool) if k == 'year' else (known if k == 'after' else d.month3 <= 6).to_numpy()}
    first = e[birth & begun & (e.IPBEGMM > 0)].groupby('DUPERSID').IPBEGMM.min()
    out['birth_month'] = d.DUPERSID.map(first).fillna(0).to_numpy()              # 0: none, or it began before the outcome year
    return pd.DataFrame(out)


def everyone():
    """Outcomes, sampling units and predictors of all panels (13 to 24), checked against the stored task files."""
    jobs = [(n, p, y) for n, p, y, *_ in base.PANELS] + [('h225', 24, 2019)]
    with ProcessPoolExecutor(4) as ex:
        z = pd.concat(ex.map(stays, jobs), ignore_index=True)
    frame, meta = load_task('meps_admit')
    x = pd.concat([frame, pd.read_pickle(DATA / 'tasks' / 'meps_p24.pkl')], ignore_index=True)
    assert np.array_equal(z.age, x.x_age) and np.array_equal(z.female, x.x_female == 1) and np.array_equal(z.year, x.y == 1)
    assert np.array_equal(z.panel[:len(frame)] <= 21, frame.split == 'dev')
    q = np.load(DATA / 'aux' / 'meps_defs.npz')
    names = [str(k) for k in q['names']]
    for rows, key in ((z.panel.isin([22, 23]), 'old'), (z.panel == 24, 'p24')):
        for mine, stored in (('year', 'any'), ('year_target', 'target'), ('after_target', 'after3_target')):
            assert np.array_equal(z.loc[rows, mine], q[key][:, names.index(stored)] == 1)
    return z, x, meta


def fit(outcome, device, part, parts):
    z, x, meta = everyone()
    cols = [c for c in meta['feature_sets']['full'] if c != EXPENDITURE]
    cat = [c for c in meta.get('categorical', []) if c in cols]
    dev = np.flatnonzero((z.panel <= 21) & z[outcome + '_eligible'])
    y, new = z[outcome].to_numpy(int), x.loc[z.panel >= 22, cols].reset_index(drop=True)
    FOLD.mkdir(parents=True, exist_ok=True)
    both = pd.concat([z, x], axis=1)
    for i, (k, h) in enumerate((k, h) for k in range(1, SPLITS + 1) for h in (0, 1)):
        out = FOLD / f'{outcome}.{k}.{h}.npz'
        if i % parts != part:
            continue
        bind(out, both.iloc[dev], both[z.panel >= 22], predictors=cols, categorical=cat)
        s = dict(np.load(out)) if out.exists() else {}
        missing = [m for m in METHODS if m not in s]
        if not missing:
            continue
        rows, t0 = dev[halves(y[dev], k)[h]], time.time()
        s |= {m: FIT[m](x.loc[rows, cols].reset_index(drop=True), y[rows], new, cat, seed=10 * k + h, device=device).astype(np.float32) for m in missing}
        assert all(np.isfinite(v).all() for v in s.values())
        np.savez(out, **s)
        print(outcome, k, h, len(rows), int(y[rows].sum()), f'{time.time() - t0:.0f}s', flush=True)


def check_scores(z, x):
    check(FOLD.glob('*.npz'), pd.concat([z, x], axis=1)[z.panel >= 22])


def candidates(e, smp, counted):
    """Who competes in a sample, in which list, and who has a stay that counts (birth only, other stay)."""
    keep = ((e.panel == 24 if smp == SAMPLES[1] else e.panel < 24) & e[counted + '_eligible']).to_numpy()
    stratum = e.panel.to_numpy() if smp == EACH else np.zeros(len(e), int)
    return np.stack([e[counted] & ~e[counted + '_target'], e[counted + '_target']], 1), keep, stratum


def ranked(trained, k, keep, stratum):
    """Current model and new model on half 1, then on half 2."""
    r = []
    for h in (0, 1):
        with np.load(FOLD / f'{trained}.{k}.{h}.npz') as q:
            r += [Ranked(q[m][keep], stratum[keep]) for m in METHODS]
    return r


def count(job):
    """Per 1,000 places in 1 split: people, as draws x (gained twice, lost twice, gained on a half) x (birth, other stay, everyone)."""
    trained, k, Y, keep, stratum, cluster, draws = job
    r = ranked(trained, k, keep, stratum)
    Y, cluster = Y[keep].astype(float), cluster[keep]
    n = len(Y)
    Y = np.column_stack([Y, np.ones(n)])
    rng, out, done = np.random.default_rng(37), [], 0
    while done < draws + 1:                                     # the first is the sample itself
        w = np.ones((1, n)) if done == 0 else resampling_weights(n, min(50, draws + 1 - done), rng, cluster).astype(float)
        done += len(w)
        a1, b1, a2, b2 = (v.invite(ALPHA, w) for v in r)
        up, down, _ = directed(a1, b1, a2, b2)
        half = (np.clip(b1 - a1, 0, None) + np.clip(b2 - a2, 0, None)) / 2
        out.append(1000 * np.stack([(w * v) @ Y for v in (up, down, half)], 1) / (ALPHA * w.sum(1))[:, None, None])
    return np.concatenate(out)


def parts(v):
    """From draws or splits x (gained twice, lost twice, gained on a half) x (birth, other stay, everyone): the 2 sides of each kind
    of stay, the net cases, the places, and the percentage of them that people with another stay gain or lose."""
    (birth_gained, target_gained, places_gained), (birth_lost, target_lost, places_lost), (_, half, moved) = (v[:, k].T for k in range(3))
    birth, target = birth_gained - birth_lost, target_gained - target_lost
    return dict(places_gained=places_gained, places_lost=places_lost, birth_gained=birth_gained, birth_lost=birth_lost, birth_net=birth,
                target_gained=target_gained, target_lost=target_lost, target_net=target, all_net=birth + target, birth_less_target=birth - target,
                target_share_gained=100 * target_gained / places_gained, target_share_lost=100 * target_lost / places_lost,
                moved=moved, target_gained_half=half, target_share_gained_half=100 * half / moved)


def months(z):
    """The main analysis: the month in which the births of the people who gain, or lose, a place twice began."""
    t = z[z.panel.isin([22, 23])].reset_index(drop=True)
    frame, _ = load_task('meps_admit')
    s = load(PRED.glob('meps_admit.*.part.npz'), frame[frame.split == 'test'].reset_index(drop=True))
    birth, rows = (t.year & ~t.year_target).to_numpy(), []
    up, down = np.zeros(len(t)), np.zeros(len(t))
    for k in range(1, SPLITS + 1):
        u, d, _ = directed(*(Ranked(s[f'{m}|{k}|{h}|main'], np.zeros(len(t), int)).invite(ALPHA) for h in (0, 1) for m in METHODS))
        up, down = up + u / SPLITS, down + d / SPLITS
    for name, a, b in (('January to March', 1, 3), ('April to June', 4, 6), ('July to September', 7, 9), ('October to December', 10, 12),
                       ('before the year or unknown', 0, 0)):
        m = birth & t.birth_month.between(a, b).to_numpy()
        rows.append(dict(months=name, births=int(m.sum()), gained_twice=up[m].sum(), lost_twice=down[m].sum()))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fit', action='store_true')
    p.add_argument('--outcome', choices=OUTCOMES)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--part', nargs=2, type=int, default=(0, 1), help='this part, number of parts')
    p.add_argument('--draws', type=int, default=2000)
    p.add_argument('--workers', type=int, default=12)
    a = p.parse_args()
    warnings.filterwarnings('ignore', category=FutureWarning)
    if a.fit:
        return fit(a.outcome, a.device, *a.part)
    z, x, _ = everyone()
    check_scores(z, x)
    z.groupby('panel').agg(people=('age', 'size'), **{k: (k, 'sum') for o in OUTCOMES for k in (o + '_eligible', o, o + '_target')}).astype(int)\
        .reset_index().to_csv(T / 'later_window_people.csv', index=False)
    months(z).to_csv(T / 'birth_months.csv', index=False)
    e, cluster = z[z.panel >= 22].reset_index(drop=True), x.loc[z.panel >= 22, 'cluster'].to_numpy()
    jobs, sets = [], [(s, *q) for s in LISTS for q in SETS]
    for smp, trained, counted in sets:
        Y, keep, stratum = candidates(e, smp, counted)
        jobs += [(trained, k, Y, keep, stratum, cluster, a.draws) for k in range(1, SPLITS + 1)]
    with ProcessPoolExecutor(a.workers) as ex:
        out = list(ex.map(count, jobs))
    limits = lambda name, q: dict(zip((name + '_lo', name + '_hi'), np.quantile(q[1:], [0.025, 0.975])))
    rows, single, mean = [], {}, {}
    for i, key in enumerate(sets):
        _, _, Y, keep, *_ = jobs[SPLITS * i]
        v = np.stack(out[SPLITS * i:SPLITS * (i + 1)])
        single[key], mean[key] = parts(v[:, 0]), parts(v.mean(0))
        row = dict(zip(('sample', 'trained', 'counted'), key), people=int(keep.sum()), birth_cases=int(Y[keep, 0].sum()), target_cases=int(Y[keep, 1].sum()),
                   draws=a.draws, splits_birth_larger=int((single[key]['birth_less_target'] > 0).sum()))
        for name, q in mean[key].items():
            row |= {name: q[0]} | limits(name, q)
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(T / 'later_window.csv', index=False)
    print(d.round(2).set_index(['sample', 'trained', 'counted']).T.to_string())
    rows = []                                                   # the same people, cases and resamples, on the lists of models trained on either outcome
    for smp, counted in ((s, c) for s in LISTS for c in OUTCOMES[1:]):
        (year, year1), (window, window1) = ((mean[smp, t, counted], single[smp, t, counted]) for t in ('year', counted))
        row = dict(sample=smp, counted=counted, draws=a.draws, splits_birth_lower=int((window1['birth_net'] < year1['birth_net']).sum()),
                   splits_target_lost_lower=int((window1['target_lost'] < year1['target_lost']).sum()),
                   splits_share_gained_higher=int((window1['target_share_gained'] > year1['target_share_gained']).sum()))
        for name in year:
            c, q = name.removesuffix('_net'), window[name] - year[name]
            row |= {c + '_year': year[name][0], c + '_window': window[name][0], c + '_difference': q[0]} | limits(c + '_difference', q)
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(T / 'later_window_contrasts.csv', index=False)
    print(d.round(2).set_index(['sample', 'counted']).T.to_string())
    print(pd.read_csv(T / 'birth_months.csv').round(2).to_string(index=False))


if __name__ == '__main__':
    main()
