"""MEPS: training and evaluation restricted to the same later stays.

    python -m study.meps.time_window [--draws 2000]

First-year totals are complete only at round 3, which falls in the outcome year. The joint restriction in
study.meps.checks leaves expenditure out and counts only stays that began after the month in which round 3 ended, with models trained
on the stays of the whole year. Here the training outcomes are restricted in the same way. Linear logistic regression, 20% capacity, single list.
Development participants without a valid month of round 3 are left out. Aggregate outputs only: results/meps/time_window.csv.
"""
import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(v, '2')
import numpy as np
import pandas as pd

from study.audit.core import Ranked, resampling_weights
from study.meps.refit import EXPENDITURE, panels
from study.meps.same_people import follow
from study.models.zoo import FIT, load_task
from study.paths import DATA, RESULTS
from study.tasks import common as util
from study.tasks import meps as base
from study.tasks import meps_reasons as reasons

ALPHA, LIMIT = 0.20, 45
FOLDER = util.CACHE / 'meps'
PERIODS = {'13-16': (13, 16), '18-21': (18, 21), '13-21': (13, 21)}


def read(path, columns):
    d = pd.read_stata(path, convert_categoricals=False) if path.suffix == '.dta' else pd.read_sas(path, format='xport')
    d.columns = [c.upper() for c in d.columns]
    d = d[columns].copy()
    d['DUPERSID'] = d.DUPERSID.map(lambda v: v.decode() if isinstance(v, bytes) else str(v)).str.strip()
    d[columns[1:]] = d[columns[1:]].astype(float).round(6)              # SAS transport stores 0 as a tiny number
    return d


def later_stays(job):
    """Per eligible person of a development panel, in the order of the task file: later stay of any kind, later target stay, valid month."""
    name, panel, year, kind = job
    e = read(next((FOLDER / 'events' / 'extracted').glob(f'{reasons.EVENTS[year + 1]}.*')),
             ['DUPERSID', 'PANEL', 'RSNINHOS', 'IPBEGYR', 'IPBEGMM'])
    d = read(next((FOLDER / 'extracted').glob(f'{name}.*')),
             ['DUPERSID', 'YEARIND', 'INSCPYR1', 'INSCPYR2', 'AGEY1X', 'SEX', 'IPDISY2', 'ENDRFM3', 'ENDRFY3'])
    d = d[(d.YEARIND == 1) & (d.INSCPYR1 == 1) & (d.INSCPYR2 == 1) & (d.AGEY1X >= 18) & (d.IPDISY2 >= 0)].sort_values('DUPERSID', kind='stable')
    e = e[(e.PANEL == panel) & e.DUPERSID.isin(set(d.DUPERSID))].join(d.set_index('DUPERSID')[['ENDRFM3', 'ENDRFY3']], on='DUPERSID')
    assert len(e) == int(d.IPDISY2.sum())
    later = (e.IPBEGYR == year + 1) & (e.ENDRFY3 == year + 1) & (e.ENDRFM3 > 0) & (e.IPBEGMM > e.ENDRFM3)
    has = lambda mask: d.DUPERSID.isin(set(e.DUPERSID[mask])).to_numpy()
    return pd.DataFrame(dict(panel=panel, age=d.AGEY1X.to_numpy(), female=(d.SEX == 2).to_numpy(), stay=(d.IPDISY2 > 0).to_numpy(),
                             any=has(later), other=has(later & (e.RSNINHOS != reasons.BIRTH)),
                             valid=((d.ENDRFY3 == year + 1) & (d.ENDRFM3 > 0)).to_numpy()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--draws', type=int, default=2000)
    a = p.parse_args()
    warnings.filterwarnings('ignore', category=FutureWarning)
    frame, meta = load_task('meps_admit')
    new = pd.read_pickle(DATA / 'tasks' / 'meps_p24.pkl')
    cols = [c for c in meta['feature_sets']['full'] if c != EXPENDITURE]
    cat = [c for c in meta.get('categorical', []) if c in cols]
    with ProcessPoolExecutor(3) as ex:
        z = pd.concat(ex.map(later_stays, [(n, p_, y, k) for n, p_, y, k, _ in base.PANELS if p_ <= 21]), ignore_index=True)
    dev = frame[frame.split == 'dev'].reset_index(drop=True)
    panel = panels(frame)[:len(dev)]
    assert np.array_equal(z.panel, panel) and np.array_equal(z.age, dev.x_age) and np.array_equal(z.female, dev.x_female == 1)
    assert np.array_equal(z.stay, dev.y == 1)
    test = frame[frame.split == 'test'].reset_index(drop=True)
    x = pd.concat([test[cols], new[cols]], ignore_index=True)
    s = {}
    for e, (lo, hi) in PERIODS.items():
        r = np.flatnonzero((panel >= lo) & (panel <= hi) & z.valid)
        for o in ('any', 'other'):
            s[e, o] = FIT['logistic'](dev.loc[r, cols].reset_index(drop=True), z[o].to_numpy(int)[r], x, cat, seed=0).astype(np.float32)
    q = np.load(DATA / 'aux' / 'meps_defs.npz')
    names = [str(k) for k in q['names']]
    rows = []
    for name, t, y, part in (('panels 22 and 23', test, q['old'], slice(0, len(test))), ('panel 24', new, q['p24'], slice(len(test), None))):
        y = y[:, names.index('after3_target')].astype(float)
        one, women, young = np.zeros(len(t), int), t.x_female.to_numpy() == 1, t.x_age.to_numpy(float) < LIMIT
        r = {k: Ranked(v[part], one) for k, v in s.items()}
        u = {k: v.invite(ALPHA) for k, v in r.items()}
        f = follow(u['13-16', 'any'], u['13-16', 'other'], u['18-21', 'any'], u['18-21', 'other']) * y
        rng, done, boot = np.random.default_rng(37), 0, []
        while done < a.draws:
            w = resampling_weights(len(t), 50, rng, t.cluster.to_numpy()).astype(float)
            done += len(w)
            boot.append(100 * ((w * (r['13-21', 'other'].invite(ALPHA, w) - r['13-21', 'any'].invite(ALPHA, w))) @ y) / (w @ y))
        lo, hi = np.quantile(np.concatenate(boot), [0.025, 0.975])
        rows.append(dict(sample=name, development=len(dev), without_month=int((~z.valid).sum()), development_cases=int((z.other & z.valid).sum()),
                         cases=int(y.sum()), reached_any=u['13-21', 'any'] @ y, reached_target=u['13-21', 'other'] @ y,
                         capture=100 * (u['13-21', 'other'] - u['13-21', 'any']) @ y / y.sum(), capture_lo=lo, capture_hi=hi,
                         on_both=f[0].sum(), lost_twice=f[3].sum(), women_lost_twice=f[3, women].sum(), young_women_lost_twice=f[3, women & young].sum(),
                         gained_twice=f[7].sum(), men_gained_twice=f[7, ~women].sum()))
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / 'meps/time_window.csv', index=False)
    print(d.T.to_string(header=False))


if __name__ == '__main__':
    main()
