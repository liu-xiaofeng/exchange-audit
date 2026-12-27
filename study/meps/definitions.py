"""MEPS: outcome definitions of the evaluation panels.

    python -m study.meps.definitions

For panels 22, 23 (task file order) and 24, from the inpatient event file of the outcome year:
  any, target, birth        any stay; a stay not reported as a stay to give birth; only stays to give birth
  after3_target             a target stay that began in a month after the one in which round 3 ended
Writes <data>/aux/meps_defs.npz (0/1 columns in row order, no identifiers). Prints counts only.
"""

import numpy as np
import pandas as pd

from study.tasks import meps_panel24 as p24
from study.tasks import common as util
from study.models.zoo import load_task
from study.paths import DATA

M = util.CACHE / 'meps'
FILES = {22: ('h210', lambda: M / 'h210dta.zip', lambda: M / 'events' / 'h206ddta.zip'),      # longitudinal and event files
         23: ('h217', lambda: M / 'h217dta.zip', lambda: M / 'events' / 'h213ddta.zip'),
         24: ('h225', lambda: p24.archive_of('h225'), lambda: p24.archive_of('h220d'))}
NAMES = ('any', 'target', 'birth', 'after3_target')


def panel(p):
    name, archive, events = FILES[p]
    archive, folder = archive(), M / 'extracted'
    people, _ = p24.panel_frame(name, archive, p, p + 1995)
    e = pd.read_stata(util.unzip(events(), folder), convert_categoricals=False)
    e.columns = [c.upper() for c in e.columns]
    e['DUPERSID'] = e.DUPERSID.astype(str).str.strip()
    e = e[(e.PANEL == p) & e.DUPERSID.isin(set(people.person))]
    r3 = pd.read_stata(util.unzip(archive, folder), columns=['DUPERSID', 'ENDRFM3', 'ENDRFY3'], convert_categoricals=False)
    r3 = r3.assign(DUPERSID=r3.DUPERSID.astype(str).str.strip()).set_index('DUPERSID')
    e = e.join(r3, on='DUPERSID', how='left')
    year = p + 1996
    assert (e.IPENDYR == year).all() and len(e) == int(people.discharges.sum())
    birth = e.RSNINHOS.eq(p24.BIRTH)
    after3 = e.IPBEGYR.eq(year) & e.ENDRFY3.eq(year) & e.ENDRFM3.gt(0) & (e.IPBEGMM > e.ENDRFM3)
    has = lambda mask: people.person.isin(set(e.DUPERSID[mask])).to_numpy()
    a, t = has(birth | ~birth), has(~birth)
    out = {'any': a, 'target': t, 'birth': a & ~t, 'after3_target': has(after3 & ~birth)}
    info = dict(panel=p, people=len(people), stays=len(e), **{k: int(v.sum()) for k, v in out.items()})
    return pd.DataFrame(out).astype(np.int8), info


def main():
    parts, info = zip(*(panel(p) for p in FILES))
    old = pd.concat(parts[:2], ignore_index=True)
    frame, _ = load_task('meps_admit')
    test = (frame.split == 'test').to_numpy()
    aux = pd.read_pickle(DATA / 'aux' / 'meps_reason.pkl')[test]
    assert np.array_equal(old['any'], frame.y[test]) and np.array_equal(old.target, aux.y_other) and np.array_equal(old.birth, aux.birth_only)
    new = pd.read_pickle(DATA / 'tasks' / 'meps_p24.pkl')
    assert np.array_equal(parts[2]['any'], new.y) and np.array_equal(parts[2].target, new.y_other)
    np.savez(DATA / 'aux' / 'meps_defs.npz', names=np.array(NAMES), old=old[list(NAMES)].to_numpy(),
             p24=parts[2][list(NAMES)].to_numpy())
    print(pd.DataFrame(info).T.to_string(header=False))


if __name__ == '__main__':
    main()
