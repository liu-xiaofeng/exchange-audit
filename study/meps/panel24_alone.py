"""Panel 24 as the only batch scored by TabICLv2. Scores stay in the data folder.

    python -m study.meps.panel24_alone --target any|other --device cuda:0
"""
import argparse

import numpy as np
import pandas as pd

from study.meps.panel24 import PRED, TASK
from study.models.rows import bind
from study.models.zoo import FIT, load_task
from study.paths import DATA

p = argparse.ArgumentParser()
p.add_argument('--target', choices=list(TASK), required=True)
p.add_argument('--device', default='cuda:0')
a = p.parse_args()
new = pd.read_pickle(DATA / 'tasks' / 'meps_p24.pkl')
frame, meta = load_task(TASK[a.target])
cols = meta['feature_sets']['full']
cat = [c for c in meta.get('categorical', []) if c in cols]
dev = frame[frame.split == 'dev'].reset_index(drop=True)
out = PRED / f'alone_tabicl_{a.target}.npz'
bind(out, dev, new, predictors=cols, categorical=cat)
if not out.exists():
    s = FIT['tabicl'](dev[cols], dev.y.to_numpy(), new[cols].reset_index(drop=True), cat, seed=0, device=a.device, groups=np.arange(len(dev)))
    np.savez(out, score=s.astype(np.float32))
    print('done', a.target, len(s))
