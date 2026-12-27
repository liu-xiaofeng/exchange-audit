"""Share of places held by women in MEPS, by training outcome and age (panels 22 and 23). Aggregate output only."""
import numpy as np
import pandas as pd

from study.audit.core import Ranked
from study.meps.training_outcome import SAMPLES, T, sample
from study.models.zoo import load_task

frame, _ = load_task('meps_admit')
t = frame[frame.split == 'test'].reset_index(drop=True)
_, _, _, sc = sample(SAMPLES[0], 'stored')
w, age = t.x_female.to_numpy(float), t.x_age.to_numpy(float)
rows = []
for who, mask in (('all', np.ones(len(t), bool)), ('18 to 44', age < 45), ('45 and older', age >= 45)):
    for tg in ('any', 'other'):
        for m in ('logistic', 'boost'):
            u = Ranked(sc[tg, m], np.zeros(len(t), int)).invite(0.20) * mask
            rows.append(dict(sample=SAMPLES[0], age=who, trained_on=tg, model=m, women_among_people=w[mask].mean(), places=u.sum(), women_among_places=(u * w).sum() / u.sum()))
d = pd.DataFrame(rows)
d.to_csv(T / 'meps/places_of_women.csv', index=False)
print(d.round(3).to_string(index=False))
