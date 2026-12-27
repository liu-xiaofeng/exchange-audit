"""Compare allocation under two scores at a common within-group capacity.

Requires NumPy only. Inputs stay local. Returns aggregate numbers, never lists
of individuals. Given each score, ties split the remaining places equally.
"""
from fractions import Fraction
import numpy as np

def _allocate(score, group_ids, capacity):
    s = np.asarray(score, dtype=float)
    if s.ndim != 1 or len(s) != len(group_ids) or not np.isfinite(s).all():
        raise ValueError('One finite score per individual is required')
    u = np.empty(len(s), dtype=object)
    for g in np.unique(group_ids):
        i = np.flatnonzero(group_ids == g)
        # Rational capacity makes equality of fractional weights unambiguous.
        v = s[i]
        budget = capacity * len(v)
        rank = (budget.numerator - 1) // budget.denominator
        cutoff = np.sort(v)[::-1][rank]
        more, tied = v > cutoff, v == cutoff
        u[i] = Fraction(0)
        u[i[more]] = Fraction(1)
        u[i[tied]] = (budget - int(more.sum())) / int(tied.sum())
        if sum(u[i]) != budget:
            raise ArithmeticError('Allocation failed')
    return u

def compare(y, groups, new_score, reference_score, capacity='0.20'):
    """Supply the competing population, with NaN for any unobserved outcome.

    groups has one row per individual, with one or multiple grouping keys.
    gain/loss are opposing changes in weight, not counts of realized switches.
    Only verified cases contribute to case totals. No missing label is imputed.
    """
    y = np.asarray(y, dtype=float)
    g = np.asarray(groups)
    alpha = Fraction(str(capacity))
    if not 0 < alpha < 1 or not len(y) or y.ndim != 1 or len(y) != len(g):
        raise ValueError('Check sample length and capacity')
    if g.ndim not in (1,2) or g.dtype.kind not in 'fiubUS' or (g.dtype.kind=='f' and not np.isfinite(g).all()):
        raise ValueError('Supply nonmissing numeric or string group keys')
    if not (np.isnan(y) | np.isin(y,[0,1])).all():
        raise ValueError('Outcomes must be binary or NaN')
    ids = np.unique(g,axis=0,return_inverse=True)[1].ravel()
    a,b = (_allocate(x, ids, alpha) for x in (new_score, reference_score))
    d = a-b
    up, down, cases, known = d>0, d<0, y==1, ~np.isnan(y)
    change = up | down
    gain, loss = sum(d[up & cases]), -sum(d[down & cases])
    prev, new, places = sum(b[cases]), sum(a[cases]), sum(d[up])
    if places != -sum(d[down]) or prev+gain-loss != new:
        raise ArithmeticError('Balance failed')
    return dict(eligible=len(y), n=int(known.sum()), cases=int(cases.sum()),
                slots=float(alpha*len(y)), switch=float(places), share=float(places/(alpha*len(y))),
                equal=int((~change).sum()), up=int(up.sum()), down=int(down.sum()),
                different=int(change.sum()), checked=int((change & known).sum()),
                unknown=int((change & ~known).sum()), affected=int((change & cases).sum()),
                prior=float(prev), selected=float(new), gain=float(gain), loss=float(loss), net=float(new-prev))

if __name__=='__main__':
    # Different fractional weights, a boundary tie and an unobserved outcome.
    x=compare([1,0,0,1,1,np.nan],[0,0,0,1,1,1],[3,3,1,2,1,3],[1,2,3,3,2,1],capacity='1/3')
    assert x['different']==5 and x['unknown']==1 and x['gain']==.5 and x['loss']==1
    print(x)
