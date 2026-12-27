"""Replacing logistic regression with a Transformer for dementia at 5 years (NACC).

Inputs: results/replacement/pairs.csv, replacement/capacity_curve.csv
"""
import numpy as np

from study.figures.style import (AMBER, AMBER_L, AMBER_S, BLUE, BLUE_D, FOG, GRAY, INK, MID, ROSE, ROSE_D, ROSE_L, RULE, SLATE, STEEL,
                      STEEL_L, STEEL_M, WHITE, Canvas, signed, table)

pairs = table('replacement/pairs')
curve = table('replacement/capacity_curve')
sel = pairs[(pairs.task == 'nacc_dem') & (pairs.rule == 'primary') & (pairs.kind == 'algorithm')
            & (pairs.model_new == 'transformer') & (pairs.model_ref == 'logistic') & (pairs.set_new == 'full')]
r = sel[np.isclose(sel.alpha, 0.20)].iloc[0]
PALE = '#E8ECEF'
n, places, cases = float(r.n), float(r.places), float(r.cases)
moved = r.share * places
kept = places - moved
never = n - places - moved
case_ref = r.capture_ref * cases
case_kept = case_ref - r.loss
case_never = cases - case_kept - r.loss - r.gain
assert abs(case_kept + r.gain - r.capture_new * cases) < 1e-6

c = Canvas(124)

# ------------------------------------------------------------------ a: places kept, gained, and lost
c.panel(2, 4, 'a', 'Places kept, gained, and lost', f'{n:,.0f} of 11,571 eligible people have a recorded outcome; dark segments, dementia at 5 years')
S = 1 / 27.5                       # millimeters per expected place
GAPY, NEVER = 1.3, 5.6             # gap between segments; drawn height of the people invited by neither model
XL, XR, NW = 31.0, 66.0, 2.6
Y0 = 15.5
h_keep, h_move = kept * S, moved * S
seg_l = {'keep': (Y0, Y0 + h_keep), 'lose': (Y0 + h_keep + GAPY, Y0 + h_keep + GAPY + h_move)}
yc = seg_l['lose'][1] + GAPY / 2 + 0.55
seg_l['gain'] = (yc + GAPY / 2 + 0.55, yc + GAPY / 2 + 0.55 + h_move)
seg_l['never'] = (seg_l['gain'][1] + GAPY, seg_l['gain'][1] + GAPY + NEVER)
seg_r = {'keep': seg_l['keep'], 'gain': seg_l['lose'], 'lose': seg_l['gain'], 'never': seg_l['never']}
HUE = {'keep': (PALE, SLATE), 'lose': (STEEL_L, STEEL), 'gain': (AMBER_L, AMBER), 'never': (FOG, MID)}
SHARE = {'keep': case_kept / kept, 'lose': r.loss / moved, 'gain': r.gain / moved, 'never': case_never / never}
for name in ('never', 'keep', 'lose', 'gain'):
    (a0, b0), (a1, b1) = seg_l[name], seg_r[name]
    pale, dark = HUE[name]
    c.ribbon(XL + NW, a0, b0, XR, a1, b1, fc=pale, z=-3 if name in ('never', 'keep') else -2,
             alpha=1.0 if name in ('never', 'keep') else 0.93)
    f = SHARE[name]                                    # people with dementia, drawn at the top of each stream
    c.ribbon(XL + NW, a0, a0 + f * (b0 - a0), XR, a1, a1 + f * (b1 - a1), fc=dark, z=-1, alpha=0.55 if name in ('never', 'keep') else 1.0)
    for x, (a_, b_) in ((XL, (a0, b0)), (XR, (a1, b1))):
        c.rect(x, a_, NW, b_ - a_, fc=dark if name != 'never' else MID, z=2, alpha=0.35)
        c.rect(x, a_, NW, f * (b_ - a_), fc=INK, z=3)
# the stream of the people invited by neither model is shortened
c.text((XL + NW + XR) / 2, (seg_l['never'][0] + seg_l['never'][1]) / 2 + 0.3, 'not to scale', 5.0, GRAY, ha='center', zorder=5)
c.line(XL - 19.0, yc, XR + NW + 2.0, yc, INK, 0.6, ls=(0, (3, 2)), z=5)
c.text(XL + NW / 2, 12.2, 'Logistic regression', 6.3, BLUE_D, 'bold', ha='center')
c.text(XR + NW / 2, 12.2, 'Transformer', 6.3, ROSE_D, 'bold', ha='center')
mid = lambda t: (t[0] + t[1]) / 2
c.text(XL - 1.8, mid(seg_l['keep']) - 1.5, 'invited', 6.0, INK, 'bold', ha='right')
c.text(XL - 1.8, mid(seg_l['keep']) + 1.6, f'{places:.1f} places', 5.6, GRAY, ha='right')
c.text(XL - 1.8, mid((seg_l['gain'][1], seg_l['never'][1])) - 1.2, 'not invited', 6.0, INK, 'bold', ha='right')
c.text(XL - 1.8, mid((seg_l['gain'][1], seg_l['never'][1])) + 1.9, f'{n - places:,.0f} people', 5.6, GRAY, ha='right')
c.text(XL - 19.0, yc - 1.7, '20% capacity', 5.4, GRAY)
LX = XR + NW + 3.0
ROWS = [('keep', 'keep a place', f'{kept:.1f} places', f'{case_kept:.1f} cases', INK),
        ('gain', 'gain a place', f'{moved:.1f} places', f'{r.gain:.1f} cases', AMBER_S),
        ('lose', 'lose a place', f'{moved:.1f} places', f'{r.loss:.1f} cases', STEEL_M),
        ('never', 'invited by neither model', f'{never:,.0f} people, {case_never:.0f} cases', None, GRAY)]
for name, head, l1, l2, hue in ROWS:
    y = mid(seg_r[name])
    if l2:
        t = c.text(LX, y - 1.75, head, 6.0, INK, 'bold', zorder=3)
        if name != 'keep':                             # the words are ink on the color of the stream
            c.rect(LX - 1.3, y - 3.7, c.width(t) + 2.6, 3.8, fc=hue, r=1.2, z=2)
        t = c.text(LX, y + 2.0, l1 + ',', 5.5, GRAY)
        c.text(LX + c.width(t) + 0.6, y + 2.0, l2, 5.5, INK if name != 'keep' else GRAY, 'bold' if name != 'keep' else 'normal')
    else:
        c.text(LX, y - 1.5, head, 5.8, hue)
        c.text(LX, y + 1.5, l1, 5.6, GRAY)
c.text((XL + NW + XR) / 2, seg_l['never'][1] + 4.4, f'{r.share:.1%} of places move', 6.6, INK, 'bold', ha='center')
c.text((XL + NW + XR) / 2, seg_l['never'][1] + 7.6,
       f'95% CI {100 * r.share_lo:.1f} to {100 * r.share_hi:.1f}; {r.people_up:.0f} people with a higher and {r.people_down:.0f} with a lower probability',
       5.4, GRAY, ha='center')

# ------------------------------------------------------------------ b: cases
BX = 106.0
c.line(BX - 3.0, 2.0, BX - 3.0, 64.0, RULE, 0.6)
c.panel(BX, 4, 'b', 'Gains and losses among cases nearly cancel',
        f'Expected cases reached among the {cases:.0f} people with dementia')
a = c.ax(BX + 33.0, 13.0, 34.0, 33.0)
prior, new = case_ref, r.capture_new * cases
top = prior + r.gain
STEPS = [('Logistic regression', 0, prior, BLUE, f'{prior:.1f}', INK, 'bold'),
         ('Cases who gain a place', prior, top, AMBER, signed(r.gain, 1), INK, 'normal'),
         ('Cases who lose a place', new, top, STEEL, signed(-r.loss, 1), INK, 'normal'),
         ('Transformer', 0, new, ROSE, f'{new:.1f}', INK, 'bold')]
for i, (lab, lo, hi, hue, val, tc, weight) in enumerate(STEPS):
    a.barh(i, hi - lo, left=lo, height=0.58, color=hue, lw=0, zorder=3)
    a.text(top + 5, i, val, ha='left', va='center', fontsize=6.4, color=tc, fontweight='bold')
    c.text(BX + 31.5, 13.0 + 33.0 * (i + 0.5) / 4, lab, 6.1, tc, weight, ha='right')
for i, xv in ((0, prior), (1, top), (2, new)):
    a.plot([xv, xv], [i + 0.29, i + 0.71], color=GRAY, lw=0.5, zorder=2)
a.set(xlim=(0, 165), ylim=(3.5, -0.5), yticks=[], xticks=[0, 50, 100, 150])
a.spines['left'].set_visible(False)
a.axvline(0, color=INK, lw=0.5)
a.set_xlabel('Expected cases reached')
c.rect(BX + 2.0, 54.6, 72.0, 8.4, fc=FOG, r=1.3, z=-4)
c.text(BX + 4.5, 57.2, 'Net change', 5.8, INK, 'bold')
c.text(BX + 4.5, 60.4, f'{signed(r.net, 1)} cases', 6.4, INK, 'bold')
c.text(BX + 71.0, 57.2, f'{signed(100 * r.capture_diff, 1)} points of capture (95% CI {signed(100 * r.capture_diff_lo, 1)} to {signed(100 * r.capture_diff_hi, 1)})',
       5.5, GRAY, ha='right')
c.text(BX + 71.0, 60.4, f'per 1,000 places: {1000 * r.share:.0f} move for a net {1000 * r.net / places:.1f} cases', 5.5, GRAY, ha='right')

c.line(2, 66.5, 181, 66.5, RULE, 0.6)

# ------------------------------------------------------------------ c: every capacity
Y1 = 70.8
c.panel(2, Y1, 'c', 'The same replacement at every capacity', 'The dot marks 20% capacity; bands (middle and right) are 95% intervals from resampled centers')
t = curve[curve.model == 'transformer'].sort_values('alpha')
x = 100 * t.alpha
AW, AH, AY, DX, STEP = 42.0, 31.0, Y1 + 13.0, 6.0, 60.0
SPEC = [('Cases reached (%)', None), ('Capture difference (points)', 'capture_diff'), ('Places moved (%)', 'share')]
for k, (title, key) in enumerate(SPEC):
    ax_ = c.ax(DX + 7.5 + k * STEP, AY, AW, AH)
    c.text(DX + 7.5 + k * STEP + AW / 2, AY - 3.2, title, 5.9, INK, 'bold', ha='center')
    ax_.axvline(20, color=RULE, lw=0.6, zorder=0)
    if key is None:
        ax_.plot(x, 100 * t.capture_ref, color=BLUE_D, lw=1.1, zorder=3)
        ax_.plot(x, 100 * t.capture_new, color=ROSE_D, lw=1.1, zorder=4)
        ax_.plot([20, 20], [100 * r.capture_ref, 100 * r.capture_new], 'o', ms=2.6, mfc=INK, mec=WHITE, mew=0.4, zorder=6)
        ax_.set(ylim=(0, 80), yticks=[0, 20, 40, 60, 80])
        ax_.text(33, 40, 'Logistic regression', fontsize=5.4, color=BLUE_D, ha='left', va='center')
        ax_.text(21.5, 56, 'Transformer', fontsize=5.4, color=ROSE_D, ha='left', va='center')
    else:
        hue, pale = (ROSE_D, ROSE_L) if key == 'capture_diff' else (INK, '#E3E7EA')
        ax_.fill_between(x, 100 * t[key + '_lo'], 100 * t[key + '_hi'], color=pale, lw=0, zorder=1)
        ax_.plot(x, 100 * t[key], color=hue, lw=1.1, zorder=3)
        ax_.plot([20], [100 * r[key]], 'o', ms=2.9, mfc=INK, mec=WHITE, mew=0.4, zorder=6)
        if key == 'capture_diff':
            ax_.axhline(0, color=GRAY, lw=0.6, ls=(0, (3, 2)), zorder=2)
            ax_.set(ylim=(-6, 8), yticks=[-4, 0, 4, 8])
            ax_.set_yticklabels([signed(-4, 0), '0', signed(4, 0), signed(8, 0)])
        else:
            ax_.set(ylim=(0, 70), yticks=[0, 20, 40, 60])
    ax_.set(xlim=(0, 51), xticks=[0, 10, 20, 30, 40, 50])
    ax_.set_xticklabels(['0', '10', '20', '30', '40', '50'])
    ax_.set_xlabel('Capacity (%)')
c.save('one_replacement')
