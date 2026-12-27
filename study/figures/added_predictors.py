"""The same audit applied to added predictors.

Inputs: results/replacement/pairs.csv, replacement/pooled.csv, tasks.csv, replacement/added_predictors.csv,
replacement/yields.csv
"""
import numpy as np

from study.figures.style import (AMBER, FOG, GRAY, INK, LAV_D, MODEL_MARK, ROSE, ROSE_D, RULE, STEEL, STEEL_D, TASK_BREAK, TASK_NAME, TASK_ORDER, WHITE, Canvas, MODEL_SIZE,
                                 forest_axes, model_key, point, signed, table)

ALPHA = 0.20
pairs = table('replacement/pairs')
pooled = table('replacement/pooled')
inf_all = pairs[(pairs.rule == 'primary') & np.isclose(pairs.alpha, ALPHA) & (pairs.kind == 'information')]
alg_all = pairs[(pairs.rule == 'primary') & np.isclose(pairs.alpha, ALPHA) & (pairs.kind == 'algorithm') & (pairs.model_ref == 'logistic')]
pl = pooled[np.isclose(pooled.alpha, ALPHA) & (pooled.kind == 'information') & (pooled.subset == 'all')].set_index('pair')
yld = table('replacement/yields')
yld = yld[np.isclose(yld.alpha, ALPHA)]
MODELS = ['logistic', 'boost']
METHODS = ['boost', 'resnet', 'transformer', 'tabicl']
OFF = {'logistic': -1.05, 'boost': 1.05}

ROWS = []
for t in TASK_ORDER:
    ROWS.append((t, 'full', 'base'))
    if t == 'habshd_amyloid':
        ROWS.append((t, 'plasma', 'full'))
TOP, PITCH = 19.0, 6.0
BOT = TOP + len(ROWS) * PITCH
POOL = BOT + 4.6
END = POOL + 3.8
Y2 = END + 17.5
c = Canvas(Y2 + 47.5)

# ------------------------------------------------------------------ a: base to full, and the 2 changes of the same model
c.panel(2, 4, 'a', 'Two ways to change a model', 'Adding predictors to the same method, and changing the method on the same predictors')
XA, WA, XB, WB, XC, WC = 48.0, 27.0, 82.0, 32.0, 124.0, 54.0
ax_a, ax_b, ax_c = c.ax(XA, TOP, WA, END - TOP), c.ax(XB, TOP, WB, END - TOP), c.ax(XC, TOP, WC, END - TOP)
forest_axes(ax_a, 1, (0, 80), [0, 20, 40, 60, 80], ref=None)
forest_axes(ax_b, 1, (-4, 24), [0, 10, 20], fmt=lambda t: '0' if t == 0 else signed(t, 0))
forest_axes(ax_c, 1, (-24, 50), [-20, 0, 20, 40], fmt=lambda t: '0' if t == 0 else signed(t, 0))
for a in (ax_a, ax_b, ax_c):
    a.set_ylim(END, TOP)
for t in (20, 40, 60, 80):
    ax_a.axvline(t, color=RULE, lw=0.4, zorder=0)
for x0, head, sub in ((XA, 'Places moved (%)', 'predictors added'), (XB, 'Capture difference (points)', 'predictors added'),
                      (XC, 'Net cases per 100 places moved', 'from the regression with the base predictors')):
    c.text(x0, TOP - 5.3, head, 6.1, INK, 'bold')
    c.text(x0, TOP - 2.6, sub, 5.4, GRAY)
info_y, meth_y = [], []
for i, (task, new, ref) in enumerate(ROWS):
    y = TOP + (i + 0.5) * PITCH
    if i % 2 == 0:
        c.rect(4, y - PITCH / 2, 175, PITCH, fc=FOG, z=-6)
    if task in TASK_BREAK and i and new == 'full':
        c.line(4, y - PITCH / 2, 179, y - PITCH / 2, RULE, 0.6)
    name, source = TASK_NAME[task]
    if new == 'plasma':
        c.text(9, y, 'and plasma biomarkers added', 6.0, INK)
    else:
        c.text(6, y - 1.3, name, 6.1, INK, 'bold')
        c.text(6, y + 1.4, source, 5.4, GRAY)
    for m in MODELS:
        q = inf_all[(inf_all.task == task) & (inf_all.model_new == m) & (inf_all.model_ref == m) & (inf_all.set_new == new)
                    & (inf_all.set_ref == ref)]
        assert len(q) == 1, (task, m, new, ref)
        q = q.iloc[0]
        assert -4 < 100 * q.capture_diff_lo and 100 * q.capture_diff_hi < 24
        point(ax_a, 100 * q.share, y + OFF[m], m, LAV_D, 100 * q.share_lo, 100 * q.share_hi)
        point(ax_b, 100 * q.capture_diff, y + OFF[m], m, LAV_D, 100 * q.capture_diff_lo, 100 * q.capture_diff_hi)
        if m == 'logistic':
            assert -24 < 100 * q.exchange_lo and 100 * q.exchange_hi < 50
            point(ax_c, 100 * q.exchange, y - 1.05, m, LAV_D, 100 * q.exchange_lo, 100 * q.exchange_hi)
            if new == 'full':
                info_y.append(100 * q.exchange)
    for m in METHODS:                                        # the method changed on the predictors of the starting model
        q = alg_all[(alg_all.task == task) & (alg_all.model_new == m) & (alg_all.set_new == ref)]
        assert len(q) == 1
        v = 100 * float(q.exchange.iloc[0])
        if new == 'full':
            assert abs(v - float(yld[(yld.task == task) & (yld.model == m)].method_yield.iloc[0])) < 1e-9
            meth_y.append(v)
        ax_c.plot([v], [y + 1.15], ls='', marker=MODEL_MARK[m], ms=MODEL_SIZE[m] - 0.2, mfc=ROSE, mec=ROSE_D, mew=0.4, zorder=4, alpha=0.95)
assert len(info_y) == 10 and len(meth_y) == 40
c.line(4, BOT + 0.6, 179, BOT + 0.6, INK, 0.5)
c.text(6, POOL - 1.3, 'All tasks, base to full', 6.1, INK, 'bold')
c.text(6, POOL + 1.4, 'medians; capture: pooled mean', 5.4, GRAY)
for m in MODELS:
    q = pl.loc[f'{m}, base to full']
    ax_a.plot([100 * q.share_min, 100 * q.share_max], [POOL + OFF[m]] * 2, color=INK, lw=0.8, zorder=2)
    point(ax_a, 100 * q.share_median, POOL + OFF[m], m, INK)
    point(ax_b, 100 * q.capture_mean, POOL + OFF[m], m, INK, 100 * q.capture_lo, 100 * q.capture_hi)
mi, mm = float(np.median(info_y)), float(np.median(meth_y))
assert abs(mm - yld.method_yield.median()) < 1e-9
for v, off, hue in ((mi, -1.05, LAV_D), (mm, 1.15, ROSE_D)):
    ax_c.plot([v, v], [POOL + off - 0.95, POOL + off + 0.95], color=hue, lw=1.6, zorder=4, solid_capstyle='butt')
    ax_c.text(v + 1.8, POOL + off, signed(v, 1), fontsize=5.8, color=hue, fontweight='bold', ha='left', va='center')
KY = END + 8.0
model_key(c, 48, KY, MODELS, LAV_D)
c.marker(XC + 1.0, KY - 1.6, 'o', MODEL_SIZE['logistic'] + 0.6, LAV_D, WHITE, 0.4)
c.text(XC + 3.0, KY - 1.6, 'predictors added to the regression', 5.6, LAV_D)
for k, m in enumerate(METHODS):
    c.marker(XC + 1.0 + 2.2 * k, KY + 1.6, MODEL_MARK[m], MODEL_SIZE[m], ROSE, ROSE_D, 0.4)
c.text(XC + 9.8, KY + 1.6, 'method changed, predictors kept', 5.6, ROSE_D)

c.line(2, Y2 - 5.0, 181, Y2 - 5.0, RULE, 0.6)

# ------------------------------------------------------------------ b: positive scans kept, gained, and lost
c.panel(2, Y2, 'b', 'Positive scans kept, gained, and lost', 'Logistic regression. Lengths per 100 places, numbers are expected scans')
q3 = inf_all[(inf_all.model_new == 'logistic') & (inf_all.model_ref == 'logistic')].set_index(['task', 'set_new', 'set_ref'])
BX, BW, BY, BP = 27.0, 74.0, Y2 + 12.5, 9.6
ab = c.ax(BX, BY, BW, 3 * BP)
for i, (label, note, key) in enumerate((('A4', 'full set', ('a4_amyloid', 'full', 'base')),
                                        ('HABS-HD', 'plasma values', ('habshd_amyloid', 'plasma', 'full')),
                                        ('IDEAS', 'full set', ('ideas_amyloid', 'full', 'base')))):
    q = q3.loc[key]
    per = 100 / q.places
    before = q.capture_ref * q.cases
    kept = before - q.loss
    assert abs(kept + q.gain - q.capture_new * q.cases) < 1e-6
    y = i * BP + 0.42 * BP
    for x0, w, hue, n, col in ((0, q.loss, STEEL, q.loss, WHITE), (q.loss, kept, LAV_D, kept, WHITE), (q.loss + kept, q.gain, AMBER, q.gain, INK)):
        ab.barh(y, w * per, left=x0 * per, height=3.7, color=hue, lw=0, zorder=3)
        if w * per > 6:
            ab.text((x0 + w / 2) * per, y, f'{n:.0f}', fontsize=5.6, color=col, ha='center', va='center', fontweight='bold', zorder=4)
        else:
            ab.text(-1.5, y, f'{n:.0f}', fontsize=5.6, color=STEEL_D, ha='right', va='center', fontweight='bold', zorder=4)
    yy = y + 3.4
    ab.plot([0.4, before * per - 0.4], [yy, yy], color=GRAY, lw=0.8, zorder=3, solid_capstyle='butt')
    ab.plot([q.loss * per + 0.4, (before + q.gain) * per - 0.4], [yy + 1.1, yy + 1.1], color=LAV_D, lw=0.8, zorder=3, solid_capstyle='butt')
    ab.text((before + q.gain) * per + 1.8, y - 0.9, f'{100 * q.capture_ref * q.cases / q.places:.0f} per 100 before', fontsize=5.5, color=GRAY, ha='left', va='center')
    ab.text((before + q.gain) * per + 1.8, y + 1.7, f'{100 * q.capture_new * q.cases / q.places:.0f} per 100 after', fontsize=5.5, color=LAV_D, ha='left', va='center')
    c.text(6, BY + y - 1.2, label, 6.0, INK, 'bold')
    c.text(6, BY + y + 1.5, note, 5.4, GRAY)
    c.text(6, BY + y + 4.2, f'net {signed(q.gain - q.loss, 0)} scans', 5.6, INK, 'bold')
ab.set(xlim=(0, 146), ylim=(3 * BP, 0))
ab.axis('off')
for x0, hue, word in ((6.0, STEEL, 'reached before only'), (34.0, LAV_D, 'reached by both'), (58.0, AMBER, 'reached after only')):
    c.rect(x0, Y2 + 9.0 - 0.9, 1.8, 1.8, fc=hue, r=0.2)
    c.text(x0 + 2.6, Y2 + 9.0, word, 5.5, GRAY)

# ------------------------------------------------------------------ c: which additions carried the gain
dec = table('replacement/added_predictors')


def pick(task, model, new_, ref_, sample='all'):
    q = dec[(dec.task == task) & (dec.model == model) & (dec.set_new == new_) & (dec.set_ref == ref_) & (dec['sample'] == sample)]
    assert len(q) == 1
    return q.iloc[0]


CX = 107.0
c.line(CX - 3.0, Y2 - 3.0, CX - 3.0, Y2 + 45.0, RULE, 0.6)
c.panel(CX, Y2, 'c', 'Additions that carry the gain', 'Capture difference (points)')
BLOCKS = [('A4', 'a4_amyloid', 'all',
           [('APOE genotype alone', 'base + APOE', 'base'), ('7 other additions alone', 'full without APOE', 'base'),
            ('All 8 additions', 'full', 'base')]),
          ('HABS-HD', 'habshd_amyloid', None,
           [('Assay indicators', 'clinical + which assays were run', 'clinical', 'all'),
            ('Plasma values beyond that', 'clinical + plasma', 'clinical + which assays were run', 'all'),
            ('Plasma, visit before scan', 'clinical + plasma', 'clinical', 'visit in a month before the scan')])]
HB = 31.0
ab = c.ax(CX + 34.0, Y2 + 6.8, 38.0, HB)
forest_axes(ab, 1, (-5, 22), [0, 10, 20], fmt=lambda t: '0' if t == 0 else signed(t, 0))
ab.set_ylim(8.0, -0.2)
yy = 0.0
for head_, task, sample, items in BLOCKS:
    c.text(CX + 2.0, Y2 + 6.8 + HB * (yy + 0.2) / 8.2, head_, 6.0, INK, 'bold')
    yy += 0.9
    for item in items:
        label, new_, ref_ = item[:3]
        smp = item[3] if len(item) > 3 else sample
        c.text(CX + 3.0, Y2 + 6.8 + HB * (yy + 0.2) / 8.2, label, 5.6, INK)
        for m, off in (('logistic', -0.17), ('boost', 0.17)):
            q = pick(task, m, new_, ref_, smp)
            point(ab, 100 * q.capture_diff, yy + off, m, LAV_D, 100 * q.capture_diff_lo, 100 * q.capture_diff_hi)
        yy += 1.0
    yy += 0.25
model_key(c, CX + 3.0, Y2 + 45.0, MODELS, LAV_D)
c.save('added_predictors')
