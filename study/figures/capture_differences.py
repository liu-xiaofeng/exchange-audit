"""Algorithm replacements task by task.

Inputs: results/replacement/primary.csv, replacement/pooled.csv, tasks.csv
"""
import numpy as np

from study.figures.style import FOG, GRAY, INK, ROSE_D, ROSE_M, RULE, TASK_BREAK, TASK_NAME, TASK_ORDER, Canvas, forest_axes, model_key, point, signed, table

primary = table('replacement/primary')
pooled = table('replacement/pooled')
tasks = table('tasks').set_index('task')
ALPHA = 0.20
p = primary[np.isclose(primary.alpha, ALPHA) & (primary.kind == 'algorithm')]
pl = pooled[np.isclose(pooled.alpha, ALPHA) & (pooled.kind.isin(['algorithm', 'algorithm_mean'])) & (pooled.subset == 'all')]
rows = [t for t in TASK_ORDER if t in set(p.task)]
CAND = ['boost', 'resnet', 'transformer', 'tabicl']
lin = p[(p.model_ref == 'logistic') & p.model_new.isin(CAND)]
assert len(lin) == 40
PALE = '#E6EAED'

OFF = dict(zip(CAND, [-2.7, -0.9, 0.9, 2.7]))
ROW1 = -4.0
TOP, PITCH = 17.5, 8.3
BOT = TOP + len(rows) * PITCH
POOL = BOT + 5.6
END = POOL + 4.8
LIM = 8.0
c = Canvas(END + 13.0)

# ------------------------------------------------------------------ c, d: task by task
c.panel(2, 4, 'a', 'Logistic regression replaced', 'Same development split and predictors, another method')
c.panel(138, 4, 'b', 'Spline regression replaced', 'Same methods and predictors')
for x0, t in ((50, 'Places moved (%)'), (93, 'Capture difference (points)'), (142, 'Capture difference (points)')):
    c.text(x0, TOP - 4.4, t, 6.1, INK, 'bold')
ax_b = c.ax(50, TOP, 36, END - TOP)
ax_c = c.ax(93, TOP, 40, END - TOP)
ax_d = c.ax(142, TOP, 38, END - TOP)
forest_axes(ax_b, 1, (0, 50), [0, 10, 20, 30, 40, 50], ref=None)
for a in (ax_c, ax_d):
    forest_axes(a, 1, (-LIM, LIM), [-8, -4, 0, 4, 8], fmt=lambda t: '0' if t == 0 else signed(t, 0))
for a in (ax_b, ax_c, ax_d):
    a.set_ylim(END, TOP)
for t in (10, 20, 30, 40, 50):
    ax_b.axvline(t, color=RULE, lw=0.4, zorder=0)


def capture(ax, q, y, hue, pale):
    clip = lambda v: float(np.clip(100 * v, -LIM, LIM))
    if np.isfinite(q.capture_diff_total_lo):
        ax.plot([clip(q.capture_diff_total_lo), clip(q.capture_diff_total_hi)], [y, y], color=pale, lw=2.0,
                solid_capstyle='butt', zorder=2)
    point(ax, 100 * q.capture_diff, y, q.model_new, hue, clip(q.capture_diff_lo), clip(q.capture_diff_hi))
    for v, w, mark, edge in ((q.capture_diff_lo, q.capture_diff_total_lo, '<', -LIM), (q.capture_diff_hi, q.capture_diff_total_hi, '>', LIM)):
        cut = [100 * abs(k) > LIM and k * edge > 0 for k in (v, w)]
        if any(cut):
            ax.plot([edge], [y], ls='', marker=mark, ms=2.4, color=hue if cut[0] else pale, mew=0, clip_on=False, zorder=5)


for i, task in enumerate(rows):
    y = TOP + (i + 0.5) * PITCH
    if i % 2 == 0:
        c.rect(4, y - PITCH / 2, 177, PITCH, fc=FOG, z=-6)
    if task in TASK_BREAK and i:
        c.line(4, y - PITCH / 2, 181, y - PITCH / 2, RULE, 0.6)
    name, source = TASK_NAME[task]
    c.text(6, y - 1.5, name, 6.2, INK, 'bold')
    c.text(6, y + 1.6, f'{source}, {int(tasks.loc[task, "test_cases"]):,} of {int(tasks.loc[task, "test_n"]):,}', 5.5, GRAY)
    for m in CAND:
        q = p[(p.task == task) & (p.model_new == m) & (p.model_ref == 'logistic')]
        if len(q):
            q = q.iloc[0]
            point(ax_b, 100 * q.share, y + OFF[m], m, ROSE_D, 100 * q.share_lo, 100 * q.share_hi)
            capture(ax_c, q, y + OFF[m], ROSE_D, ROSE_M)
        q = p[(p.task == task) & (p.model_new == m) & (p.model_ref == 'logistic_rcs')]
        if len(q):
            capture(ax_d, q.iloc[0], y + OFF[m], ROSE_D, ROSE_M)

c.line(4, BOT + 0.9, 181, BOT + 0.9, INK, 0.5)
c.text(6, POOL - 1.5, 'All tasks', 6.2, INK, 'bold')
c.text(6, POOL + 1.6, 'median share, pooled mean', 5.5, GRAY)
for m in CAND:
    for ref, axes in (('logistic', (ax_b, ax_c)), ('logistic_rcs', (None, ax_d))):
        q = pl[pl.pair == f'{m} for {ref}']
        if not len(q):
            continue
        q = q.iloc[0]
        if axes[0] is not None:
            axes[0].plot([100 * q.share_min, 100 * q.share_max], [POOL + OFF[m] * 0.85] * 2, color=INK, lw=0.8, zorder=2)
            point(axes[0], 100 * q.share_median, POOL + OFF[m] * 0.85, m, INK)
        point(axes[1], 100 * q.capture_mean, POOL + OFF[m] * 0.85, m, INK, 100 * q.capture_lo, 100 * q.capture_hi)

y = END + 9.2
x = model_key(c, 8, y, CAND, ROSE_D)
c.line(x + 2, y, x + 8, y, ROSE_D, 0.8, z=2)
c.text(x + 10, y, '95% interval, models fixed', 6.0, INK)
c.line(x + 44, y, x + 50, y, ROSE_M, 2.0, z=2)
c.text(x + 52, y, 'with development variability', 6.0, INK)
c.save('capture_differences')
