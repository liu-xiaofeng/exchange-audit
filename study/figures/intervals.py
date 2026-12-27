"""Uncertainty of the recurrence, and the recurring moves in the full replacement.

Inputs: results/recurrence/intervals.csv, recurrence/full_development.csv, tasks.csv
"""

from study.figures.style import FOG, GRAY, INK, ROSE_D, RULE, TASK_BREAK, TASK_NAME, TASK_ORDER, WHITE, Canvas, forest_axes, model_key, point, signed, table

ci = table('recurrence/intervals').set_index(['task', 'model'])
full = table('recurrence/full_development').set_index(['task', 'model'])
CAND = ['boost', 'resnet', 'transformer', 'tabicl']
rows = [t for t in TASK_ORDER if (t, 'boost') in ci.index]
assert len(rows) == 10 and len(ci) == len(full) == 40
OFF = dict(zip(CAND, [-2.7, -0.9, 0.9, 2.7]))
TOP, PITCH = 13.5, 8.3
END = TOP + len(rows) * PITCH
c = Canvas(END + 13.0)
c.panel(2, 4, 'a', 'More moves recur than reverse', 'Share that recurs minus share that reverses')
c.panel(92, 4, 'b', 'The replacement repeats them', 'Moves of the halves made again')
c.panel(140, 4, 'c', 'They need not add cases', 'Net cases among the recurring moves')
AX = (c.ax(48, TOP, 40, END - TOP), c.ax(143, TOP, 38, END - TOP), c.ax(95, TOP, 40, END - TOP))   # a, c, b
for a, lim, ticks, fmt in ((AX[0], (0, 70), [0, 20, 40, 60], None), (AX[1], (-40, 40), [-40, -20, 0, 20, 40], lambda t: '0' if t == 0 else signed(t, 0)),
                           (AX[2], (0, 100), [0, 25, 50, 75, 100], None)):
    forest_axes(a, 1, lim, ticks, **({'fmt': fmt} if fmt else {'ref': None}))
    a.set_ylim(END, TOP)
for a, ticks in ((AX[0], (20, 40, 60)), (AX[2], (25, 50, 75, 100))):
    for t in ticks:
        a.axvline(t, color=RULE, lw=0.4, zorder=0)
for a, words in zip(AX, ('Percentage points of the moves', 'Net cases per 1,000 places', 'Made again with all the data (%)')):
    a.set_xlabel(words)
for i, task in enumerate(rows):
    y = TOP + (i + 0.5) * PITCH
    if i % 2 == 0:
        c.rect(4, y - PITCH / 2, 177, PITCH, fc=FOG, z=-6)
    if task in TASK_BREAK and i:
        c.line(4, y - PITCH / 2, 181, y - PITCH / 2, RULE, 0.6)
    name, source = TASK_NAME[task]
    c.text(6, y - 1.5, name, 6.2, INK, 'bold')
    c.text(6, y + 1.6, source, 5.5, GRAY)
    for m in CAND:
        q, z, yy = ci.loc[(task, m)], full.loc[(task, m)], y + OFF[m]
        point(AX[0], q.difference, yy, m, ROSE_D, q.difference_lo, q.difference_hi)
        assert -40 <= q.net_per1000_lo and q.net_per1000_hi <= 40, (task, m, q.net_per1000_lo, q.net_per1000_hi)
        point(AX[1], q.net_per1000, yy, m, ROSE_D, q.net_per1000_lo, q.net_per1000_hi)
        AX[2].plot([z.one_half_also_full, z.recurring_also_full], [yy, yy], color=RULE, lw=0.8, zorder=1)
        AX[2].plot([z.one_half_also_full], [yy], 'o', ms=2.5, mfc=WHITE, mec=GRAY, mew=0.5, zorder=3)
        point(AX[2], z.recurring_also_full, yy, m, ROSE_D)
y = END + 10.6
x = model_key(c, 8, y, CAND, ROSE_D)
c.line(x + 2, y, x + 8, y, ROSE_D, 0.8, z=2)
c.text(x + 10, y, '95% interval, models fixed', 6.0, INK)
c.marker(x + 47.0, y, 'o', 2.8, WHITE, GRAY, 0.5)
c.text(x + 49.0, y, 'in B, moves on one half only', 6.0, INK)
c.save('intervals')
