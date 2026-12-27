"""Meaning of the 2 recurrences, in a synthetic population.

Input: results/simulation/preference.csv
"""
from study.figures.style import GRAY, INK, MID, ROSE_D, RULE, STEEL_D, AMBER, Canvas, signed, table

d = table('simulation/preference')
c = Canvas(62)
XLAB = 'Stable part of the difference between the methods (%)'
x = 100 * d.rho

c.panel(2, 4, 'a', 'Recurrence and reversal tell a preference from noise', 'One synthetic population of candidates, 20% capacity')
a = c.ax(15.0, 14.0, 56.0, 36.0)
a.plot(x, 100 * d.moved, color=MID, lw=1.6, zorder=2)
a.plot(x, d.same_share, color=ROSE_D, lw=1.8, zorder=4)
a.plot(x, d.opposite_share, color=STEEL_D, lw=1.8, zorder=4)
a.plot([0], [d.same_share.iloc[0]], ls='', marker='o', ms=4.0, mfc=INK, mec='white', mew=0.5, zorder=6, clip_on=False)
a.set(xlim=(0, 100), ylim=(0, 100), xticks=[0, 25, 50, 75, 100], yticks=[0, 25, 50, 75, 100])
a.set_xlabel(XLAB)
a.set_ylabel('Share (%)')
a.annotate('interchangeable methods:\nboth equally frequent', (0, d.same_share.iloc[0]), xytext=(8, 47), fontsize=5.5, color=INK, va='center',
           arrowprops=dict(arrowstyle='-', color=INK, lw=0.5, shrinkA=1, shrinkB=3))
c.text(73.0, 14.0 + 36.0 * (1 - 0.985), 'moves that recur', 5.7, ROSE_D, 'bold')
c.text(73.0, 14.0 + 36.0 * (1 - 0.245), 'places that move', 5.7, GRAY)
c.text(73.0, 14.0 + 36.0 * (1 - 0.02), 'moves that reverse', 5.7, STEEL_D, 'bold')

c.line(99.5, 2.0, 99.5, 60.0, RULE, 0.6)
c.panel(102.5, 4, 'b', 'Recurring moves need not add cases', 'Net cases among the recurring moves, per 1,000 places')
b = c.ax(116.0, 14.0, 44.0, 36.0)
b.axhline(0, color=GRAY, lw=0.6, ls=(0, (3, 2)), zorder=1)
b.plot(x, d.recurring_net_informative, color=AMBER, lw=1.8, zorder=3)
b.plot(x, d.recurring_net_unrelated, color=STEEL_D, lw=1.8, zorder=3)
b.set(xlim=(0, 100), ylim=(-25, 25), xticks=[0, 25, 50, 75, 100], yticks=[-20, -10, 0, 10, 20])
b.set_yticklabels([signed(v, 0) if v else '0' for v in (-20, -10, 0, 10, 20)])
b.set_xlabel(XLAB)
b.set_ylabel('Net cases')
yy = lambda v: 14.0 + 36.0 * (25 - v) / 50
c.text(162.0, yy(22.0), 'the preference', 5.7, INK, 'bold')
c.text(162.0, yy(22.0) + 2.7, 'predicts the event', 5.7, INK, 'bold')
c.text(162.0, yy(-20.5), 'the preference', 5.7, STEEL_D, 'bold')
c.text(162.0, yy(-20.5) + 2.7, 'is unrelated to it', 5.7, STEEL_D, 'bold')
c.save('simulation')
