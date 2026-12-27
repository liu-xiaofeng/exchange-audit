"""Capture difference, places moved and the difference in AUC across the main comparisons.

Inputs: results/replacement/primary.csv, replacement/auc_slope.csv
"""
import numpy as np

from study.figures.style import GRAY, INK, LAV, LAV_D, MID, ROSE, ROSE_D, RULE, Canvas, table

ALPHA = 0.20
slope = table('replacement/auc_slope').set_index('pairs')
prim = table('replacement/primary')
prim = prim[np.isclose(prim.alpha, ALPHA)]
alg = prim[(prim.kind == 'algorithm') & (prim.model_ref == 'logistic') & prim.model_new.isin(['boost', 'resnet', 'transformer', 'tabicl'])]
inf = prim[(prim.kind == 'information') & (prim.set_ref == 'base') & prim.model_new.isin(['logistic', 'boost'])]
meps = (alg.task == 'meps_admit').to_numpy()

c = Canvas(72)
c.panel(2, 4, 'a', 'Cases gained and the gain in AUC', 'All tasks, 20% capacity')
a = c.ax(18, 14.5, 62, 42)
a.axhline(0, color=GRAY, lw=0.6, ls=(0, (3, 2)), zorder=1)
a.axvline(0, color=GRAY, lw=0.6, ls=(0, (3, 2)), zorder=1)
k = slope.loc['all', 'slope']
xs = np.array([-1.0, max(100 * inf.auc_diff.max(), 100 * alg.auc_diff.max()) + 1])
a.plot(xs, k * xs, color=MID, lw=0.9, zorder=2)
a.scatter(100 * alg.auc_diff[~meps], 100 * alg.capture_diff[~meps], s=13, color=ROSE, edgecolors=ROSE_D, lw=0.4, zorder=3)
a.scatter(100 * alg.auc_diff[meps], 100 * alg.capture_diff[meps], s=15, color=ROSE_D, lw=0.7, edgecolors=INK, zorder=3)
a.scatter(100 * inf.auc_diff, 100 * inf.capture_diff, s=16, marker='D', color=LAV, edgecolors=LAV_D, lw=0.5, zorder=4)
a.set_xlabel('AUC difference (\u00d7100)')
a.set_ylabel('Capture difference (percentage points)')
a.text(19.5, 11.2, 'least squares\nthrough the origin', fontsize=5.5, color=GRAY, ha='right', va='center', linespacing=1.1)

c.line(92.5, 2.0, 92.5, 70.0, RULE, 0.6)
c.panel(96, 4, 'b', 'Places move without a gain in AUC', 'The same comparisons')
a = c.ax(112, 14.5, 62, 42)
a.axvline(0, color=GRAY, lw=0.6, ls=(0, (3, 2)), zorder=1)
a.scatter(100 * alg.auc_diff[~meps], 100 * alg.share[~meps], s=13, color=ROSE, edgecolors=ROSE_D, lw=0.4, zorder=3)
a.scatter(100 * alg.auc_diff[meps], 100 * alg.share[meps], s=15, color=ROSE_D, lw=0.7, edgecolors=INK, zorder=3)
a.scatter(100 * inf.auc_diff, 100 * inf.share, s=16, marker='D', color=LAV, edgecolors=LAV_D, lw=0.5, zorder=4)
a.set(ylim=(0, None))
a.set_xlabel('AUC difference (\u00d7100)')
a.set_ylabel('Places moved (%)')
y = 67.5
c.marker(20, y, 'o', 4.0, ROSE, ROSE_D, 0.4)
c.text(22, y, 'another method, same predictors', 6.0, INK)
c.marker(66, y, 'o', 4.1, ROSE_D, INK, 0.7)
c.text(68, y, 'the same in MEPS', 6.0, INK)
c.marker(98, y, 'D', 3.8, LAV, LAV_D, 0.5)
c.text(100, y, 'the same method, more predictors', 6.0, INK)
c.save('auc')
