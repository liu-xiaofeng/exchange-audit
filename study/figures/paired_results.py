"""The model that reached more cases on the 2 halves of a split.

Input: results/recurrence/paired_results.csv
"""
import numpy as np

from study.figures.style import BLUE, GRAY, INK, MID, ROSE, RULE, TASK_BREAK, TASK_NAME, TASK_ORDER, WHITE, Canvas, table

signs = table('recurrence/paired_results')
signs = signs[np.isclose(signs.alpha, 0.20)].set_index(['task', 'model'])
SIGNS = [('both_ahead', ROSE), ('signs_differ', '#D9DDE1'), ('tie', WHITE), ('both_behind', BLUE)]
TOP, PITCH = 11.5, 5.4
END = TOP + 10 * PITCH
c = Canvas(END + 9.0, width=140.0)
c.text(2, 4, 'The model that reached more cases on the two halves', 7.2, INK, 'bold')
c.text(2, 7.7, 'Number of results, 40 per task (four new models by 10 splits)', 6.0, GRAY)
a = c.ax(56, TOP, 82, END - TOP)
for k, task in enumerate(TASK_ORDER):
    counts, left = signs.loc[task][[key for key, _ in SIGNS]].sum(), 0
    assert counts.sum() == 40
    y = TOP + (k + 0.5) * PITCH
    if task in TASK_BREAK and k:
        c.line(2, y - PITCH / 2, 138, y - PITCH / 2, RULE, 0.6)
    name, source = TASK_NAME[task]
    c.text(2, y - 1.15, name, 5.9, INK, 'bold')
    c.text(2, y + 1.35, source, 5.3, GRAY)
    for key, hue in SIGNS:
        if counts[key]:
            a.barh(k, counts[key], left=left, height=0.66, color=hue, lw=0.5, edgecolor=MID if key == 'tie' else WHITE, zorder=2)
            a.text(left + counts[key] / 2, k, f'{int(counts[key])}', fontsize=5.8, ha='center', va='center_baseline', color=GRAY if key == 'tie' else INK, zorder=3)
            left += counts[key]
a.set(xlim=(0, 40), ylim=(9.5, -0.5), xticks=[], yticks=[])
for sp in a.spines.values():
    sp.set_visible(False)
n = signs[[k for k, _ in SIGNS]].sum()
assert n.sum() == 400
for k, (key, hue, words) in enumerate((('both_ahead', ROSE, 'new model ahead on both'), ('both_behind', BLUE, 'logistic regression ahead on both'),
                                       ('signs_differ', '#D9DDE1', 'the halves disagree'), ('tie', WHITE, 'a tie on a half'))):
    x0, y0 = (56.0, 56.0, 103.0, 103.0)[k], END + (3.2, 6.6, 3.2, 6.6)[k]
    c.rect(x0, y0 - 0.95, 1.9, 1.9, fc=hue, r=0.2, ec=MID if key == 'tie' else 'none', lw=0.45 if key == 'tie' else 0)
    c.text(x0 + 2.9, y0, f'{words} ({n[key]:.0f})', 5.8, INK)
c.save('paired_results')
