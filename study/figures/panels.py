"""Panels with results. Every function draws at the origin of the panel; sizes are in the docstrings."""
import numpy as np

from study.figures.canvas import (AI, AMBER, AMBER_L, AMBER_S, BLUE, BLUE_D, BLUE_L, BLUE_M, FOG, GRAY, INK, MARK, MID, NAME, PALE, ROSE, ROSE_D, ROSE_M, RULE, SIZE, SLATE,
                                  STEEL_D, STEEL_L, STEEL_M, T2, T3, TASK, TASKS, WHITE, gain_map, signed, table, warm_map)

ALPHA = 0.20
SHORT = {'boost': 'Boosting', 'resnet': 'Residual net', 'transformer': 'Transformer', 'tabicl': 'TabICLv2'}


def main():
    """The 40 replacements of logistic regression at 20% capacity."""
    p = table('replacement/primary')
    p = p[np.isclose(p.alpha, ALPHA) & (p.kind == 'algorithm') & (p.model_ref == 'logistic') & p.model_new.isin(AI)]
    assert len(p) == 40
    return p


def recur():
    r = table('recurrence/recurrence')
    r = r[np.isclose(r.alpha, ALPHA) & (r.reference == 'logistic') & r.model.isin(AI)].set_index(['task', 'model'])
    assert len(r) == 40 and (r.same_share > r.opposite_share).all()
    return r


def rows_of(cols, cell, gap):
    return cols * (cell + gap) - gap


def thousand(c, letter, title='Many places move for few more cases', sub='Per 1,000 places, medians of the 40 replacements'):
    """One square per place: 78 x 66 mm."""
    q = main()
    c.panel(letter, title, sub)
    COLS, CELL, GAP, X, Y = 50, 1.24, 0.3, 0.8, 11.0
    n, net = int(round(q.moved_per_1000.median())), q.net_per_1000
    c.waffle(X, Y, COLS, CELL, GAP, [ROSE if k < n else PALE for k in range(1000)], r=0.2)
    W, H = rows_of(COLS, CELL, GAP), rows_of(20, CELL, GAP)
    y = Y + H + 3.6
    c.text(X, y, f'{n} go to another person', T2 + 0.4, ROSE_D, 'bold')
    c.text(X + W, y, f'{1000 - n} stay', T2, GRAY, ha='right')
    m = net.median()
    y += 5.0                                                      # the added cases as squares of the same size
    for k in range(int(m)):
        c.rect(X + k * (CELL + GAP), y - CELL / 2, CELL, CELL, fc=INK, r=0.2, z=2)
    c.rect(X + int(m) * (CELL + GAP), y - CELL / 2, CELL * (m - int(m)), CELL, fc=INK, r=0.1, z=2)
    c.text(X + 7.4, y, f'{m:.1f} more cases are reached', T2 + 0.4, INK, 'bold')
    y += 6.4
    a = c.ax(X + 25.0, y, W - 25.0, 5.4)
    lo, hi = -48.0, 52.0
    assert net.min() > lo and net.max() < hi
    a.axvline(0, color=GRAY, lw=0.7, ls=(0, (3, 2)), zorder=1)
    a.plot(net, np.zeros(40), ls='', marker='|', ms=6.0, mew=0.8, color=ROSE_D, alpha=0.8, zorder=3)
    q1, q3 = net.quantile([0.25, 0.75])
    a.plot([q1, q3], [0.68, 0.68], color=INK, lw=1.8, solid_capstyle='butt', zorder=4)
    a.plot([m], [0.68], 'o', ms=3.8, mfc=INK, mec=WHITE, mew=0.5, zorder=5)
    a.set(xlim=(lo, hi), ylim=(-0.5, 1.0), yticks=[], xticks=[-40, -20, 0, 20, 40])
    a.set_xticklabels([signed(-40, 0), signed(-20, 0), '0', signed(20, 0), signed(40, 0)])
    a.spines['left'].set_visible(False)
    c.text(X, y + 0.9, 'Net cases in each', T3, INK)
    c.text(X, y + 3.9, 'of the 40; bar, IQR', T3, GRAY)


def scatter(c, letter, title='Few cases are gained per place moved', sub='Each symbol is one task and one new model; lines are 95% confidence intervals'):
    """Net cases against places moved: 96 x 66 mm."""
    q = main()
    c.panel(letter, title, sub)
    X, Y, W, H = 13.0, 12.0, 58.0, 42.0
    XMAX, YMAX = 400.0, 90.0
    a = c.ax(X, Y, W, H)
    x, y = q.moved_per_1000, q.net_per_1000
    assert x.max() < XMAX and q.net_per_1000_lo.min() > -YMAX and q.net_per_1000_hi.max() < YMAX
    for r in (20, 10, 0, -10, -20):
        a.plot([0, XMAX], [0, r / 100 * XMAX], color=GRAY if r == 0 else MID, lw=0.7 if r == 0 else 0.5, ls=(0, (3, 2)) if r == 0 else '-', zorder=1)
        c.text(X + W + 1.2, Y + H * (0.5 - r / 100 * XMAX / (2 * YMAX)), signed(r, 0) if r else '0', T3, GRAY)
    c.text(X + W + 7.0, Y + H * 0.5 - 3.0, 'net cases', T3, GRAY)
    c.text(X + W + 7.0, Y + H * 0.5, 'per 100', T3, GRAY)
    c.text(X + W + 7.0, Y + H * 0.5 + 3.0, 'moved', T3, GRAY)
    meps = (q.task == 'meps_admit').to_numpy()
    for r in q.itertuples():
        a.plot([r.moved_per_1000] * 2, [r.net_per_1000_lo, r.net_per_1000_hi], color=ROSE_M, lw=0.8, zorder=2)
    for m in AI:
        k = (q.model_new == m).to_numpy()
        a.plot(x[k & ~meps], y[k & ~meps], ls='', marker=MARK[m], ms=SIZE[m] + 0.4, mfc=ROSE, mec=ROSE_D, mew=0.6, zorder=4)
        a.plot(x[k & meps], y[k & meps], ls='', marker=MARK[m], ms=SIZE[m] + 0.4, mfc=ROSE_D, mec=INK, mew=0.7, zorder=5)
    a.plot([x.median()], [y.median()], ls='', marker='P', ms=7.0, mfc=INK, mec=WHITE, mew=0.8, zorder=6)
    a.set(xlim=(0, XMAX), ylim=(-YMAX, YMAX), xticks=[0, 100, 200, 300, 400], yticks=[-80, -40, 0, 40, 80])
    a.set_yticklabels([signed(-80, 0), signed(-40, 0), '0', signed(40, 0), signed(80, 0)])
    a.set_xlabel('Places moved per 1,000')
    a.set_ylabel('Net cases per 1,000 places')
    KX = X + W + 7.0
    for k, m in enumerate(AI):
        c.marker(KX + 0.8, Y + 0.6 + k * 3.6, MARK[m], SIZE[m] + 0.6, ROSE, ROSE_D, 0.6)
        c.text(KX + 2.8, Y + 0.6 + k * 3.6, SHORT[m], T3, INK)
    for k, (m, fc, ec, word) in enumerate((('o', ROSE_D, INK, 'hospital stays'), ('P', INK, WHITE, 'medians'))):
        c.marker(KX + 0.8, Y + H - 3.6 + k * 3.8, m, 4.4 if k == 0 else 6.2, fc, ec, 0.7)
        c.text(KX + 2.8, Y + H - 3.6 + k * 3.8, word, T3, INK)


ROW = {'nacc_dem': 'Dementia (NACC)', 'nacc_faq': 'Functional impairment (NACC)', 'a4_amyloid': 'Amyloid, trial screening (A4)', 'ideas_amyloid': 'Amyloid, practice (IDEAS)',
       'habshd_amyloid': 'Amyloid, community (HABS-HD)', 'nhanes_mort': 'Death in 5 years (NHANES)', 'support_mort': 'Death by day 180 (SUPPORT2)',
       'gusto_mort': 'Death by day 30 (GUSTO-I)', 'diab_readmit': 'Readmission (Diabetes)', 'meps_admit': 'Hospital stay (MEPS)'}


def recurrence(c, letter, w=88.0, h=54.0, title='The same people are moved again', sub='Of the places moved on one half, the share moved again on the other', label=35.5):
    """Share of moves that recur and that reverse, one row per task and new model: w x (h + 22) mm."""
    r = recur()
    c.panel(letter, title, sub)
    Y, X = 11.0, label
    a = c.ax(X, Y, w - X - 1.0, h)
    gap = 0.7
    keys = [(t, m) for t in TASKS for m in AI]
    pos = np.array([i + gap * (i // 4) for i in range(40)])
    span = pos[-1] + 1
    for i, k in enumerate(keys):
        q, y = r.loc[k], pos[i] + 0.5
        a.plot([100 * q.opposite_share, 100 * q.same_share], [y, y], color=ROSE_M, lw=1.0, zorder=2, solid_capstyle='butt')
        a.plot([100 * q.opposite_share], [y], ls='', marker='o', ms=2.7, mfc=WHITE, mec=GRAY, mew=0.6, zorder=3)
        a.plot([100 * q.same_share], [y], ls='', marker=MARK[k[1]], ms=SIZE[k[1]] - 0.7, mfc=ROSE_D, mec=WHITE, mew=0.3, zorder=4)
    for k in range(0, 10, 2):
        a.axhspan(pos[4 * k] - gap / 2, pos[4 * k + 3] + 1 + gap / 2, color=FOG, lw=0, zorder=0)
    a.set(xlim=(-1, 70), ylim=(span + 0.5, -0.4), xticks=[0, 20, 40, 60], yticks=[])
    a.spines['left'].set_visible(False)
    a.set_xlabel('Share of the places moved (%)')
    scale = h / (span + 0.9)
    for k, t in enumerate(TASKS):
        y = Y + scale * (pos[4 * k] + 2 + 0.4)
        c.text(X - 1.4, y, ROW[t], T3, INK, ha='right')
    y = Y + h + 10.6
    c.marker(1.4, y, 'o', 4.0, ROSE_D, WHITE, 0.4)
    c.text(3.4, y, f'the same way, median {100 * r.same_share.median():.0f}%', T3, ROSE_D, 'bold')
    c.marker(w / 2 + 1.4, y, 'o', 3.4, WHITE, GRAY, 0.7)
    c.text(w / 2 + 3.4, y, f'the opposite way, median {100 * r.opposite_share.median():.0f}%', T3, GRAY, 'bold')


def designs():
    """The two shares of every comparison under each design of the two development samples."""
    r = recur()
    u = table('recurrence/separate_units')
    u = u[np.isclose(u.alpha, ALPHA)]
    e = table('meps/periods')
    e = e[(e['first'] == '13-16') & (e.second == '18-21')].set_index(['sample', 'change'])
    x = table('recurrence/different_methods')
    x = x[np.isclose(x.alpha, ALPHA) & (x['first'] != x.second)]
    pool = table('recurrence/all_eligible')
    pool = pool[pool.design.str.startswith('all eligible')]
    assert (len(u), len(x), len(pool)) == (24, 60, 12)
    two = lambda q: (100 * q.same_share, 100 * q.opposite_share)
    out = [('Same new model on both halves', '10 tasks', [(m, *two(q)) for (t, m), q in r.iterrows()]),
           ('Different new models', 'six pairs of models, 10 tasks', [('logistic', *two(q)) for q in x.itertuples()]),
           ('No shared center or unit', 'six tasks', [(q.model, *two(q)) for q in u.itertuples()]),
           ('All eligible patients compete', 'dementia, three ways to allocate', [(q.model, q.same_share, q.opposite_share) for q in pool.itertuples()]),
           ('Separate calendar periods', 'hospital stays, two later samples',
            [(m, *e.loc[(s, f'any|logistic -> any|{m}'), ['same_share', 'opposite_share']]) for s in ('panels 22 and 23', 'panel 24') for m in AI])]
    assert all(s > o for _, _, v in out for _, s, o in v)
    return out


def harder(c, letter, w=86.0, h=54.0, title='Recurrence holds in harder tests', sub='The two development samples or models differ in more ways', label=43.0):
    """The shares under five designs: w x (h + 22) mm."""
    c.panel(letter, title, sub)
    D = designs()
    Y, n = 11.0, len(D)
    a = c.ax(label, Y, w - label - 13.5, h)
    rng = np.random.default_rng(3)
    for i, (head, note, v) in enumerate(D):
        if i % 2 == 0:
            a.axhspan(i - 0.5, i + 0.5, color=FOG, lw=0, zorder=0)
        for (m, s, o), dy in zip(v, rng.permutation(np.linspace(-0.28, 0.28, len(v)))):
            a.plot([o], [i + dy], ls='', marker='o', ms=2.7, mfc=WHITE, mec=GRAY, mew=0.6, zorder=3)
            a.plot([s], [i + dy], ls='', marker=MARK[m], ms=SIZE[m] - (1.3 if m == 'logistic' else 0.8), mfc=ROSE, mec=ROSE_D, mew=0.4, zorder=4)
        y = Y + h * (i + 0.5) / n
        for k, hue, x in ((2, STEEL_D, w - 7.4), (1, ROSE_D, w - 0.4)):
            med = float(np.median([q[k] for q in v]))
            a.plot([med, med], [i - 0.4, i + 0.4], color=hue, lw=1.5, zorder=5)
            c.text(x, y, f'{med:.0f}%', T2, hue, 'bold', ha='right')
        c.text(label - 1.6, y - 1.5, head, T3, INK, ha='right')
        c.text(label - 1.6, y + 1.5, note, T3 - 0.3, GRAY, ha='right')
    a.set(xlim=(-2, 70), ylim=(n - 0.5, -0.5), yticks=[], xticks=[0, 20, 40, 60])
    a.spines['left'].set_visible(False)
    a.set_xlabel('Share of the places moved (%)')
    total = sum(len(v) for _, _, v in D)
    c.text(w / 2, Y + h + 10.6, f'more moves recur than reverse in all {total} results; bars and numbers, medians', T3, INK, 'bold', ha='center')


def fx_of(x, w, lo, hi):
    return lambda v: x + w * (v - lo) / (hi - lo)


def drawn_axis(c, fx, y, ticks, fmt=None, size=T3):
    c.line(fx(ticks[0]), y, fx(ticks[-1]), y, INK, 0.6)
    for v in ticks:
        c.line(fx(v), y, fx(v), y + 0.9, INK, 0.6)
        c.text(fx(v), y + 2.9, fmt(v) if fmt else signed(v, 0) if v else '0', size, INK, ha='center')


def exchanges(c, letter, w=72.0, title='One new model, two different exchanges', sub='TabICLv2 for logistic regression, per 1,000 places'):
    """Places and cases gained and lost twice in 2 tasks: w x 62 mm."""
    c.panel(letter, title, sub)
    r, ci = recur(), table('recurrence/intervals').set_index(['task', 'model'])
    X, BW, TOP = 19.5, 24.0, 175.0
    fx = fx_of(X, 30.0, -10, 25)
    y0 = 12.4
    for t, head in (('nacc_dem', 'Dementia follow-up'), ('meps_admit', 'Hospital stays, whole year')):
        z, k = r.loc[(t, 'tabicl')], ci.loc[(t, 'tabicl')]
        per = 1000 / z.places
        c.text(0, y0, head, T2, INK, 'bold')
        c.text(w, y0, f'{1000 * z.change:.0f} moved, {100 * z.same_share:.0f}% recur', T3, GRAY, ha='right')
        for i, (word, places, cases, fc) in enumerate((('gained twice', z.gain_weight, z.gain_recurring, AMBER_S), ('lost twice', z.loss_weight, z.loss_recurring, STEEL_M))):
            y = y0 + 5.0 + 4.9 * i
            c.text(X - 1.6, y, word, T3, INK, ha='right')
            c.rect(X, y - 1.8, BW * per * places / TOP, 3.6, fc=fc, r=0.4, z=1)
            c.rect(X, y - 1.8, BW * per * cases / TOP, 3.6, fc=INK, r=0.4, z=2)
            c.text(X + BW * per * places / TOP + 1.4, y, f'{per * places:.0f} places, {per * cases:.1f} cases ({100 * cases / places:.0f}%)', T3 - 0.2, INK)
        net = per * (z.gain_recurring - z.loss_recurring)
        assert abs(net - k.net_per1000) < 1e-6
        y = y0 + 15.0
        c.text(X - 1.6, y, 'net cases', T3, INK, 'bold', ha='right')
        c.line(fx(0), y - 2.0, fx(0), y + 2.0, GRAY, 0.7, ls=(0, (2, 1.4)))
        c.whisker(fx, y, k.net_per1000_lo, k.net_per1000_hi, INK, 1.1)
        c.marker(fx(net), y, 'D', 4.4, INK, WHITE, 0.6)
        c.text(X + 31.5, y, f'{signed(net)} ({signed(k.net_per1000_lo)} to {signed(k.net_per1000_hi)})', T3 - 0.2, INK, 'bold')
        y0 += 22.6
    drawn_axis(c, fx, y0 - 4.4, [-10, 0, 10, 20])
    y = y0 + 2.4
    c.rect(X, y - 1.1, 2.2, 2.2, fc=INK, r=0.3)
    c.text(X + 3.4, y, 'cases among these people', T3, GRAY)


CLEAR = {'nacc_faq': 'Functional impairment', 'a4_amyloid': 'Amyloid, trial', 'ideas_amyloid': 'Amyloid, practice', 'habshd_amyloid': 'Amyloid, community', 'nhanes_mort': 'Death in 5 years',
         'support_mort': 'Death by day 180', 'gusto_mort': 'Death by day 30', 'diab_readmit': 'Readmission', 'meps_admit': 'Hospital stay'}


def limits(c, letter, w=104.0, h=52.0, title='Pairwise tables allow both gains and losses', sub='Net cases per 1,000 places in 17 comparisons with 95% CIs excluding zero'):
    """Limits from pairs of lists against the interval from all 4 lists: w x (h + 23) mm."""
    c.panel(letter, title, sub)
    b = table('recurrence/pairs_of_lists').merge(table('recurrence/intervals')[['task', 'model', 'net_per1000', 'net_per1000_lo', 'net_per1000_hi']], on=['task', 'model'])
    b = b[(b.net_per1000_lo > 0) | (b.net_per1000_hi < 0)].sort_values('net', ascending=False)
    assert len(b) == 17 and (b.low_free < 0).all() and (b.high_free > 0).all() and int(b.both_signs.sum()) == 15
    X, Y, LIM = 45.0, 11.0, 80.0
    p = h / len(b)
    fx = fx_of(X, w - X - 1.0, -LIM, LIM)
    low = lambda m: SHORT[m][0].lower() + SHORT[m][1:] if m in ('boost', 'resnet') else SHORT[m]
    for i, q in enumerate(b.itertuples()):
        y = Y + p * (i + 0.5)
        if i % 2 == 0:
            c.rect(0, y - p / 2, w, p, fc=FOG, z=-6)
        c.text(X - 2.0, y, f'{CLEAR[q.task]}, {low(q.model)}', T3 - 0.1, INK, ha='right')
        lo, hi = max(q.low_free, -LIM), min(q.high_free, LIM)
        c.rect(fx(lo), y - 1.05, fx(hi) - fx(lo), 2.1, fc='#C6CED6', z=1)
        for end, up in ((q.high_free, 1), (q.low_free, -1)):
            if up * end > LIM:
                c.marker(fx(up * (LIM - 1.6)), y, '>' if up > 0 else '<', 3.4, GRAY, 'none', 0, z=6)
        c.rect(fx(q.low), y - 0.55, fx(q.high) - fx(q.low), 1.1, fc='#EE9FB5' if q.both_signs else '#86B6DA', z=2)
        c.whisker(fx, y, q.net_per1000_lo, q.net_per1000_hi, INK, 0.9, cap=0.6, z=4)
        c.marker(fx(q.net), y, MARK[q.model], SIZE[q.model] - 0.4, INK, WHITE, 0.5, z=5)
    c.line(fx(0), Y - 0.6, fx(0), Y + h, INK, 0.7, ls=(0, (3, 2)), z=3)
    drawn_axis(c, fx, Y + h + 0.4, [-80, -40, 0, 40, 80])
    c.text(fx(-40), Y + h + 6.6, 'the recurring moves lose cases', T3, GRAY, ha='center')
    c.text(fx(40), Y + h + 6.6, 'gain cases', T3, GRAY, ha='center')
    y = Y + h + 11.0
    c.line(0.2, y, 4.4, y, INK, 0.9)
    c.marker(2.3, y, 'o', 4.0, INK, WHITE, 0.4)
    c.text(5.6, y, 'four lists, 95% CI', T3, INK)
    c.rect(31.0, y - 1.05, 4.2, 2.1, fc='#C6CED6')
    c.text(36.4, y, 'pairs of lists', T3, INK)
    c.rect(55.6, y - 0.8, 4.2, 1.6, fc='#EE9FB5')
    c.text(61.0, y, 'with pattern sizes', T3, INK)
    c.rect(83.4, y - 0.8, 4.2, 1.6, fc='#86B6DA')
    c.text(88.8, y, 'one sign', T3, INK)


def four(c, x, y, on, s=2.0):
    """The 4 lists of a split: a square for a list that a count refers to, a dot for a list that does not matter for it."""
    for k in range(4):
        left, hue = x + k * (s + 0.55) + (0.9 if k > 1 else 0), BLUE_D if k % 2 == 0 else ROSE_D
        if on[k]:
            c.rect(left, y - s / 2, s, s, fc=hue, ec=hue, lw=0.6, r=0.35, z=3)
        else:
            c.marker(left + s / 2, y, 'o', 1.9, MID, 'none', 0, z=3)


def ledger(c, letter, w=72.0, title='Seven counts recover gains and losses', sub='Cases: people with a hospital stay, one split', step=4.55):
    """The worked example of the 7 counts: w x 66 mm."""
    c.panel(letter, title, sub)
    q = table('recurrence/seven_counts_splits')
    q = q[(q.task == 'meps_admit') & (q.model == 'tabicl') & (q.split == 1)].iloc[0]
    n = {k: int(round(q[k])) for k in q.index[5:]}
    C1, N1, C2, N2 = (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)
    both = lambda *a: tuple(max(v) for v in zip(*a))
    new, cur, every = both(N1, N2), both(C1, C2), (1, 1, 1, 1)
    BLOCK = [([('', 'both new lists', new, 'both new'), ('\u2212', 'and current list 1', both(new, C1), 'both new, current 1'), ('\u2212', 'and current list 2', both(new, C2), 'both new, current 2'),
               ('+', 'all four lists', every, 'all four')], 'gained twice', AMBER_S),
             ([('', 'both current lists', cur, 'both current'), ('\u2212', 'and new list 1', both(cur, N1), 'both current, new 1'), ('\u2212', 'and new list 2', both(cur, N2), 'both current, new 2'),
               ('+', 'all four lists', every, 'all four')], 'lost twice', STEEL_M)]
    XI, XW, XV = 5.0, 18.6, w - 13.0
    y = 11.2
    c.text(XI + 2.3, y, 'half 1', 6.2, GRAY, ha='center')
    c.text(XI + 8.3, y, 'half 2', 6.2, GRAY, ha='center')
    c.text(XW, y, 'cases on', T3, GRAY)
    y += 3.9
    for lines, name, fc in BLOCK:
        total = 0
        for sign, word, on, key in lines:
            total += (-1 if sign == '\u2212' else 1) * n[key]
            four(c, XI, y, on)
            c.text(XW, y, word, T3 + 0.1, INK)
            c.text(XV - 9.0, y, sign, T2, INK, 'bold', ha='right')
            c.text(XV, y, f'{n[key]:,}', T2, INK, ha='right')
            y += step
        assert total == n[name], (total, n[name])
        c.line(XV - 12.0, y - step / 2 - 0.1, XV + 1.0, y - step / 2 - 0.1, INK, 0.7)
        c.rect(XW - 1.4, y - 2.0, XV - XW + 2.6, 4.0, fc=fc, r=1.2, z=1)
        c.text(XW, y, f'cases {name}', T2, INK, 'bold')
        c.text(XV, y, f'{n[name]:,}', T2, INK, 'bold', ha='right')
        y += step + 1.7
    net = n['gained twice'] - n['lost twice']
    assert net == int(round(q.net))
    c.line(XV - 12.0, y - 3.1, XV + 1.0, y - 3.1, INK, 0.7)
    c.text(XW, y, 'net cases', T2, INK, 'bold')
    c.text(XV, y, signed(net, 0), 9.6, INK, 'bold', ha='right')


BIRTH, OTHER = AMBER, STEEL_D


def paired(c, blocks, w, lo, hi, ticks, label, head, step=3.2):
    """Two estimates per row with their difference: rows of (name, [(value, lo, hi, color, marker, filled), ...], difference). A block can end
    with 2 numbers of places and what a part of the people holds of them: (words, first, second), (words, (number, percentage) of the first,
    of the second, difference of the percentages with its limits). Returns the y below the axis."""
    X, W, XV, XD = 25.0, 34.0, 61.2, w - 9.4
    fx, y, first = fx_of(X, W, lo, hi), 12.6, True
    for title, pitch, rows, *foot in blocks:
        body = 4.2 + sum(pitch if len(v) > 1 else step + 0.9 for _, v, _ in rows)
        height = body + 9.2 * len(foot)
        c.rect(0, y - 2.4, w, height + 0.4, fc=FOG, r=0.8, z=-6)
        c.text(1.4, y, title, T2, INK, 'bold')
        if first and any(d is not None for *_, d in rows):
            c.text(w - 1.0, y, head, T3 - 0.2, GRAY, ha='right')
            first = False
        c.line(fx(0), y + 2.3, fx(0), y - 2.0 + body, GRAY, 0.7, ls=(0, (3, 2)), z=0)
        y += 4.2 + max(0, pitch - step - 4.5) * 0.6                 # estimates in the middle of a high row
        for name, values, difference in rows:
            two = len(values) > 1
            mid = y + (step / 2 if two else 0)
            c.text(X - 2.0, mid, name, T3, INK, ha='right')
            for k, (v, a, b, hue, mark, filled) in enumerate(values):
                yy = y + step * k
                c.whisker(fx, yy, a, b, hue, 1.2)
                c.marker(fx(v), yy, mark, 4.8 if mark == 'o' else 4.2, hue if filled else WHITE, WHITE if filled else hue, 0.6 if filled else 1.1)
                c.text(XV + 4.6, yy, signed(v), T3 + 0.1, INK, 'bold' if filled else 'normal', ha='right')
            if difference is not None:
                v, a, b = difference
                clear = a > 0 or b < 0
                c.text(XD, y, signed(v), T3 + 0.1, INK, 'bold' if clear else 'normal', ha='center')
                c.text(XD, y + step, f'({signed(a)} to {signed(b)})', T3 - 0.2, INK, ha='center')
            y += pitch if two else step + 0.9
        y += 1.7 - max(0, pitch - step - 4.5) * 0.6
        for (words, *places), (part, *held, (v, a, b)) in foot:
            c.line(1.4, y - 3.6, w - 1.0, y - 3.6, RULE, 0.6)
            c.text(1.4, y - 1.1, words, T3, INK)
            c.text(1.4, y + 3.0, part, T3, INK)
            for x, n, (cases, share), filled in ((27.6, places[0], held[0], False), (45.6, places[1], held[1], True)):
                c.marker(x, y - 1.1, 'o', 4.4 if filled else 3.8, GRAY if filled else WHITE, WHITE if filled else GRAY, 0.5 if filled else 1.0)
                c.text(x + 1.6, y - 1.1, f'{n:.0f}', T3, INK, 'bold' if filled else 'normal')
                c.text(x + 1.6, y + 3.0, f'{cases:.1f} ({share:.1f}%)', T3, INK, 'bold' if filled else 'normal')
            c.text(w - 1.0, y - 1.1, 'percentage points', T3 - 0.2, GRAY, ha='right')
            c.text(w - 1.0, y + 3.0, f'({signed(a)} to {signed(b)})', T3 - 0.2, INK, ha='right')
            c.text(w - 17.0, y + 3.0, signed(v), T3 + 0.1, INK, 'bold' if a > 0 or b < 0 else 'normal', ha='right')
            y += 9.2
    y -= 1.0
    drawn_axis(c, fx, y, ticks)
    c.text(X + W / 2, y + 6.2, label, T3 + 0.2, INK, ha='center')
    return y + 10.0


def reasons(c, letter, w=87.0, title='Net cases from recurring changes', sub='TabICLv2 for logistic regression, net cases per 1,000 places', pitch=7.7):
    """Births and other stays, with models trained on the whole year or on the months counted: w x 95 mm."""
    c.panel(letter, title, sub)
    h = table('meps/later_window').set_index(['sample', 'trained', 'counted'])
    d = table('meps/later_window_contrasts').set_index(['sample', 'counted'])
    r = table('meps/recurring_by_reason').set_index(['rule', 'reference', 'model']).loc[('one list', 'logistic', 'tabicl')]
    REASON = (('birth', 'childbirth only', BIRTH), ('target', 'other or unknown', OTHER))
    one = lambda q, k, hue, filled: (*(q[f'{k}_net{e}'] for e in ('', '_lo', '_hi')), hue, 'o', filled)
    blocks = [('Whole year, panels 22 and 23', 0, [(name, [one(r, k, hue, True)], None) for k, name, hue in REASON])]
    for s, name_ in (('panels 22 and 23', 'July to December, panels 22 and 23'), ('panel 24', 'July to December, Panel 24')):
        q = d.loc[(s, 'late')]
        blocks.append((name_, pitch, [(name, [one(h.loc[(s, k_, 'late')], k, hue, k_ == 'late') for k_ in ('year', 'late')],
                                     tuple(q[f'{k}_difference{e}'] for e in ('', '_lo', '_hi'))) for k, name, hue in REASON],
                       (('Places gained twice', q.places_gained_year, q.places_gained_window),
                        ('by target cases', *((q[f'target_gained_{k}'], q[f'target_share_gained_{k}']) for k in ('year', 'window')),
                         tuple(q[f'target_share_gained_difference{e}'] for e in ('', '_lo', '_hi'))))))
    y = paired(c, blocks, w, -5, 20, [-5, 0, 5, 10, 15, 20], 'Net cases per 1,000 places (95% CI)', 'difference (95% CI)')
    c.marker(3.0, y, 'o', 4.8, GRAY, WHITE, 0.5)
    c.text(5.2, y, 'trained on the stays shown', T3, INK)
    c.marker(43.6, y, 'o', 4.8, WHITE, GRAY, 1.1)
    c.text(45.8, y, 'trained on the whole year', T3, INK)


def changes(c, letter, w=87.0, title='A new training outcome or a new method', sub='Change in the percentage of target cases selected', pitch=15.8):
    """Training the regression on the intended stays against replacing it: w x 95 mm."""
    c.panel(letter, title, sub)
    y_, q_ = table('meps/training_outcome'), table('meps/july_contrasts').set_index(['sample', 'contrast'])
    y_ = y_[np.isclose(y_.alpha, ALPHA) & (y_.models == 'as analyzed')].set_index(['sample', 'contrast', 'model'])
    YEAR = {'outcome': ('training on the target', 'logistic'), 'method': ('change of method, any stay, from logistic', 'mean of 4'),
            'difference': ('training on the target minus change of method, from logistic', 'mean of 4')}
    LATE = {'outcome': 'another training outcome', 'method': 'another algorithm', 'difference': 'outcome minus algorithm'}
    year = lambda s, k: tuple(y_.loc[(s, *YEAR[k]), ['estimate', 'lo', 'hi']])
    late = lambda s, k: tuple(q_.loc[(s, LATE[k]), ['points', 'lo', 'hi']])
    SAMPLES = (('panels 22 and 23', 'panels 22 and 23'), ('panel 24', 'Panel 24'))
    blocks = [(head, pitch, [(name, [(*get(s, 'outcome'), BLUE_D, 'o', True), (*get(s, 'method'), ROSE_D, 's', True)], get(s, 'difference')) for s, name in SAMPLES])
              for head, get in (('Whole year', year), ('July to December', late))]
    y = paired(c, blocks, w, -2, 9, [-2, 0, 2, 4, 6, 8], 'Change, percentage points (95% CI)', 'difference (95% CI)', step=3.8)
    c.marker(3.0, y, 'o', 4.8, BLUE_D, WHITE, 0.5)
    c.text(5.2, y, 'regression, new outcome', T3, INK)
    c.marker(43.6, y, 's', 4.2, ROSE_D, WHITE, 0.5)
    c.text(45.8, y, 'four new methods, mean', T3, INK)


def who(c, letter, w=180.0, title='Places gained and lost after retraining regression on the target outcome, July to December',
        sub='Target cases whose selection changes with the regressions of both development periods or of only one of them'):
    """Men and women by age, July to December: w x 47 mm."""
    c.panel(letter, title, sub)
    g = table('meps/group_pairs').set_index(['window', 'sample', 'group']).loc['late']
    GROUP = [('all', 'All target cases'), ('men', 'Men'), ('women 45+', 'Women aged \u226545'), ('women 18-44', 'Women aged 18\u201344')]
    Y, P, LAB, LEFT, RIGHT, GAP, N = 19.0, 5.4, 26.0, 28.0, 24.4, 4.0, 24.0
    W = (w - LAB - GAP) / 2 - N
    for j, (s, note) in enumerate((('panels 22 and 23', 'Panels 22 and 23'), ('panel 24', 'Panel 24'))):
        x0 = LAB + j * (W + N + GAP)
        fx = fx_of(x0, W, -LEFT, RIGHT)
        c.text(x0, Y - 7.8, note, T2, INK, 'bold')
        c.line(x0, Y - 5.9, x0 + W + N, Y - 5.9, RULE, 0.6)
        c.text(fx(0) - 1.6, Y - 4.3, 'lose a place', T3, GRAY, ha='right')
        c.text(fx(0) + 1.6, Y - 4.3, 'gain a place', T3, GRAY)
        c.text(x0 + W + N - 1.0, Y - 4.3, 'cases selected', T3, GRAY, ha='right')
        assert abs(g.loc[(s, 'all'), 'net'] - sum(g.loc[(s, k), 'net'] for k, _ in GROUP[1:])) < 1e-6
        for i, (k, label) in enumerate(GROUP):
            q, y = g.loc[(s, k)], Y + P * i + (0.8 if i else 0)
            strong = 'bold' if i == 0 else 'normal'
            if i % 2:
                c.rect(x0, y - P / 2, W + N, P, fc=FOG, z=-6)
            if j == 0:
                c.text(LAB - 2.0, y, label, T3, INK, strong, ha='right')
            for side, kind in ((-1, 'lost'), (1, 'gained')):
                twice, once = q[f'{kind}_twice'], q[f'{kind}_first'] + q[f'{kind}_second'] - 2 * q[f'{kind}_twice']
                assert once > -1e-6 and 100 * (twice + once) / q.cases < min(LEFT, RIGHT) - 5
                f = 100 / q.cases
                a, b = fx(0), fx(side * twice * f)
                e = fx(side * (twice + once) * f)
                c.rect(min(a, b), y - 1.7, abs(b - a), 3.4, fc=BLUE_D, z=1)
                c.rect(min(b, e), y - 1.7, abs(e - b), 3.4, fc=BLUE_M, z=1)
                if round(twice + once) == 0:
                    c.text(e + side * 1.4, y, '0', T3, GRAY, ha='left' if side > 0 else 'right')
                    continue
                num = [(f'{twice:.0f}', INK, 'bold')] + ([(f'+{once:.0f}', GRAY, 'normal')] if round(once) else [])
                dx = 1.4
                for word, hue, weight in num if side > 0 else num[::-1]:
                    c.text(e + side * dx, y, word, T3, hue, weight, ha='left' if side > 0 else 'right')
                    dx += 1.35 * len(word) + (0.9 if side > 0 else 0.6)
            right = x0 + W + N - 1.0
            c.text(right, y, f'of {q.cases:.0f}', T3, GRAY, ha='right')
            c.text(right - 8.0, y, f'{q.after:.0f}', T3, INK, 'bold', ha='right')
            c.arrow(right - 15.6, y, right - 12.6, y, GRAY, 0.6, head=1.9)
            c.text(right - 16.4, y, f'{q.before:.0f}', T3, INK, strong, ha='right')
        bottom = Y + 3.5 * P + 0.8
        c.line(x0, Y + P / 2 + 0.4, x0 + W + N, Y + P / 2 + 0.4, RULE, 0.6)
        c.line(fx(0), Y - P / 2 - 0.6, fx(0), bottom, INK, 0.7)
        y = bottom + 0.4
        drawn_axis(c, fx, y, [-20, -10, 0, 10, 20], fmt=lambda v: f'{abs(v)}')
        c.text(fx(0), y + 6.2, '% of the target cases in each group', T3 + 0.1, INK, ha='center')
    y = bottom + 4.2
    c.rect(0.0, y - 1.1, 2.2, 2.2, fc=BLUE_D, r=0.3)
    c.text(3.4, y, 'both periods', T3, GRAY)
    c.rect(0.0, y + 2.8, 2.2, 2.2, fc=BLUE_M, r=0.3)
    c.text(3.4, y + 3.9, 'one period', T3, GRAY)


def blocks():
    """Places moved, net cases, and the shares that recur and reverse, 10 tasks x 4 new models each."""
    q, r = main().set_index(['task', 'model_new']), recur()
    grid = lambda d, col, f=1.0: np.array([[f * d.loc[(t, m), col] for m in AI] for t in TASKS])
    sure = np.array([[q.loc[(t, m), 'net_per_1000_lo'] > 0 or q.loc[(t, m), 'net_per_1000_hi'] < 0 for m in AI] for t in TASKS])
    return grid(q, 'moved_per_1000'), grid(q, 'net_per_1000'), sure, grid(r, 'same_share', 100), grid(r, 'opposite_share', 100)


def heat(c, letter, w=180.0, title='Ten tasks, four new models', sub='Each new model replaces logistic regression; 20% of the evaluation participants receive a place'):
    """Three blocks of 10 x 4 results with medians: w x 77 mm."""
    c.panel(letter, title, sub)
    moved, net, sure, same, opposite = blocks()
    LAB, G, Y, CH = 44.0, 4.0, 20.6, 4.55
    BW = (w - LAB - 2 * G) / 3
    CW = BW / 4
    for i, t in enumerate(TASKS):
        c.text(0, Y + (i + 0.5) * CH, TASK[t][0], T3, INK)
        c.text(LAB - 1.6, Y + (i + 0.5) * CH, TASK[t][1], T3 - 0.3, GRAY, ha='right')
    ym = Y + 10 * CH + 1.2
    c.text(0, ym + CH / 2, 'Median of the ten tasks', T3, INK, 'bold')
    HEAD = [('Places moved per 1,000', None, moved, None, warm_map(), 0, 520, lambda v: f'{v:.0f}'),
            ('Net cases per 1,000 places', 'bold: 95% CI excludes 0', net, sure, gain_map(), -60, 60, lambda v: signed(v)),
            ('Moves that recur, in %', 'small: moves that reverse', same, None, warm_map(), 0, 95, lambda v: f'{v:.0f}')]
    for b, (name, note, v, bold, cmap, lo, hi, fmt) in enumerate(HEAD):
        x = LAB + b * (BW + G)
        c.text(x + 0.4, Y - 8.4, name, T2, INK, 'bold')
        if note:
            c.text(x + 0.4, Y - 5.2, note, T3 - 0.2, GRAY)
        for j, m in enumerate(AI):
            c.text(x + (j + 0.5) * CW, Y - 1.8, {'boost': 'Boosting', 'resnet': 'Res. net', 'transformer': 'Transf.', 'tabicl': 'TabICL'}[m], T3 - 0.3, ROSE_D, ha='center')
        c.line(x + 0.4, ym - 0.6, x + BW - 0.4, ym - 0.6, INK, 0.6)
        if b < 2:
            c.heat(x, Y, v, CW, CH, cmap, lo, hi, fmt, bold=bold)
        else:
            c.heat(x, Y, v, CW, CH, cmap, lo, hi, lambda s: '')
            for i in range(10):
                for j in range(4):
                    c.text(x + (j + 0.5) * CW - 0.5, Y + (i + 0.5) * CH + 0.05, f'{same[i, j]:.0f}', T3, INK, ha='right', zorder=3)
                    c.text(x + (j + 0.5) * CW + 1.6, Y + (i + 0.5) * CH + 0.05, f'{opposite[i, j]:.0f}', T3 - 0.5, GRAY, ha='left', zorder=3)
        for j in range(4):
            med = float(np.median(v[:, j]))
            if b < 2:
                c.text(x + (j + 0.5) * CW, ym + CH / 2, fmt(med), T3, INK, 'bold', ha='center')
            else:
                c.text(x + (j + 0.5) * CW - 0.5, ym + CH / 2, f'{med:.0f}', T3, INK, 'bold', ha='right')
                c.text(x + (j + 0.5) * CW + 1.6, ym + CH / 2, f'{np.median(opposite[:, j]):.0f}', T3 - 0.5, GRAY, ha='left')


def eligible(c, letter, w=180.0, title='Three of four eligible patients have no recorded outcome', sub='11,571 people without dementia at an index visit at the 18 evaluation centers'):
    """The eligible patients by recorded outcome and by reason: w x 34 mm."""
    c.panel(letter, title, sub)
    u = table('nacc_unrecorded').set_index('reason').people
    known, cases = 2993, 348
    N = known + int(u['all'])
    assert N == 11571
    PART = [(cases, INK, 'Dementia', WHITE), (known - cases, BLUE_M, 'No dementia at 5 years', INK), (int(u['no later']), '#DDE2E7', 'No later visit', INK),
            (int(u['too recent']), '#CBD3DA', 'Window still open', INK), (int(u['later']), '#BFC9D3', 'Later visit', INK), (int(u['died']), '#AEB9C4', 'Died', INK)]
    assert sum(p[0] for p in PART) == N
    x, Y, H = 0.0, 16.4, 8.6
    k = w / N
    for i, (n, fc, word, tc) in enumerate(PART):
        c.rect(x, Y, k * n, H, fc=fc, ec=WHITE, lw=0.8, z=2)
        wide = k * n > 14
        if i == 0:
            c.text(x, Y + H + 2.6, 'Dementia', T3, INK, 'bold')
            c.text(x, Y + H + 5.7, f'{n:,}', T3, INK)
        elif wide:
            c.text(x + k * n / 2, Y + H / 2 - 1.5, word if k * n > 27 else 'No dementia', T3, tc, ha='center', zorder=4)
            c.text(x + k * n / 2, Y + H / 2 + 1.6, f'{n:,}', T3, tc, 'bold', ha='center', zorder=4)
        else:
            c.text(x + k * n / 2, Y + H + 2.6, word, T3 - 0.2, INK, ha='center')
            c.text(x + k * n / 2, Y + H + 5.7, f'{n:,}', T3 - 0.2, INK, ha='center')
        x += k * n
    for a, b, word, hue in ((0, k * known, f'Diagnosis recorded: {known:,} ({100 * known / N:.0f}%)', BLUE_D), (k * known + 0.6, w, f'No diagnosis recorded: {N - known:,} ({100 * (N - known) / N:.0f}%)', STEEL_D)):
        c.line(a, Y - 1.4, b, Y - 1.4, hue, 1.2)
        c.text(a, Y - 3.8, word, T2, hue, 'bold')


RULES = [('single list', 'One list for all'), ('within stage', 'Within each stage'), ('within center and stage', 'Within center and stage')]


def rules(c, letter, w=86.0, title='Recorded dementia cases reached', sub='By regression (blue bars) and change with each new model', pitch=14.2):
    """Three ways to allocate the places among all eligible patients: w x 65 mm."""
    c.panel(letter, title, sub)
    q = table('replacement/allocation_rules').set_index(['design', 'model'])
    LAB, B, X, Y, P = 1.6, 24.0, 40.0, 12.4, pitch
    fx = fx_of(X, w - X - 2.0, -7, 13)
    c.line(fx(0), Y - 1.0, fx(0), Y + 3 * P - 0.8, GRAY, 0.7, ls=(0, (3, 2)))
    for i, (key, head) in enumerate(RULES):
        y = Y + P * i
        if i % 2 == 0:
            c.rect(0, y - 0.8, w, P - 0.4, fc=FOG, r=0.8, z=-6)
        z = q.loc[f'all eligible, {key}'].loc[AI]
        ref = z.capture_ref.iloc[0]
        assert np.allclose(z.capture_ref, ref)
        c.text(LAB, y + 2.6, head, T2, INK, 'bold')
        c.text(LAB, y + 5.8, f'{z.moved.min():.0f}\u2013{z.moved.max():.0f}% of places moved', T3, GRAY)
        c.rect(LAB, y + 8.2, B, 3.0, fc=BLUE_L, r=0.5, z=1)                       # all recorded cases
        c.rect(LAB, y + 8.2, B * ref / 100, 3.0, fc=BLUE, r=0.5, z=2)
        c.text(LAB + B + 1.3, y + 9.75, f'{ref:.1f}%', T2, BLUE_D, 'bold')
        for j, m in enumerate(AI):
            yy = y + (1.5 + 3.3 * j) * P / 14.2
            c.whisker(fx, yy, z.capture_diff_lo[m], z.capture_diff_hi[m], ROSE_D, 1.0)
            c.marker(fx(z.capture_diff[m]), yy, MARK[m], SIZE[m] + 0.8, ROSE, ROSE_D, 0.6)
    y = Y + 3 * P - 0.4
    drawn_axis(c, fx, y, [-5, 0, 5, 10])
    c.text(fx(3.0), y + 6.2, 'Change, percentage points (95% CI)', T3 + 0.1, INK, ha='center')
    for j, m in enumerate(AI):
        x = 4.0 + 21.0 * j
        c.marker(x, y + 10.4, MARK[m], SIZE[m] + 0.6, ROSE, ROSE_D, 0.6)
        c.text(x + 2.0, y + 10.4, SHORT[m], T3, INK)


def unknown(c, letter, w=90.0, title='Places gained twice and lost twice', sub='Transformer for logistic regression, per 1,000 places', pitch=14.2):
    """Recurring moves by recorded outcome, three ways to allocate: w x 62 mm."""
    c.panel(letter, title, sub)
    q = table('recurrence/all_eligible').set_index(['design', 'model'])
    X, Y, P = 32.0, 12.4, pitch
    k = (w - X - 14.0) / 152.0
    for i, (key, _) in enumerate(RULES):
        z, y = q.loc[(f'all eligible, {key}', 'transformer')], Y + P * i
        if i % 2 == 0:
            c.rect(0, y - 0.8, w, P - 0.4, fc=FOG, r=0.8, z=-6)
        for j, (kind, dark, pale) in enumerate((('gained', AMBER_S, AMBER_L), ('lost', STEEL_M, STEEL_L))):
            yy = y + 3.4 + 5.4 * j
            n, cases, share = z[f'{kind}_twice'], z[f'cases_{kind}_twice'], z[f'{kind}_unrecorded'] / 100
            parts = [(cases, INK, 'none'), (n * (1 - share) - cases, dark, 'none'), (n * share, pale, dark)]
            assert min(p[0] for p in parts) >= 0
            x = X
            for v, fc, ec in parts:
                c.rect(x, yy - 2.0, k * v, 4.0, fc=fc, ec=ec, lw=0.6 if ec != 'none' else 0, z=2 if ec == 'none' else 1)
                x += k * v
            c.text(X - 1.6, yy, f'{kind} twice', T3, INK, ha='right')
            c.text(x + 1.2, yy, f'{n:.0f}', T2, INK, 'bold')
            if k * n * share > 14:
                c.text(X + k * n * (1 - share) + k * n * share / 2, yy + 0.05, f'{100 * share:.0f}% not recorded', T3 - 0.2, INK, ha='center', zorder=4)
        c.text(0.8, y + 1.6, {'single list': 'One list', 'within stage': 'By stage', 'within center and stage': 'By center,'}[key], T3, INK, 'bold')
        if key == 'within center and stage':
            c.text(0.8, y + 4.6, 'stage', T3, INK, 'bold')
    y = Y + 3 * P + 1.8
    for x, fc, ec, word in ((0.8, INK, 'none', 'dementia'), (19.0, AMBER_S, 'none', ''), (22.0, STEEL_M, 'none', 'no dementia'), (43.5, AMBER_L, AMBER_S, ''), (46.5, STEEL_L, STEEL_M, 'not recorded')):
        c.rect(x, y - 1.1, 2.2, 2.2, fc=fc, ec=ec, lw=0.6 if ec != 'none' else 0, r=0.3)
        if word:
            c.text(x + 3.2, y, word, T3, INK)


def forest(c, letter=None, w=180.0, row=3.45, title='', sub=None, plus=False):
    """All 40 replacements as a table with a forest plot: w x (10 tasks x (4 rows + 1.9 mm) + 22) mm."""
    q = main().set_index(['task', 'model_new'])
    COL = {'model': 45.0, 'moved': 77.0, 'gain': 96.5, 'loss': 112.5, 'ci': 148.0}
    XF, WF = 151.5, w - 151.5 - 3.4
    num = (lambda v: signed(v)) if plus else (lambda v: signed(v).replace('+', ''))
    fx = fx_of(XF, WF, -80, 80)
    HY = 3.0
    per = lambda z, v: 1000 * v / z.places
    c.text(0, HY + 3.2, 'Task and source', T3, INK, 'bold')
    c.text(COL['model'], HY + 3.2, 'New model', T3, INK, 'bold')
    c.text((COL['moved'] - 11.0 + COL['ci']) / 2, HY - 0.6, 'Per 1,000 places', T3, INK, 'bold', ha='center')
    c.line(COL['moved'] - 11.0, HY + 1.2, COL['ci'], HY + 1.2, GRAY, 0.5)
    for key, words in (('moved', 'Moved'), ('gain', 'Cases gained'), ('loss', 'Cases lost'), ('ci', 'Net cases (95% CI)')):
        c.text(COL[key], HY + 3.2, words, T3, INK, 'bold', ha='right')
    c.text((COL['gain'] + COL['loss']) / 2 - 3.0, HY + 3.2, '', T3)
    c.line(0, HY + 5.6, w, HY + 5.6, INK, 0.7)
    y = HY + 6.6
    top = y
    for i, t in enumerate(TASKS):
        H = 4 * row + 1.3
        if i % 2 == 0:
            c.rect(0, y, w, H, fc=FOG, z=-6)
        c.text(0.6, y + 0.65 + row * 0.5, TASK[t][0], T3, INK, 'bold')
        z0 = q.loc[(t, 'boost')]
        c.text(0.6, y + 0.65 + row * 1.5, f'{TASK[t][1]}; {z0.n:,} people', T3 - 0.2, GRAY)
        c.text(0.6, y + 0.65 + row * 2.5, f'{z0.cases:,} cases, {z0.places:,.0f} places', T3 - 0.2, GRAY)
        for j, m in enumerate(AI):
            z, yy = q.loc[(t, m)], y + 0.65 + row * (j + 0.5)
            c.text(COL['model'], yy, NAME[m], T3, INK)
            c.text(COL['moved'], yy, f'{z.moved_per_1000:.0f}', T3, INK, ha='right')
            c.text(COL['gain'], yy, f'{per(z, z.gain):.1f}', T3, INK, ha='right')
            c.text(COL['loss'], yy, f'{per(z, z.loss):.1f}', T3, INK, ha='right')
            sure = z.net_per_1000_lo > 0 or z.net_per_1000_hi < 0
            c.text(COL['ci'], yy, f'{num(z.net_per_1000)} ({num(z.net_per_1000_lo)} to {num(z.net_per_1000_hi)})', T3, INK, 'bold' if sure else 'normal', ha='right')
            assert -80 <= z.net_per_1000_lo and z.net_per_1000_hi <= 80
            c.whisker(fx, yy, z.net_per_1000_lo, z.net_per_1000_hi, ROSE_D if sure else SLATE, 0.9, cap=0.6)
            c.marker(fx(z.net_per_1000), yy, MARK[m], SIZE[m], ROSE if sure else WHITE, ROSE_D if sure else SLATE, 0.6)
        y += H
    c.line(0, y + 0.2, w, y + 0.2, INK, 0.7)
    yy = y + 0.2 + row * 0.75
    c.text(0.6, yy, 'Median of the 40', T3, INK, 'bold')
    c.text(COL['moved'], yy, f'{q.moved_per_1000.median():.0f}', T3, INK, 'bold', ha='right')
    c.text(COL['gain'], yy, f'{per(q, q.gain).median():.1f}', T3, INK, 'bold', ha='right')
    c.text(COL['loss'], yy, f'{per(q, q.loss).median():.1f}', T3, INK, 'bold', ha='right')
    q1, m, q3 = q.net_per_1000.quantile([0.25, 0.5, 0.75])
    c.text(COL['ci'], yy, f'{num(m)} (IQR, {num(q1)} to {num(q3)})', T3, INK, 'bold', ha='right')
    c.marker(fx(m), yy, 'P', 5.4, INK, WHITE, 0.5)
    y += 0.2 + row * 1.5
    c.line(fx(0), top - 0.6, fx(0), y, INK, 0.6, ls=(0, (3, 2)))
    drawn_axis(c, fx, y, [-80, -40, 0, 40, 80], fmt=lambda v: num(float(v)).replace('.0', ''))
    for x0, x1, words, ha in ((fx(0) - 1.0, fx(-80), 'Fewer cases', 'right'), (fx(0) + 1.0, fx(80), 'More cases', 'left')):       # direction of the net number
        c.text(x0, y + 8.2, words, T3 - 0.2, GRAY, ha=ha)
        c.arrow(x0, y + 5.7, x1, y + 5.7, GRAY, 0.6, head=2.2)
    return y


def repeats(c, letter, w=84.0, h=48.0, title='A second development sample', sub='Every symbol is one task and one new model; bars and numbers, medians', label=39.0):
    """Changing the method against changing the sample, and what the final models repeat: w x (h + 22) mm."""
    c.panel(letter, title, sub)
    s = table('recurrence/halves')
    s = s[np.isclose(s.alpha, ALPHA) & (s.reference == 'logistic') & s.model.isin(AI)]
    f = table('recurrence/full_development')
    f = f[f.model.isin(AI)]
    assert len(s) == len(f) == 40
    ROWS = [('Another method', 'share of all places moved', s, 'algorithm', ROSE, ROSE_D), ('Same method, other half', 'share of all places moved', s, 'sample_new', PALE, STEEL_D),
            ('Moved on both halves', 'moved again by the final models', f, 'recurring_also_full', ROSE, ROSE_D), ('Moved on one half only', 'moved again by the final models', f, 'one_half_also_full', PALE, STEEL_D),
            ('Moved by the final models', 'had moved on both halves', f, 'full_that_is_recurring', ROSE, ROSE_D)]
    Y, n = 11.0, 5
    a = c.ax(label, Y, w - label - 8.0, h)
    rng = np.random.default_rng(5)
    for i, (head, note, d, col, fc, ec) in enumerate(ROWS):
        if i % 2 == 0:
            a.axhspan(i - 0.5, i + 0.5, color=FOG, lw=0, zorder=0)
        v = d[col].to_numpy() * (100 if d is s else 1)
        assert 1 < v.max() <= 100
        last = i == n - 1
        for t_, m, x, dy in zip(d.task, d.model, v, rng.permutation(np.linspace(-0.27, 0.27, 40))):
            meps = last and t_ == 'meps_admit'                       # the only task in which most of the final moves recurred
            a.plot([x], [i + dy], ls='', marker=MARK[m], ms=SIZE[m] - (0.3 if meps else 0.7), mfc=ROSE_D if meps else fc, mec=INK if meps else ec, mew=0.6 if meps else 0.4, zorder=5 if meps else 4)
        if last:
            here, other = v[(d.task == 'meps_admit').to_numpy()], v[(d.task != 'meps_admit').to_numpy()]
            assert other.max() < 50 < here.min()
            a.text(here.max() + 2.6, i, 'hospital stays', fontsize=T3 - 0.5, color=INK, va='center')
        med = float(np.median(v))
        a.plot([med, med], [i - 0.4, i + 0.4], color=ec, lw=1.6, zorder=6)
        y = Y + h * (i + 0.5) / n
        c.text(w - 0.4, y, f'{med:.0f}%', T2, ec, 'bold', ha='right')
        c.text(label - 1.6, y - 1.6, head, T3, INK, 'bold', ha='right')
        c.text(label - 1.6, y + 1.5, note, T3 - 0.3, GRAY, ha='right')
    a.set(xlim=(-2, 102), ylim=(n - 0.5, -0.5), yticks=[], xticks=[0, 25, 50, 75, 100])
    a.spines['left'].set_visible(False)
    a.set_xlabel('Percent')
    for j, m in enumerate(AI):
        x = 4.0 + 21.0 * j
        c.marker(x, Y + h + 10.6, MARK[m], SIZE[m] + 0.4, ROSE, ROSE_D, 0.6)
        c.text(x + 2.0, Y + h + 10.6, SHORT[m], T3, INK)
