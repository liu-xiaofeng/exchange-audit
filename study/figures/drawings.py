"""Drawn panels: one exchange, models developed twice, the five models, and an example of eight people."""
import numpy as np

from study.figures.canvas import (AMBER, AMBER_L, AMBER_M, AMBER_S, BLUE_D, BLUE_L, FOG, GHOST, GRAY, INK, LAV_D, LAV_M, MID, ROSE, ROSE_D, ROSE_L, ROSE_M, RULE, SLATE,
                    STEEL, STEEL_L, STEEL_M, T2, T3, WHITE, signed)

KEEP = '#E8ECEF'
R = 0.98


def glyph(c, x, y, kind, hue, pale=WHITE, size=7.6):
    """Method tile: a logistic curve, or a small network for the new model."""
    c.rect(x, y, size, size, fc=pale, ec=hue, lw=0.8, r=1.2, z=2)
    if kind == 'logistic':
        t = np.linspace(-1, 1, 40)
        c.poly(list(zip(x + 0.18 * size + (t + 1) / 2 * (size * 0.64), y + size * 0.78 - (size * 0.56) / (1 + np.exp(-5.5 * t)))), ec=hue, lw=1.1, closed=False, z=4)
    else:
        xs = [x + 0.21 * size, x + size / 2, x + 0.79 * size]
        pts = [[(xs[k], y + f * size) for f in layer] for k, layer in enumerate([[0.24, 0.5, 0.76], [0.36, 0.64], [0.5]])]
        for k in range(2):
            for a in pts[k]:
                for b in pts[k + 1]:
                    c.line(*a, *b, hue, 0.5, z=3)
        for layer in pts:
            for p in layer:
                c.circle(*p, 0.066 * size, fc=hue, z=5)


def exchange(c, letter, title='Replacing regression with AI exchanges places', sub='40 people, 8 places; each model invites the 8 at highest predicted risk'):
    """One replacement: 92 x 81 mm."""
    c.panel(letter, title, sub)
    XL, XR, Y0, P, SHOWN, PLACES = 31.5, 60.5, 19.6, 2.6, 16, 8
    y_of = lambda rank: Y0 + rank * P
    NEW_RANK = {0: 1, 1: 0, 2: 2, 3: 4, 4: 3, 5: 8, 6: 10, 7: 9, 8: 6, 9: 5, 10: 7, 11: 12, 12: 11, 13: 13, 14: 15, 15: 14}
    CASE = {0, 1, 3, 6, 8, 10, 13}
    group = lambda a, b: 'keep' if a < PLACES and b < PLACES else 'lose' if a < PLACES else 'gain' if b < PLACES else 'out'
    G = {a: group(a, b) for a, b in NEW_RANK.items()}
    moved = sum(g == 'gain' for g in G.values())
    gained, lost = (sum(G[a] == g and a in CASE for a in G) for g in ('gain', 'lose'))
    assert (moved, gained, lost) == (3, 2, 1)
    LINE = {'keep': (MID, 0.6), 'lose': (STEEL, 1.4), 'gain': (AMBER, 1.5), 'out': (GHOST, 0.5)}
    TAIL = y_of(SHOWN - 1) + P / 2 + 5.0
    for name in ('out', 'keep'):
        left = sorted(a for a in G if G[a] == name)
        right = sorted(NEW_RANK[a] for a in left)
        a0, b0, a1, b1 = y_of(left[0]) - P / 2, y_of(left[-1]) + P / 2, y_of(right[0]) - P / 2, y_of(right[-1]) + P / 2
        if name == 'out':
            b0 = b1 = TAIL
        c.ribbon(XL + 1.6, a0, b0, XR - 1.6, a1, b1, fc=KEEP if name == 'keep' else FOG, z=-3)
    for a, b in NEW_RANK.items():
        hue, lw = LINE[G[a]]
        c.curve(XL + 1.6, y_of(a), XR - 1.6, y_of(b), hue, lw, z=2 if G[a] in ('gain', 'lose') else 1)
        for x, rank in ((XL, a), (XR, b)):
            c.circle(x, y_of(rank), R, fc=INK if a in CASE else WHITE, ec=INK if a in CASE else SLATE, lw=0.7, z=6)
    for x in (XL, XR):
        for k in range(3):
            c.circle(x, y_of(SHOWN - 1) + P / 2 + 1.3 + k * 1.2, 0.27, fc=MID, z=6)
    c.text((XL + XR) / 2, TAIL - 2.3, 'and 24 more people', T3, GRAY, ha='center')
    c.pill(XL, 13.6, 'Current model', BLUE_L, BLUE_D, w=25.0, h=4.9)
    c.pill(XR, 13.6, 'New model', ROSE_L, ROSE_D, w=20.5, h=4.9)
    YC = y_of(PLACES - 1) + P / 2
    c.line(18.0, YC, XR + 2.6, YC, INK, 0.7, ls=(0, (3, 2)), z=4)
    top = y_of(0) - P / 2 + 0.3
    c.line(20.6, top, 20.6, YC - 0.5, INK, 0.7)
    for yy in (top, YC - 0.5):
        c.line(20.6, yy, 21.9, yy, INK, 0.7)
    c.text(19.2, (top + YC) / 2 - 1.7, '8 places', T2, INK, 'bold', ha='right')
    c.text(19.2, (top + YC) / 2 + 1.7, 'invited', T3, GRAY, ha='right')
    c.text(19.2, y_of(12), 'not invited', T3, GRAY, ha='right')
    c.arrow(1.8, y_of(15), 1.8, y_of(0) - 0.6, GRAY, 0.7, head=2.4)
    c.text(4.4, y_of(7.8), 'higher predicted risk', T3, GRAY, rotation=90, ha='center', va='center')
    x = XR + 3.4
    for name, head, words, fc, w in (('keep', '5 keep their place', None, None, 0), ('gain', '3 gain a place', '2 are future cases', AMBER_S, 20.0),
                                     ('lose', '3 lose their place', '1 is a future case', STEEL_M, 24.0)):
        right = sorted(NEW_RANK[a] for a in G if G[a] == name)
        a1, b1 = y_of(right[0]) - P / 2 + 0.5, y_of(right[-1]) + P / 2 - 0.5
        mid = (a1 + b1) / 2
        c.line(x, a1, x, b1, {'keep': GRAY, 'gain': AMBER, 'lose': STEEL}[name], 1.5 if fc else 0.9)
        if fc:
            c.rect(x + 1.5, mid - 3.9, w, 4.3, fc=fc, r=1.4, z=2)
            c.text(x + 1.5 + w / 2, mid - 1.7, head, T2, INK, 'bold', ha='center', zorder=3)
            c.text(x + 2.6, mid + 2.3, words, T3, GRAY)
        else:
            c.text(x + 1.8, mid, head, T3, GRAY)
    c.text(x + 1.8, y_of(13) - 1.6, 'invited by', T3, GRAY)
    c.text(x + 1.8, y_of(13) + 1.4, 'neither model', T3, GRAY)
    KY = TAIL + 2.6
    c.circle(26.6, KY, R, fc=INK, ec=INK, lw=0.7)
    c.text(28.6, KY, 'future case', T3, GRAY)
    c.circle(45.6, KY, R, fc=WHITE, ec=SLATE, lw=0.7)
    c.text(47.6, KY, 'no event', T3, GRAY)
    TW, TG, TY, TH = 21.9, 1.45, KY + 4.0, 11.0
    for k, (label, value, fc) in enumerate((('Places moved', f'{moved} of {PLACES}', FOG), ('Cases gained', signed(gained, 0), AMBER_S), ('Cases lost', signed(-lost, 0), STEEL_M),
                                            ('Net cases', signed(gained - lost, 0), FOG))):
        tx = k * (TW + TG)
        c.rect(tx, TY, TW, TH, fc=fc, r=1.3, z=-4)
        c.text(tx + TW / 2, TY + 3.1, label, T3, INK if fc != FOG else GRAY, ha='center')
        c.text(tx + TW / 2, TY + 7.4, value, 9.6, INK, 'bold', ha='center')


S = 2.45                                    # side of a list box


def person(c, x, y, hue=SLATE):
    c.circle(x, y - 0.75, 0.66, fc=hue, z=3)
    c.poly([(x - 1.1, y + 1.3), (x - 1.0, y + 0.5), (x - 0.48, y + 0.1), (x + 0.48, y + 0.1), (x + 1.0, y + 0.5), (x + 1.1, y + 1.3)], fc=hue, z=3)


def pair(c, x0, y, old, new, at_old, at_new, strong=True):
    """The current and the new list of one development sample for one person."""
    dark = INK if strong else SLATE
    hue = (AMBER if strong else AMBER_M) if new > old else (STEEL if strong else STEEL_M) if old > new else GHOST
    xa, xb = x0 + at_old + S / 2 + 0.7, x0 + at_new - S / 2 - 0.7
    if new == old:
        c.line(xa, y, xb, y, hue, 0.8, z=2)
    else:
        c.arrow(xa, y, xb, y, hue, 1.5, head=2.9, z=2)
    for x, inside in ((x0 + at_old, old), (x0 + at_new, new)):
        c.rect(x - S / 2, y - S / 2, S, S, fc=dark if inside else WHITE, ec=dark if inside else MID, lw=0.7, r=0.45, z=4)


def twice(c, letter, title='Both models are developed twice', sub='On two halves of the data; the four lists rank the same people'):
    """Four lists of seven people: 82 x 81 mm."""
    c.panel(letter, title, sub)
    BLOCK, BW, OLD, NEW = [(5.6, 'half 1', '#E3E8EC'), (31.0, 'half 2', '#CBD3DA')], 23.6, 5.4, 18.2
    HY = 11.2
    GY = HY + 6.8
    PY, PP = GY + 13.4, 5.6
    PEOPLE = [(0, 1, 0, 1), (1, 0, 1, 0), (0, 1, 1, 0), (1, 0, 0, 1), (0, 1, 0, 0), (1, 0, 1, 1), (1, 1, 1, 1)]
    assert {sum(p[k] for p in PEOPLE) for k in range(4)} == {4}
    bottom = PY + (len(PEOPLE) - 1) * PP + 2.8
    for x0, label, hue in BLOCK:
        c.rect(x0, HY, BW, 4.9, fc=hue, r=1.0, z=1)
        c.text(x0 + BW / 2, HY + 2.5, label, T2, INK, 'bold', ha='center', zorder=3)
        c.rect(x0, HY + 5.6, BW, bottom - HY - 5.6, fc=FOG, r=1.0, z=-6)
        glyph(c, x0 + OLD - 3.0, GY, 'logistic', BLUE_D, size=6.0)
        glyph(c, x0 + NEW - 3.0, GY, 'network', ROSE_D, size=6.0)
        c.text(x0 + OLD, GY + 8.3, 'current', T3, BLUE_D, ha='center')
        c.text(x0 + NEW, GY + 8.3, 'new', T3, ROSE_D, ha='center')
    for i, p in enumerate(PEOPLE):
        y = PY + i * PP
        person(c, 2.0, y)
        for (x0, _, _), (old, new) in zip(BLOCK, (p[:2], p[2:])):
            pair(c, x0, y, old, new, OLD, NEW)
    VX = BLOCK[1][0] + BW + 1.8
    for a, b, l1, l2, strong in ((0, 1, 'the same way', 'the move recurs', 1), (2, 3, 'the opposite way', 'it reverses', 1), (4, 5, 'on one half only', None, 0), (6, 6, 'no move', None, 0)):
        y0, y1 = PY + a * PP - 1.6, PY + b * PP + 1.6
        c.line(VX, y0, VX, y1, INK if strong else GRAY, 1.0 if strong else 0.7)
        mid = (y0 + y1) / 2
        c.text(VX + 1.5, mid - (1.6 if l2 else 0), l1, T2 if strong else T3, INK if strong else GRAY, 'bold' if strong else 'normal')
        if l2:
            c.text(VX + 1.5, mid + 1.6, l2, T3, GRAY)
    KY = bottom + 4.6
    for x, dark, words in ((6.8, 1, 'invited'), (31.6, 0, 'not invited')):
        c.rect(x, KY - S / 2, S, S, fc=INK if dark else WHITE, ec=INK if dark else MID, lw=0.7, r=0.45, z=4)
        c.text(x + 3.8, KY, words, T3, GRAY)
    for x, hue, words in ((5.6, AMBER, 'gains a place'), (30.4, STEEL, 'loses a place')):
        c.arrow(x, KY + 4.6, x + 4.6, KY + 4.6, hue, 1.5, head=2.9, z=2)
        c.text(x + 5.8 - 0.8, KY + 4.6, words, T3, GRAY)


def _cells(c, x, y, n, fc, ec, cw=1.4, ch=1.8, vertical=False):
    for k in range(n):
        c.rect(x + (0 if vertical else k * cw), y + (k * ch if vertical else 0) - (0 if vertical else ch / 2), cw, ch, fc=fc, ec=ec, lw=0.5, z=3)


def models(c, letter, title='The five models', sub='All methods use the same predictors and development split. The highest predicted risks receive the places.'):
    """Five cards: 180 x 43 mm."""
    c.panel(letter, title, sub)
    MY, MH = 10.0, 33.0
    CARDS = [('Logistic regression', 27.4, BLUE_D, BLUE_L, ('one weight', 'per predictor')), ('Gradient boosting', 31.6, ROSE_D, ROSE_L, ('many small trees,', 'added up')),
             ('Residual network', 33.0, ROSE_D, ROSE_L, ('three blocks, each', 'added to its input')), ('Transformer', 44.6, ROSE_D, ROSE_L, ('attention relates the', 'tokens of the predictors')),
             ('TabICLv2', 38.4, ROSE_D, ROSE_L, ('foundation model: pretrained,', 'reads the data as context'))]
    gap = (180.0 - sum(w for _, w, *_ in CARDS)) / (len(CARDS) - 1)
    CX, x = [], 0.0
    for name, w, hue, pale, words in CARDS:
        c.rect(x, MY, w, MH, fc=WHITE, ec='#C9CED2', lw=0.7, r=1.8, z=-4)
        c.pill(x + w / 2, MY + 3.8, name, pale, hue, w=min(w - 2.4, 1.36 * len(name) + 5.0), h=4.6)
        for k, word in enumerate(words):
            c.text(x + w / 2, MY + MH - 5.7 + 2.9 * k, word, T3, GRAY, ha='center')
        CX.append(x)
        x += w + gap
    MC = MY + 16.8
    IN_W, IN_H, IN_P = 7.0, 3.1, 3.9
    rows = [MC + (k - 1.5) * IN_P for k in range(4)]

    def inputs(x):
        for y, w in zip(rows, ('age', 'sex', 'tests', '\u2026')):
            c.rect(x, y - IN_H / 2, IN_W, IN_H, fc=FOG, ec=MID, lw=0.5, r=0.6, z=2, ls=(0, (2.2, 1.4)))
            c.text(x + IN_W / 2, y + 0.05, w, 6.2, INK, ha='center', zorder=3)
    # logistic regression
    x = CX[0]
    inputs(x + 1.4)
    for y, lw in zip(rows, (1.8, 0.6, 1.2, 0.8)):
        c.line(x + 8.6, y, x + 12.7, MC, BLUE_D, lw, z=3)
    c.circle(x + 13.6, MC, 1.85, fc=WHITE, ec=BLUE_D, lw=0.9, z=5)
    c.text(x + 13.6, MC + 0.05, '\u03a3', 6.6, BLUE_D, 'bold', ha='center', zorder=6)
    c.arrow(x + 15.6, MC, x + 17.6, MC, INK, 0.8, head=2.1)
    glyph(c, x + 18.0, MC - 4.2, 'logistic', BLUE_D, size=8.4)
    # boosting
    x = CX[1]
    LEAF = [(ROSE_M, WHITE, ROSE, ROSE_L), (WHITE, ROSE, ROSE_L, ROSE_M), (ROSE_L, ROSE_M, WHITE, ROSE)]
    for k, (root, leaves) in enumerate(zip(('age', 'tests', 'sex'), LEAF)):
        tx, top = x + 5.0 + k * 8.9, MC - 6.2
        for side in (-1.9, 1.9):
            c.line(tx, top, tx + side, top + 5.0, SLATE, 0.6, z=1)
        for j, side in enumerate((-1.9, 1.9)):
            for i, off in enumerate((-0.98, 0.98)):
                c.line(tx + side, top + 5.0, tx + side + off, top + 10.4, SLATE, 0.6, z=1)
                c.rect(tx + side + off - 0.82, top + 9.8, 1.64, 2.0, fc=leaves[2 * j + i], ec=ROSE_D, lw=0.5, r=0.3, z=3)
            c.circle(tx + side, top + 5.0, 0.8, fc=ROSE_L, ec=ROSE_D, lw=0.6, z=3)
        c.rect(tx - 2.9, top - 1.55, 5.8, 3.1, fc=ROSE_L, ec=ROSE_D, lw=0.6, r=0.7, z=3)
        c.text(tx, top + 0.05, root, 6.2, INK, ha='center', zorder=4)
        c.text(tx + 4.45, MC + 0.4, '+', 7.5, INK, 'bold', ha='center')
    c.text(x + 29.8, MC + 0.1, '\u2026', 7.5, INK, 'bold', ha='center')
    # residual network
    x = CX[2]
    inputs(x + 1.4)
    c.line(x + 9.0, MC, x + 31.0, MC, SLATE, 0.8, z=1)
    for y in rows:
        c.line(x + 8.5, y, x + 10.0, MC, SLATE, 0.5, z=1)
    for k in range(3):
        bx = x + 11.8 + k * 6.6
        c.rect(bx, MC - 4.6, 2.9, 9.2, fc=ROSE_L, ec=ROSE_D, lw=0.7, r=0.7, z=3)
        for i in range(4):
            for j in range(2):
                c.circle(bx + 0.86 + j * 1.18, MC - 3.0 + i * 2.0, 0.42, fc=ROSE if j else ROSE_D, z=4)
        a0, a1 = bx - 1.0, bx + 4.5
        c.poly([(a0, MC), (a0, MC - 6.6), (a1, MC - 6.6), (a1, MC - 1.0)], ec=AMBER, lw=1.3, closed=False, z=2)
        c.circle(a1, MC, 1.0, fc=WHITE, ec=INK, lw=0.6, z=5)
        c.line(a1 - 0.55, MC, a1 + 0.55, MC, INK, 0.6, z=6)
        c.line(a1, MC - 0.55, a1, MC + 0.55, INK, 0.6, z=6)
    c.arrow(x + 30.4, MC, x + 32.6, MC, INK, 0.8, head=2.1)
    # Transformer
    x = CX[3] + 1.7
    inputs(x + 1.4)
    for y in rows:
        c.arrow(x + 8.7, y, x + 10.3, y, INK, 0.5, head=1.5)
        _cells(c, x + 10.6, y, 4, '#C7E4F2', BLUE_D, cw=1.3)
    _cells(c, x + 10.6, MC - 8.7, 4, AMBER_S, INK, cw=1.3)
    c.text(x + 9.8, MC - 8.7, 'class token', 6.0, GRAY, ha='right')
    c.arrow(x + 16.2, MC - 0.6, x + 18.4, MC - 0.6, INK, 0.8, head=2.1)
    c.rect(x + 18.8, MC - 7.8, 23.0, 14.2, fc=WHITE, ec=INK, lw=0.8, r=1.4, z=1)
    for k, (word, fc, ec) in enumerate((('Q', ROSE_M, ROSE_D), ('K', AMBER_S, INK), ('V', LAV_M, LAV_D))):
        gx = x + 20.1 + k * 3.7
        c.text(gx + 1.3, MC - 5.4, word, 6.2, ec, 'bold', ha='center', style='italic')
        for j in range(2):
            _cells(c, gx + j * 1.3, MC - 3.7, 5, fc, ec, cw=1.3, ch=1.75, vertical=True)
    c.arrow(x + 31.0, MC + 0.6, x + 32.7, MC + 0.6, INK, 0.7, head=1.8)
    ATT = np.array([[5, 2, 1, 4, 1], [2, 5, 1, 1, 0], [1, 1, 4, 3, 1], [4, 1, 2, 5, 2], [1, 0, 1, 2, 4]])
    for i in range(5):
        for j in range(5):
            c.rect(x + 33.2 + j * 1.55, MC - 3.7 + i * 1.75, 1.55, 1.75, fc=[WHITE, ROSE_L, ROSE_L, ROSE_M, ROSE, ROSE_D][ATT[i, j]], ec=WHITE, lw=0.4, z=3)
    c.text(x + 37.0, MC - 5.4, 'attention', 6.0, INK, ha='center')
    # TabICLv2
    x = CX[4]
    TX, TY, CW, CH = x + 1.6, MC - 6.0, 2.1, 1.75
    c.text(TX, TY - 2.2, 'development data', 6.0, GRAY)
    for i, case in enumerate((1, 0, 0, 1, 0)):
        for j in range(4):
            c.rect(TX + j * CW, TY + i * CH, CW, CH, fc='#C7E4F2' if (i + j) % 2 else '#E3F1F8', ec=WHITE, lw=0.4, z=3)
        c.circle(TX + 4 * CW + 1.6, TY + (i + 0.5) * CH, 0.68, fc=INK if case else WHITE, ec=INK if case else SLATE, lw=0.6, z=4)
    QY = TY + 5 * CH + 0.9
    for j in range(4):
        c.rect(TX + j * CW, QY, CW, CH + 0.2, fc=AMBER_S if j % 2 else AMBER_L, ec=WHITE, lw=0.4, z=3)
    c.text(TX + 4 * CW + 1.6, QY + CH / 2 + 0.15, '?', 7.0, INK, 'bold', ha='center')
    c.arrow(x + 13.6, MC - 0.6, x + 16.0, MC - 0.6, INK, 0.8, head=2.1)
    c.rect(x + 16.4, MC - 6.2, 13.4, 11.4, fc=ROSE_L, ec=INK, lw=0.8, r=1.4, z=1)
    c.text(x + 23.1, MC - 3.8, 'pretrained', 6.2, INK, 'bold', ha='center', zorder=3)
    c.text(x + 23.1, MC - 1.1, 'Transformer', 6.2, INK, 'bold', ha='center', zorder=3)
    c.text(x + 23.1, MC + 2.4, 'weights fixed', 6.0, GRAY, ha='center', zorder=3)
    c.arrow(x + 30.1, MC - 0.6, x + 32.2, MC - 0.6, INK, 0.8, head=2.1)
    c.text(x + 35.0, MC - 0.6, 'risk', 6.6, INK, 'bold', ha='center')


# current and new list on half 1, current and new list on half 2; every list has 4 places
FOUR = [(0, 1, 0, 1), (1, 0, 1, 0), (1, 1, 1, 1), (0, 1, 1, 1), (1, 1, 0, 1), (1, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 0)]


def eight(c, letter, title='Same pairwise tables, opposite net cases', sub='Eight invented people, four places, and two possible sets of future cases'):
    """An example in which every pair of lists agrees and the answer does not: 104 x 62 mm."""
    c.panel(letter, title, sub)
    lists = np.array(FOUR)
    first = np.array([sum(p[:3]) % 2 for p in FOUR])

    def cells(i, j, z):
        return [(int(z[m].sum()), int(m.sum())) for u in (1, 0) for v in (1, 0) for m in [(lists[:, i] == u) & (lists[:, j] == v)]]
    for i in range(4):
        for j in range(i):
            assert cells(i, j, first) == cells(i, j, 1 - first) == ([(2, 4), (0, 0), (0, 0), (2, 4)] if (j, i) == (1, 3) else [(1, 2)] * 4)
    net = lambda z: int(z[0] - z[1])
    assert (lists.sum(0) == 4).all() and (net(first), net(1 - first)) == (1, -1)
    HY = 11.2
    EB, EW, EO, EN = [(18.6, 'half 1', '#E3E8EC'), (37.2, 'half 2', '#CBD3DA')], 17.2, 3.6, 13.6
    CX1, CX2, CW = 61.0, 70.6, 8.6
    PY, PP = HY + 13.4, 4.15
    bottom = PY + 7 * PP + 2.4
    for x0, label, hue in EB:
        c.rect(x0, HY, EW, 4.7, fc=hue, r=1.0, z=1)
        c.text(x0 + EW / 2, HY + 2.4, label, T2, INK, 'bold', ha='center', zorder=3)
        c.rect(x0, HY + 5.4, EW, bottom - HY - 5.4, fc=FOG, r=1.0, z=-6)
        c.text(x0 + EO + 1.0, HY + 8.3, 'current', T3 - 0.3, BLUE_D, ha='center')
        c.text(x0 + EN, HY + 8.3, 'new', T3 - 0.3, ROSE_D, ha='center')
    c.text((CX1 + CX2) / 2, HY + 2.4, 'possible cases', T3, INK, 'bold', ha='center')
    for x, word in ((CX1, 'set I'), (CX2, 'set II')):
        c.rect(x - CW / 2, HY + 5.4, CW, bottom + 6.8 - HY - 5.4, fc=WHITE, ec=MID, lw=0.7, r=1.0, z=-6)
        c.text(x, HY + 8.3, word, T3, INK, 'bold', ha='center')
    for i, p in enumerate(FOUR):
        y = PY + i * PP
        if i < 2:
            c.rect(-0.6, y - PP / 2 + 0.12, CX2 + CW / 2 + 1.4, PP - 0.24, fc=AMBER_L if i == 0 else STEEL_L, r=0.8, z=-5)
        c.text(0.6, y, f'{i + 1}', T3, INK if i < 2 else GRAY, 'bold')
        if i < 2:
            c.text(3.2, y, ('gains twice', 'loses twice')[i], T3, INK, 'bold')
        for (x0, _, _), (old, new) in zip(EB, (p[:2], p[2:])):
            pair(c, x0, y, old, new, EO, EN, strong=i < 2)
        for x, z in ((CX1, first[i]), (CX2, 1 - first[i])):
            dark = INK if i < 2 else SLATE
            c.circle(x, y, R if i < 2 else 0.88 * R, fc=dark if z else WHITE, ec=dark, lw=0.7, z=5)
    c.text(CX1 - CW / 2 - 1.8, bottom + 3.6, 'Net cases of the recurring moves', T2, INK, 'bold', ha='right')
    for x, z in ((CX1, first), (CX2, 1 - first)):
        c.rect(x - CW / 2 + 0.9, bottom + 0.9, CW - 1.8, 5.2, fc=AMBER_S if net(z) > 0 else STEEL_M, r=0.9, z=2)
        c.text(x, bottom + 3.55, signed(net(z), 0), 8.6, INK, 'bold', ha='center')
    MX, MW, MH, DOT, TX = 88.6, 7.2, 5.6, 1.7, 90.6
    c.line(78.4, HY, 78.4, bottom + 6.6, RULE, 0.6)
    c.text(TX, HY + 1.5, 'every pair of lists', T3, INK, 'bold', ha='center')
    c.text(TX, HY + 4.6, 'the same for I and II', T3 - 0.3, GRAY, ha='center')
    for top, (i, j), title_ in ((HY + 9.0, (1, 3), 'the two new lists'), (HY + 28.0, (0, 1), 'each other pair')):
        c.text(TX, top, title_, T3 - 0.1, INK, ha='center')
        for k, word in enumerate(('on', 'off')):
            c.text(MX - 5.0 + (k + 0.5) * MW, top + 3.0, word, 6.2, GRAY, ha='center')
            c.text(MX - 5.8, top + 4.8 + (k + 0.5) * MH, word, 6.2, GRAY, ha='right')
        for k, (cases, n) in enumerate(cells(i, j, first)):
            row, col = divmod(k, 2)
            x, y = MX - 5.0 + col * MW, top + 4.8 + row * MH
            c.rect(x + 0.2, y + 0.2, MW - 0.4, MH - 0.4, fc=FOG if n else WHITE, ec=RULE, lw=0.5, r=0.6, z=1)
            for q in range(n):
                u, v = divmod(q, 2)
                dark = q < cases if n == 2 else v == 0
                c.circle(x + MW / 2 + (v - 0.5) * 2.2, y + MH / 2 + (u - (n // 2 - 1) / 2) * 2.2, DOT / 2, fc=INK if dark else WHITE, ec=INK if dark else SLATE, lw=0.6, z=5)
    for x, word, dark in ((81.4, 'case', 1), (90.4, 'no event', 0)):
        c.circle(x, bottom + 5.0, DOT / 2, fc=INK if dark else WHITE, ec=INK if dark else SLATE, lw=0.6, z=5)
        c.text(x + 1.6, bottom + 5.05, word, T3 - 0.2, GRAY)
