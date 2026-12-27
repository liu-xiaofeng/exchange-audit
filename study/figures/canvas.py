"""Canvas and style of the figures.

Positions are millimeters from the top-left corner of a panel; at() moves the origin. Figures are drawn from the aggregate
tables in results/ only.
"""
from contextlib import contextmanager

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MPath
from matplotlib.text import Text
from matplotlib.textpath import text_to_path

from study.paths import RESULTS, ROOT

OUT = ROOT / 'output' / 'figures'
MM = 1 / 25.4
WIDTH = 180.0

INK = '#2F3437'
GRAY = '#5F656A'
MID = '#A4AAAE'
RULE = '#DADDE0'
FOG = '#F4F5F6'
WHITE = '#FFFFFF'
PALE = '#E6EAED'
BLUE_D, BLUE, BLUE_M, BLUE_L = '#3B7CAE', '#6FA8CE', '#A9CBE6', '#DCEAF6'      # the current model: logistic regression
ROSE_D, ROSE, ROSE_M, ROSE_L = '#C4557A', '#E98CA6', '#F3BACB', '#FBE3EA'      # the new model: an AI method
LAV_D, LAV, LAV_M, LAV_L = '#7566B5', '#A79BD1', '#CBC3E6', '#ECE8F6'
AMBER, AMBER_S, AMBER_M, AMBER_L = '#F4B121', '#F7BD55', '#FBD98F', '#FDEDCB'    # gains a place
STEEL_D, STEEL, STEEL_M, STEEL_L = '#4E5D6C', '#8A98A7', '#BFC9D3', '#E9EDF1'    # loses a place
SLATE = '#7F8B96'
GHOST = '#CDD3D8'

T1, T2, T3 = 8.0, 7.0, 6.5                    # panel title, words, second-rank words

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': T2,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': INK, 'axes.labelcolor': INK, 'axes.labelsize': T2, 'axes.labelpad': 2.4,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.3, 'ytick.major.size': 2.3,
    'xtick.labelsize': T3 + 0.1, 'ytick.labelsize': T3 + 0.1, 'xtick.color': INK, 'ytick.color': INK,
    'xtick.major.pad': 1.8, 'ytick.major.pad': 1.8, 'text.color': INK, 'lines.solid_capstyle': 'butt', 'axes.axisbelow': True,
    'mathtext.default': 'regular', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans',
    'mathtext.it': 'Liberation Sans:italic', 'mathtext.bf': 'Liberation Sans:bold',
})

TASKS = ['nacc_dem', 'nacc_faq', 'a4_amyloid', 'ideas_amyloid', 'habshd_amyloid', 'nhanes_mort', 'support_mort', 'gusto_mort', 'diab_readmit', 'meps_admit']
TASK = {'nacc_dem': ('Dementia at 5 years', 'NACC'), 'nacc_faq': ('Functional impairment', 'NACC'), 'a4_amyloid': ('Amyloid PET, trial screening', 'A4'),
        'ideas_amyloid': ('Amyloid PET, clinical practice', 'IDEAS'), 'habshd_amyloid': ('Amyloid PET, community', 'HABS-HD'),
        'nhanes_mort': ('Death within 5 years', 'NHANES'), 'support_mort': ('Death by day 180', 'SUPPORT2'), 'gusto_mort': ('Death by day 30', 'GUSTO-I'),
        'diab_readmit': ('Readmission in 30 days', 'Diabetes'), 'meps_admit': ('Hospital stay next year', 'MEPS')}
AI = ['boost', 'resnet', 'transformer', 'tabicl']
NAME = {'logistic': 'Logistic regression', 'boost': 'Gradient boosting', 'resnet': 'Residual network', 'transformer': 'Transformer', 'tabicl': 'TabICLv2'}
MARK = {'logistic': 'o', 'boost': 's', 'resnet': '^', 'transformer': 'D', 'tabicl': 'v'}
SIZE = {'logistic': 4.0, 'boost': 3.7, 'resnet': 4.3, 'transformer': 3.5, 'tabicl': 4.3}


def table(name):
    return pd.read_csv(RESULTS / f'{name}.csv')


def signed(x, digits=1):
    s = f'{x:+.{digits}f}'
    return (s if float(s) != 0 else s[1:] if x >= 0 else s).replace('-', '\u2212')


class Canvas:
    """A figure addressed in millimeters."""

    def __init__(self, height, width=WIDTH):
        self.w, self.h = width, height
        self.dx = self.dy = 0.0
        self.fig = plt.figure(figsize=(width * MM, height * MM))
        self.tr = mtransforms.Affine2D().scale(1 / width, -1 / height).translate(0, 1) + self.fig.transFigure

    @contextmanager
    def at(self, x, y):
        """Panel origin at (x, y)."""
        old = self.dx, self.dy
        self.dx, self.dy = old[0] + x, old[1] + y
        try:
            yield self
        finally:
            self.dx, self.dy = old

    def ax(self, x, y, w, h, **kw):
        x, y = x + self.dx, y + self.dy
        a = self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], **kw)
        a.patch.set_alpha(0)
        return a

    def _add(self, p):
        self.fig.add_artist(p)
        return p

    def text(self, x, y, s, size=T2, color=INK, weight='normal', ha='left', va='center', **kw):
        return self.fig.text(x + self.dx, y + self.dy, s, transform=self.tr, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, **kw)

    def width(self, t):
        """Width of a text in millimeters."""
        return text_to_path.get_text_width_height_descent(t.get_text(), t.get_fontproperties(), False)[0] / 72 / MM

    def rect(self, x, y, w, h, fc=FOG, ec='none', lw=0.0, r=0.0, z=-5, **kw):
        x, y = x + self.dx, y + self.dy
        if r:
            return self._add(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f'round,pad={r},rounding_size={r}', fc=fc, ec=ec, lw=lw,
                                            transform=self.tr, zorder=z, **kw))
        return self._add(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, transform=self.tr, zorder=z, **kw))

    def line(self, x0, y0, x1, y1, color=RULE, lw=0.6, ls='-', z=1, **kw):
        return self._add(Line2D([x0 + self.dx, x1 + self.dx], [y0 + self.dy, y1 + self.dy], color=color, lw=lw, ls=ls, transform=self.tr, zorder=z,
                                solid_capstyle='butt', **kw))

    def marker(self, x, y, m='o', size=4.5, fc=INK, ec=WHITE, ew=0.6, z=5):
        return self._add(Line2D([x + self.dx], [y + self.dy], ls='', marker=m, ms=size, mfc=fc, mec=ec, mew=ew, transform=self.tr, zorder=z))

    def circle(self, x, y, r, fc=INK, ec='none', lw=0.0, z=5, **kw):
        return self._add(Circle((x + self.dx, y + self.dy), r, fc=fc, ec=ec, lw=lw, transform=self.tr, zorder=z, **kw))

    def poly(self, points, fc=FOG, ec='none', lw=0.0, z=1, closed=True, **kw):
        v = [(x + self.dx, y + self.dy) for x, y in points]
        codes = [MPath.MOVETO] + [MPath.LINETO] * (len(v) - 1)
        if closed:
            v.append(v[0])
            codes.append(MPath.CLOSEPOLY)
        return self._add(PathPatch(MPath(v, codes), fc=fc if closed else 'none', ec=ec, lw=lw, transform=self.tr, zorder=z, capstyle='round', joinstyle='round', **kw))

    def ribbon(self, x0, a0, b0, x1, a1, b1, fc=FOG, ec='none', lw=0.0, z=0, bend=0.5, **kw):
        x0, x1, d = x0 + self.dx, x1 + self.dx, self.dy
        m = bend * (x1 - x0)
        v = [(x0, a0 + d), (x0 + m, a0 + d), (x1 - m, a1 + d), (x1, a1 + d), (x1, b1 + d), (x1 - m, b1 + d), (x0 + m, b0 + d), (x0, b0 + d), (x0, a0 + d)]
        codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
        return self._add(PathPatch(MPath(v, codes), fc=fc, ec=ec, lw=lw, transform=self.tr, zorder=z, **kw))

    def curve(self, x0, y0, x1, y1, color=MID, lw=0.6, z=2, bend=0.5, **kw):
        x0, x1, d = x0 + self.dx, x1 + self.dx, self.dy
        m = bend * (x1 - x0)
        return self._add(PathPatch(MPath([(x0, y0 + d), (x0 + m, y0 + d), (x1 - m, y1 + d), (x1, y1 + d)], [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4]),
                                   fc='none', ec=color, lw=lw, transform=self.tr, zorder=z, capstyle='round', **kw))

    def arrow(self, x0, y0, x1, y1, color=GRAY, lw=0.7, head=2.4, z=3, both=False, rad=0.0, **kw):
        size = f'head_length={head * 0.42},head_width={head * 0.26}'
        return self._add(FancyArrowPatch((x0 + self.dx, y0 + self.dy), (x1 + self.dx, y1 + self.dy), arrowstyle=('<|-|>,' if both else '-|>,') + size, color=color, lw=lw,
                                         transform=self.tr, zorder=z, shrinkA=0, shrinkB=0, mutation_scale=4.0, connectionstyle=f'arc3,rad={rad}', joinstyle='miter', **kw))

    def waffle(self, x, y, cols, cell, gap, colors, r=0.0, z=2):
        for k, hue in enumerate(colors):
            i, j = divmod(k, cols)
            self.rect(x + j * (cell + gap), y + i * (cell + gap), cell, cell, fc=hue, r=r, z=z)

    def heat(self, x, y, values, cw, ch, cmap, vmin, vmax, fmt, gap=0.4, bold=None, size=T3, r=0.5):
        import matplotlib.colors as mcolors
        norm = mcolors.Normalize(vmin, vmax, clip=True)
        for i, row in enumerate(values):
            for j, v in enumerate(row):
                rgba = cmap(norm(v))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                self.rect(x + j * cw + gap / 2, y + i * ch + gap / 2, cw - gap, ch - gap, fc=rgba, r=r, z=1)
                strong = bold is not None and bool(bold[i][j])
                self.text(x + (j + 0.5) * cw, y + (i + 0.5) * ch + 0.05, fmt(v), size, WHITE if lum < 0.52 else INK, 'bold' if strong else 'normal', ha='center', zorder=3)

    def panel(self, letter, title, sub=None, x=0.0, y=3.0, gap=5.2):
        """Bold capital letter, bold title and a gray line of explanation."""
        if letter:
            self.text(x, y, letter, 10.0, INK, 'bold')
        x += gap if letter else 0
        self.text(x, y, title, T1, INK, 'bold')
        if sub:
            self.text(x, y + 4.1, sub, T3 + 0.1, GRAY)

    def pill(self, x, y, s, fc, color, w, h=4.4, size=T2, weight='bold'):
        self.rect(x - w / 2, y - h / 2, w, h, fc=fc, r=h / 2 - 0.05, z=2)
        self.text(x, y + 0.05, s, size, color, weight, ha='center', zorder=3)

    def whisker(self, fx, y, lo, hi, color, lw=1.0, cap=0.8, z=3):
        """Confidence interval with caps on a drawn axis; fx maps values to millimeters."""
        self.line(fx(lo), y, fx(hi), y, color, lw, z=z)
        for v in (lo, hi):
            self.line(fx(v), y - cap, fx(v), y + cap, color, lw, z=z)

    def save(self, stem):
        """PDF and SVG with live text, and a PNG."""
        OUT.mkdir(parents=True, exist_ok=True)
        for kind in ('pdf', 'svg', 'png'):
            self.fig.savefig(OUT / f'{stem}.{kind}', dpi=300)
        plt.close(self.fig)
        print(f'{stem}: {self.w:.0f} x {self.h:.0f} mm')


def warm_map():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('warm', ['#FFFCF6', AMBER_L, AMBER_M, AMBER_S, AMBER, '#F29A1F'])


def gain_map():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('gain', [BLUE_D, BLUE, '#F7F7F7', ROSE, ROSE_D])
