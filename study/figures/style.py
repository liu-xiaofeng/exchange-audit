"""Style and layout helpers of the figures that are not made of panels.

Positions are millimeters from the top-left corner.
"""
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
WIDTH = 183.0
SMALLEST = 6.0                                          # points; smaller type is raised when a figure is saved

# Palette. Soft publication hues: each hue has a dark tone for text and thin lines, a main tone for marks and a
# pale tint for bands and lanes. The accent is one bright orange in 4 strengths; words about it are set in ink.
INK = '#2F3437'
GRAY = '#666C70'
MID = '#A4AAAE'
RULE = '#DADDE0'
FOG = '#F4F5F6'
WHITE = '#FFFFFF'
BLUE_D, BLUE, BLUE_M, BLUE_L = '#3B7CAE', '#6FA8CE', '#A9CBE6', '#DCEAF6'    # reference model, the same method again
ROSE_D, ROSE, ROSE_M, ROSE_L = '#C4557A', '#E98CA6', '#F3BACB', '#FBE3EA'    # another method
LAV_D, LAV, LAV_M, LAV_L = '#7566B5', '#A79BD1', '#CBC3E6', '#ECE8F6'        # added predictors
AMBER, AMBER_S, AMBER_M, AMBER_L = '#F4B121', '#F7BD55', '#FBD98F', '#FDEDCB'  # gains a place; the accent of the paper
STEEL_D, STEEL, STEEL_M, STEEL_L = '#4E5D6C', '#8A98A7', '#BFC9D3', '#E9EDF1'  # loses a place
SLATE = '#7F8B96'

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Liberation Sans', 'Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 6.2,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'axes.linewidth': 0.5, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': INK, 'axes.labelcolor': INK, 'axes.labelsize': 6.2, 'axes.labelpad': 2.0,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 2.0, 'ytick.major.size': 2.0,
    'xtick.labelsize': 5.8, 'ytick.labelsize': 5.8,
    'xtick.color': INK, 'ytick.color': INK,
    'xtick.major.pad': 1.6, 'ytick.major.pad': 1.6,
    'text.color': INK, 'lines.solid_capstyle': 'butt',
    'hatch.linewidth': 0.5, 'axes.axisbelow': True,
    'mathtext.default': 'regular', 'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans',
    'mathtext.it': 'Liberation Sans:italic', 'mathtext.bf': 'Liberation Sans:bold',
})


def table(name):
    return pd.read_csv(RESULTS / (name + '.csv'))


def signed(x, digits=3):
    """Signed number with a typographic minus."""
    return f'{x:+.{digits}f}'.replace('-', '\u2212')


def plain(x, digits=3):
    return f'{x:.{digits}f}'.replace('-', '\u2212')


class Canvas:
    """A figure addressed in millimeters from its top-left corner."""

    def __init__(self, height, width=WIDTH):
        self.w, self.h = width, height
        self.dy = 0.0                                   # vertical shift in mm applied to everything drawn
        self.fig = plt.figure(figsize=(width * MM, height * MM))
        self.tr = (mtransforms.Affine2D().scale(1 / width, -1 / height).translate(0, 1)
                   + self.fig.transFigure)

    # ---- containers -------------------------------------------------------
    def ax(self, x, y, w, h, **kw):
        y = y + self.dy
        a = self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], **kw)
        a.patch.set_alpha(0)
        return a

    # ---- primitives -------------------------------------------------------
    def text(self, x, y, s, size=6.2, color=INK, weight='normal', ha='left', va='center', **kw):
        return self.fig.text(x, y + self.dy, s, transform=self.tr, fontsize=size, color=color,
                             fontweight=weight, ha=ha, va=va, **kw)

    def width(self, t):
        """Width of a text in millimeters, in the size it has when the figure is saved."""
        t.set_fontsize(max(SMALLEST, t.get_fontsize()))
        return text_to_path.get_text_width_height_descent(t.get_text(), t.get_fontproperties(), False)[0] / 72 / MM

    def rect(self, x, y, w, h, fc=FOG, ec='none', lw=0.0, r=0.0, z=-5, **kw):
        y = y + self.dy
        if r:
            p = FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r,
                               boxstyle=f'round,pad={r},rounding_size={r}',
                               fc=fc, ec=ec, lw=lw, transform=self.tr, zorder=z, **kw)
        else:
            p = Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, transform=self.tr, zorder=z, **kw)
        self.fig.add_artist(p)
        return p

    def line(self, x0, y0, x1, y1, color=RULE, lw=0.6, ls='-', z=1, **kw):
        ln = Line2D([x0, x1], [y0 + self.dy, y1 + self.dy], color=color, lw=lw, ls=ls, transform=self.tr,
                    zorder=z, solid_capstyle='butt', **kw)
        self.fig.add_artist(ln)
        return ln

    def marker(self, x, y, m='o', size=4.5, fc=INK, ec=WHITE, ew=0.6, z=5):
        ln = Line2D([x], [y + self.dy], ls='', marker=m, ms=size, mfc=fc, mec=ec, mew=ew,
                    transform=self.tr, zorder=z)
        self.fig.add_artist(ln)
        return ln

    def circle(self, x, y, r, fc=INK, ec='none', lw=0.0, z=5, **kw):
        p = Circle((x, y + self.dy), r, fc=fc, ec=ec, lw=lw, transform=self.tr, zorder=z, **kw)
        self.fig.add_artist(p)
        return p

    def poly(self, points, fc=FOG, ec='none', lw=0.0, z=1, closed=True, **kw):
        """Polygon or polyline through points given in millimeters."""
        v = [(x, y + self.dy) for x, y in points]
        codes = [MPath.MOVETO] + [MPath.LINETO] * (len(v) - 1)
        if closed:
            v.append(v[0])
            codes.append(MPath.CLOSEPOLY)
        p = PathPatch(MPath(v, codes), fc=fc if closed else 'none', ec=ec, lw=lw, transform=self.tr, zorder=z,
                      capstyle='round', joinstyle='round', **kw)
        self.fig.add_artist(p)
        return p

    def ribbon(self, x0, a0, b0, x1, a1, b1, fc=FOG, ec='none', lw=0.0, z=0, bend=0.5, **kw):
        """Smooth band from the vertical segment (x0, a0..b0) to (x1, a1..b1), as in an alluvial diagram."""
        d = self.dy
        m = bend * (x1 - x0)
        v = [(x0, a0 + d), (x0 + m, a0 + d), (x1 - m, a1 + d), (x1, a1 + d), (x1, b1 + d), (x1 - m, b1 + d),
             (x0 + m, b0 + d), (x0, b0 + d), (x0, a0 + d)]
        codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4,
                 MPath.CURVE4, MPath.CLOSEPOLY]
        p = PathPatch(MPath(v, codes), fc=fc, ec=ec, lw=lw, transform=self.tr, zorder=z, **kw)
        self.fig.add_artist(p)
        return p

    def curve(self, x0, y0, x1, y1, color=MID, lw=0.6, z=2, bend=0.5, **kw):
        """Smooth S-shaped line between 2 points, horizontal at both ends."""
        d = self.dy
        m = bend * (x1 - x0)
        p = PathPatch(MPath([(x0, y0 + d), (x0 + m, y0 + d), (x1 - m, y1 + d), (x1, y1 + d)],
                            [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4]),
                      fc='none', ec=color, lw=lw, transform=self.tr, zorder=z, capstyle='round', **kw)
        self.fig.add_artist(p)
        return p

    def arrow(self, x0, y0, x1, y1, color=GRAY, lw=0.7, head=2.4, z=3, both=False, rad=0.0, **kw):
        style = f'<|-|>,head_length={head * 0.42},head_width={head * 0.26}' if both else \
            f'-|>,head_length={head * 0.42},head_width={head * 0.26}'
        p = FancyArrowPatch((x0, y0 + self.dy), (x1, y1 + self.dy), arrowstyle=style, color=color, lw=lw,
                            transform=self.tr, zorder=z, shrinkA=0, shrinkB=0, mutation_scale=4.0,
                            connectionstyle=f'arc3,rad={rad}', joinstyle='miter', **kw)
        self.fig.add_artist(p)
        return p

    def waffle(self, x, y, cols, rows, cell, gap, colors, r=0.0, z=2):
        """Grid of squares filled row by row from the top left; colors has one entry per square."""
        for k, hue in enumerate(colors):
            i, j = divmod(k, cols)
            self.rect(x + j * (cell + gap), y + i * (cell + gap), cell, cell, fc=hue, r=r, z=z)

    def heat(self, x, y, values, cw, ch, cmap, vmin, vmax, fmt, gap=0.35, bold=None, size=5.6, r=0.5):
        """Annotated heat map: one rounded cell per value with its number, as in a table that can be read at a glance."""
        import matplotlib.colors as mcolors
        norm = mcolors.Normalize(vmin, vmax, clip=True)
        for i, row in enumerate(values):
            for j, v in enumerate(row):
                if v is None or (isinstance(v, float) and v != v):
                    continue
                rgba = cmap(norm(v))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                self.rect(x + j * cw + gap / 2, y + i * ch + gap / 2, cw - gap, ch - gap, fc=rgba, r=r, z=1)
                strong = bold is not None and bool(bold[i][j])
                self.text(x + (j + 0.5) * cw, y + (i + 0.5) * ch + 0.05, fmt(v), size, WHITE if lum < 0.52 else INK,
                          'bold' if strong else 'normal', ha='center', zorder=3)

    # ---- composites -------------------------------------------------------
    def panel(self, x, y, letter, title, sub=None):
        """Bold panel letter, bold title and an optional gray descriptive line."""
        self.text(x, y, letter.upper(), 9.2, INK, 'bold')
        self.text(x + 5.0, y, title, 7.2, INK, 'bold')
        if sub:
            self.text(x + 5.0, y + 3.7, sub, 6.0, GRAY)

    def pill(self, x, y, s, fc, color, w=None, h=3.6, size=5.8, weight='bold'):
        """Centered label on a rounded tint."""
        if w is None:
            w = 1.25 * len(s) + 3.0
        self.rect(x - w / 2, y - h / 2, w, h, fc=fc, r=h / 2 - 0.05, z=2)
        self.text(x, y + 0.05, s, size, color, weight, ha='center', zorder=3)

    def key_ci(self, x, y, label='Estimate and 95% bootstrap confidence interval'):
        self.line(x, y, x + 8, y, BLUE_D, 1.0, z=2)
        for u in (x, x + 8):
            self.line(u, y - 0.9, u, y + 0.9, BLUE_D, 0.9, z=3)
        self.marker(x + 4, y, 'D', 3.6, BLUE_D)
        self.text(x + 10, y, label, 6.0, INK)

    def save(self, stem):
        """PDF and SVG with live text, and a PNG."""
        for t in self.fig.findobj(Text):
            t.set_fontsize(max(SMALLEST, t.get_fontsize()))
        OUT.mkdir(parents=True, exist_ok=True)
        for kind in ('pdf', 'svg', 'png'):
            self.fig.savefig(OUT / f'{stem}.{kind}', dpi=300)
        plt.close(self.fig)
        print(f'{stem}: {self.w:.0f} x {self.h:.0f} mm')


# ---- interval marks on data axes ---------------------------------------------
def interval(ax, y, lo, hi, point, color=BLUE_D, marker='D', ms=3.6, lw=1.0):
    """Sampling interval: a thin line with small caps and a diamond."""
    ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle='butt', zorder=2)
    ax.plot([lo, hi], [y, y], ls='', marker='|', ms=4.4, mew=0.9, color=color, zorder=3)
    ax.plot([point], [y], ls='', marker=marker, ms=ms, mfc=color, mec=WHITE, mew=0.5, zorder=5)


def forest_axes(ax, n_rows, xlim, xticks, ref=0.0, bands=(), xlabel=None, fmt=None):
    """Horizontal interval plot: no y axis, a dashed reference line, optional row bands."""
    ax.set(xlim=xlim, ylim=(-0.5, n_rows - 0.5), yticks=[])
    ax.set_xticks(xticks)
    if fmt:
        ax.set_xticklabels([fmt(t) for t in xticks])
    ax.spines['left'].set_visible(False)
    for j in bands:
        ax.axhspan(j - 0.5, j + 0.5, color=FOG, lw=0, zorder=-5)
    if ref is not None:
        ax.axvline(ref, color=GRAY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    if xlabel:
        ax.set_xlabel(xlabel)


# ---- tasks, model markers and kinds of replacement -----------------------------
TASK_ORDER = ['nacc_dem', 'nacc_faq', 'a4_amyloid', 'ideas_amyloid', 'habshd_amyloid', 'nhanes_mort',
              'support_mort', 'gusto_mort', 'diab_readmit', 'meps_admit']
TASK_NAME = {'nacc_dem': ('Dementia at 5 years', 'NACC'), 'nacc_faq': ('Functional impairment', 'NACC'),
             'a4_amyloid': ('Amyloid PET, trial screening', 'A4 and LEARN'),
             'ideas_amyloid': ('Amyloid PET, clinical practice', 'IDEAS'),
             'habshd_amyloid': ('Amyloid PET, community cohort', 'HABS-HD'),
             'nhanes_mort': ('Death within 5 years', 'NHANES'), 'support_mort': ('Death by day 180', 'SUPPORT2'),
             'gusto_mort': ('Death by day 30', 'GUSTO-I'),
             'diab_readmit': ('Readmission within 30 days', 'Diabetes 130-US'),
             'meps_admit': ('Hospital stay next year', 'MEPS')}
TASK_BREAK = {'a4_amyloid', 'nhanes_mort', 'diab_readmit'}          # a rule is drawn above these rows
MODEL_NAME = {'logistic': 'Logistic regression', 'boost': 'Gradient boosting', 'resnet': 'Residual network',
              'transformer': 'Transformer', 'tabicl': 'TabICLv2', 'boost_cv': 'Tuned boosting'}
MODEL_MARK = {'logistic': 'o', 'boost': 's', 'resnet': '^', 'transformer': 'D', 'tabicl': 'v'}
MODEL_SIZE = {'logistic': 3.6, 'boost': 3.3, 'resnet': 3.9, 'transformer': 3.2, 'tabicl': 3.9}
KIND_HUE = {'refit': BLUE_D, 'algorithm': ROSE_D, 'information': LAV_D}


def point(ax, x, y, model, hue, lo=None, hi=None, hollow=False, z=4):
    """One model's estimate with an optional interval, marker shape by model class."""
    if lo is not None:
        ax.plot([lo, hi], [y, y], color=hue, lw=0.8, solid_capstyle='butt', zorder=z - 1)
    ax.plot([x], [y], ls='', marker=MODEL_MARK[model], ms=MODEL_SIZE[model], mfc=WHITE if hollow else hue,
            mec=hue if hollow else WHITE, mew=0.7 if hollow else 0.4, zorder=z)


def model_key(canvas, x, y, models, hue, gap=None):
    """Horizontal legend of model markers."""
    for m in models:
        canvas.marker(x, y, MODEL_MARK[m], MODEL_SIZE[m] + 0.6, hue, WHITE, 0.4)
        canvas.text(x + 2.0, y, MODEL_NAME[m], 6.0, INK)
        x += (gap or (len(MODEL_NAME[m]) * 1.02 + 7.0))
    return x


def warm_map():
    """Sequential map from white to a full orange, for shares of places."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('warm', ['#FFFCF6', AMBER_L, AMBER_M, AMBER_S, AMBER, '#F29A1F'])


def gain_map():
    """Diverging map: the reference ahead in blue, the new method ahead in rose."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('gain', [BLUE_D, BLUE, '#F7F7F7', ROSE, ROSE_D])
