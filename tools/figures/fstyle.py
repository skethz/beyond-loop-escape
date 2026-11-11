"""Shared style and helpers for the figures of Sections 3-7.

Colour by role, as in Fig. 1: orange = prevention / rule, dark = escape / editor, gray = base / control.
Fonts: Times New Roman and STIX, embedded as TrueType (Type 42).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
RES = HERE.parent.parent / "results"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
ORANGE, INK, GRAY = "#D97757", "#2E2D29", "#53565A"


def tint(hexc, a):
    r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02X%02X%02X" % tuple(round(255 - a * (255 - c)) for c in (r, g, b))


G50, G35, G25, G15, G08 = (tint(GRAY, a) for a in (0.5, 0.35, 0.25, 0.15, 0.08))
O50, O25 = tint(ORANGE, 0.5), tint(ORANGE, 0.25)
GRID = tint(GRAY, 0.18)
OTINT = "#F9EBE6"
COL, FULL = 252.0, 516.0  # column and text width in pt
TXT, SMALL, TINY = 7.0, 6.3, 5.8

# Name typeface of the paper (macros.sty \namefont): Inconsolata, from the TeX distribution.
# fonts/Inconsolatazi4-Regular.ttf is that font converted to TrueType outlines (fontTools), which Type 42 embedding needs.
_NAMEFONT = str(Path(__file__).resolve().parent / "fonts" / "Inconsolatazi4-Regular.ttf")
font_manager.fontManager.addfont(_NAMEFONT)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman", "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
    "mathtext.tt": "Inconsolatazi4", "mathtext.fallback": "stix",
    "font.size": SMALL, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.5,
    "axes.edgecolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY, "xtick.labelcolor": INK,
    "ytick.labelcolor": INK, "text.color": INK, "axes.labelcolor": INK, "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5, "axes.labelsize": SMALL, "xtick.labelsize": TINY, "ytick.labelsize": TINY,
    "axes.titlesize": SMALL, "axes.titleweight": "bold", "axes.titlepad": 3, "axes.labelpad": 2,
    "legend.fontsize": TINY, "legend.frameon": False, "legend.handlelength": 1.2, "legend.handletextpad": 0.4,
    "legend.borderaxespad": 0.2, "legend.labelspacing": 0.25, "lines.markersize": 3.2,
})


def nm(name):
    """A name of Table 1 in the paper's name typeface (typewriter), usable inside any label."""
    return "$\\mathtt{" + name.replace("-", "\u2010").replace(" ", "\\ ") + "}$"


def load(name):
    return json.load(open(RES / name))


def pct(x):
    """[point, lo, hi] in fractions -> percentage points."""
    return [100 * v for v in x]


def clean(ax, grid=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="both", length=2, width=0.5)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(True, axis=grid, color=GRID, lw=0.4)


def panels(n, width=FULL, height=110.0, **kw):
    fig, axs = plt.subplots(1, n, figsize=(width / 72, height / 72), constrained_layout=True, **kw)
    fig.get_layout_engine().set(w_pad=3 / 72, h_pad=2 / 72, wspace=0.04)
    axs = [axs] if n == 1 else list(axs)
    return fig, axs


def tag(ax, letter):
    """Panel letter at the top left, outside the axes."""
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=TXT, fontweight="bold", ha="right", va="bottom")


def ci(ax, m, lo, hi, y, color=INK, mfc=None, ms=3.4, horizontal=True, z=3):
    """One estimate with its interval."""
    mfc = color if mfc is None else mfc
    if horizontal:
        if lo is not None:
            ax.plot([lo, hi], [y, y], color=color, lw=0.7, zorder=z, solid_capstyle="butt")
        ax.plot([m], [y], marker="o", ms=ms, mfc=mfc, mec=color, mew=0.7, zorder=z + 1, ls="none")
    else:
        if lo is not None:
            ax.plot([y, y], [lo, hi], color=color, lw=0.7, zorder=z, solid_capstyle="butt")
        ax.plot([y], [m], marker="o", ms=ms, mfc=mfc, mec=color, mew=0.7, zorder=z + 1, ls="none")


def num(v, d=1):
    return f"{v:+.{d}f}".replace("-", "−")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)
    print("wrote", name)


# ---- schematic canvas (points, y down) --------------------------------------------------------------------------------
class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w / 72, h / 72))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(h, 0)
        self.ax.axis("off")
        self.R = self.fig.canvas.get_renderer()

    def text(self, x, y, s, size=SMALL, **k):
        k.setdefault("va", "center")
        k.setdefault("ha", "left")
        k.setdefault("color", INK)
        return self.ax.text(x, y, s, fontsize=size, **k)

    def box(self, x, y, w, h, fill, ec="none", lw=0.5, ls="-", z=1):
        self.ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=ec, lw=lw, ls=ls, zorder=z))

    def rbox(self, x, y, w, h, fill, ec="none", lw=0.6, r=2.0, z=1):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fill, ec=ec,
                                         lw=lw, zorder=z))

    def node(self, x, y, w, h, lines, fill=G08, ec="none", color=INK, size=SMALL, bold_first=False):
        """Rounded box with centred text lines."""
        self.rbox(x, y, w, h, fill, ec=ec)
        n = len(lines)
        for i, s in enumerate(lines):
            self.text(x + w / 2, y + h / 2 + (i - (n - 1) / 2) * (size + 1.0), s, size, ha="center", color=color,
                      fontweight="bold" if (bold_first and i == 0) else "normal")

    def arrow(self, x0, y0, x1, y1, color=INK, ls="-", lw=0.7, ms=4.5):
        self.ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                          linestyle=ls, shrinkA=0, shrinkB=0, zorder=3))

    def line(self, xs, ys, color=INK, lw=0.7, ls="-", z=2):
        self.ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=z)

    def circle(self, x, y, r, fill=GRAY, ec="none", lw=0.6):
        self.ax.add_patch(Circle((x, y), r, fc=fill, ec=ec, lw=lw, zorder=2))

    def poly(self, pts, fill=INK):
        self.ax.add_patch(Polygon(pts, closed=True, fc=fill, ec="none", zorder=3))

    def strip(self, x, y, cols, cell=3.4, gap=0.9):
        """Token strip: cols is a list of colours."""
        for i, c in enumerate(cols):
            self.box(x + i * (cell + gap), y - cell / 2, cell, cell, c)
        return x + len(cols) * (cell + gap)

    def head(self, x, y, letter, title):
        self.text(x, y, letter, TXT, fontweight="bold")
        self.text(x + 9, y, title, TXT, fontweight="bold")

    def inset(self, x, y, w, h):
        a = self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h])
        a.patch.set_alpha(0)
        clean(a)
        return a

    def save(self, name):
        save(self.fig, name)


FRESH = [G25, G15, G35, G15, G25, G35, G25, G15, G25, G35, G15, G35, G25, G15, G25, G35, G15, G25]
LOOP = [INK, GRAY, G50]


def tokens(n_fresh, n_loop, shift=0):
    return [FRESH[(i + shift) % len(FRESH)] for i in range(n_fresh)] + [LOOP[i % 3] for i in range(n_loop)]
