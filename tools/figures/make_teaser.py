#!/usr/bin/env python3
"""Fig. 1 of the paper.

Five numbered bands follow the Introduction, each one a picture or a chart:
  1 Background: a frontier model writes weights with no optimizer, and MATH-500 accuracy rises (reported).
  2 Challenge: forcing the base to answer scores as well as the edit, so the score leaves three questions open.
  3 Question: what an edit changes inside the model, and whether it carries over to other sizes.
  4 Approach: watch what each edit does to a run, against the base and the base forced to answer.
  5 Results: escape, prevention, how truncation works, held-out (four measured charts).
Colour by role: orange = prevention, dark = escape, light gray = base.

Every number is printed in the submitted paper or follows from printed values:
  1  author-reported MATH-500 7.9% -> 48.1% (Sec. 1, 2.1); GPT-6 Astra answering MATH-500 itself 97.9%, our
     measurement (Fig. 1 caption; conditions in the comment of the band-1 code).
  2  MATH-500, frozen protocol, 0.8B: base 8.6%, our replay of the published 50-pass edit 49.6%, base with
     cap-and-box forcing 55.4% (Sec. 3).
  4  development panel, 0.8B (Sec. 4.1, Table 1): runs that form a loop: base 90.6%, sp_p25 87.7%, sp_p50 38.1% (Sec. 5.1: 90.6 minus 52.5);
     looped runs that finish: 1.3%, 46.8%, 28%. The forced row is the base with every capped run made to answer.
  5  n11 activation on a repeated random 32-token block (Sec. 4.2): +0.08, -0.74, -1.72, -2.04,
     -2.18; exact copying 95.1% -> 50.7% (n11-scale) and 95.1% -> 79.9% (Horizon; Sec. 4.4). Loop share against the
     horizon dose (Sec. 5.1): 90.6% minus 5.5, 16.6, 35.2, 52.5 points.
     Loops per 2,000 2B MATH-500 runs, base against sp4 (Sec. 6.1): period < 256: 338 -> 38; >= 1,024: 141 -> 164.
     Rule on held-out OlympiadBench, plain / both forced (Table 6): 2B +14.5 [12.5, 16.6] / +4.3 [2.8, 5.7];
     4B +5.2 [3.6, 6.7] / -0.3 [-1.4, 0.9]; 9B (4B indices) +4.6 [3.4, 6.0] / +0.5 [-0.7, 1.6].
Token strips and pictograms are schematic.
Fonts: Times New Roman and STIX embedded as TrueType (Type 42).
"""
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath
import numpy as np

HERE = Path(__file__).resolve().parent
ORANGE, INK, GRAY = "#D97757", "#2E2D29", "#53565A"


def tint(hexc, a):
    r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02X%02X%02X" % tuple(round(255 - a * (255 - c)) for c in (r, g, b))


G50, G35, G25, G15, G08 = (tint(GRAY, a) for a in (0.5, 0.35, 0.25, 0.15, 0.08))
GRID = tint(GRAY, 0.18)
OTINT = "#F9EBE6"
W, H = 252.0, 302.0
TXT, SMALL, TINY, HEAD = 7.0, 6.3, 5.8, 7.4

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
    "font.size": TXT, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.5,
    "axes.edgecolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY, "xtick.labelcolor": INK,
    "ytick.labelcolor": INK, "text.color": INK, "xtick.major.pad": 1.0, "ytick.major.pad": 1.5,
})
fig = plt.figure(figsize=(W / 72, H / 72))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")
R = fig.canvas.get_renderer()


def text(x, y, s, size=SMALL, **k):
    k.setdefault("va", "center")
    k.setdefault("ha", "left")
    k.setdefault("color", INK)
    return ax.text(x, y, s, fontsize=size, **k)


def inline(x, y, parts, size=TXT):
    for s, wt, st in parts:
        t = text(x, y, s, size, fontweight=wt, fontstyle=st)
        x += t.get_window_extent(R).width * 72 / fig.dpi
    return x


def box(x, y, w, h, fill):
    ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec="none", lw=0))


def head(y, n, title, rest=""):
    box(0, y - 4.5, 9, 9, INK)
    text(4.5, y + 0.15, str(n), 6.8, ha="center", color="white", fontweight="bold")
    return inline(12, y, [(title, "bold", "normal"), (rest, "normal", "normal")], HEAD)


def arrow(x0, y0, x1, y1, color=INK, ls="-", lw=0.7, ms=3.8):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 linestyle=ls, shrinkA=0, shrinkB=0))


def grid(x, y, cols, rows, cell, gap, marked=(), mark=INK, fill=G25):
    for r in range(rows):
        for c in range(cols):
            box(x + c * (cell + gap), y + r * (cell + gap), cell, cell, mark if (c, r) in marked else fill)
    return x + cols * (cell + gap) - gap


def qmark(x, y, r=3.6, fill=INK):
    ax.add_patch(Circle((x, y), r, fc=fill, ec="none"))
    text(x, y + 0.2, "?", 6.6, ha="center", color="white", fontweight="bold")


def inset(x, y, w, h):
    a = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    a.patch.set_alpha(0)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.tick_params(axis="both", length=2, width=0.5, labelsize=TINY)
    a.set_axisbelow(True)
    return a


def tag(x, y, w, s, fill, h=6.6):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.3", fc=fill, ec="none"))
    text(x + w / 2, y + 0.15, s, TINY, ha="center", color="white")


# Path data of the public OpenAI logo mark (SVG, 1,347 bytes), typed in here; nothing was downloaded. The
# mark is OpenAI's trademark, used here only to name the editor.
GPT_D = ("M22.282 9.821a5.985 5.985 0 0 0-.516-4.91 6.046 6.046 0 0 0-6.51-2.9A6.065 6.065 0 0 0 4.981 4.18a5.985 5.985 "
         "0 0 0-3.998 2.9 6.046 6.046 0 0 0 .743 7.097 5.98 5.98 0 0 0 .51 4.911 6.051 6.051 0 0 0 6.515 2.9A5.985 5.985 "
         "0 0 0 13.26 24a6.056 6.056 0 0 0 5.772-4.206 5.99 5.99 0 0 0 3.997-2.9 6.056 6.056 0 0 0-.747-7.073zM13.26 "
         "22.43a4.476 4.476 0 0 1-2.876-1.04l.141-.081 4.779-2.758a.795.795 0 0 0 .392-.681v-6.737l2.02 1.168a.071.071 0 "
         "0 1 .038.052v5.583a4.504 4.504 0 0 1-4.494 4.494zM3.6 18.304a4.47 4.47 0 0 1-.535-3.014l.142.085 4.783 2.759a"
         ".771.771 0 0 0 .78 0l5.843-3.369v2.332a.08.08 0 0 1-.033.062L9.74 19.95a4.5 4.5 0 0 1-6.14-1.646zM2.34 7.896a"
         "4.485 4.485 0 0 1 2.366-1.973V11.6a.766.766 0 0 0 .388.676l5.815 3.355-2.02 1.168a.076.076 0 0 1-.071 0l-4.83-"
         "2.786A4.504 4.504 0 0 1 2.34 7.872zm16.597 3.855l-5.833-3.387L15.119 7.2a.076.076 0 0 1 .071 0l4.83 2.791a4.494 "
         "4.494 0 0 1-.676 8.105v-5.678a.79.79 0 0 0-.407-.667zm2.01-3.023l-.141-.085-4.774-2.782a.776.776 0 0 0-.785 0L9."
         "409 9.23V6.897a.066.066 0 0 1 .028-.061l4.83-2.787a4.5 4.5 0 0 1 6.68 4.66zm-12.64 4.135l-2.02-1.164a.08.08 0 0 "
         "1-.038-.057V6.075a4.5 4.5 0 0 1 7.375-3.453l-.142.08L8.704 5.46a.795.795 0 0 0-.393.681zm1.097-2.365l2.602-1.5 "
         "2.607 1.5v2.999l-2.597 1.5-2.607-1.5z")


def _arc(p0, rx, ry, phi, fa, fs, p1, n=24):
    """SVG elliptical arc (endpoint form, SVG 1.1 appendix F.6.5) as n points after p0."""
    (x1, y1), (x2, y2) = p0, p1
    if rx == 0 or ry == 0 or (x1 == x2 and y1 == y2):
        return [tuple(p1)]
    cp, sp = np.cos(np.radians(phi)), np.sin(np.radians(phi))
    dx, dy = (x1 - x2) / 2, (y1 - y2) / 2
    xp, yp = cp * dx + sp * dy, -sp * dx + cp * dy
    rx, ry = abs(rx), abs(ry)
    lam = xp ** 2 / rx ** 2 + yp ** 2 / ry ** 2
    if lam > 1:
        rx, ry = rx * np.sqrt(lam), ry * np.sqrt(lam)
    num = rx ** 2 * ry ** 2 - rx ** 2 * yp ** 2 - ry ** 2 * xp ** 2
    co = np.sqrt(max(num / (rx ** 2 * yp ** 2 + ry ** 2 * xp ** 2), 0.0)) * (-1 if fa == fs else 1)
    cxp, cyp = co * rx * yp / ry, -co * ry * xp / rx
    ccx, ccy = cp * cxp - sp * cyp + (x1 + x2) / 2, sp * cxp + cp * cyp + (y1 + y2) / 2
    ang = lambda u, v: np.arctan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])
    u, v = ((xp - cxp) / rx, (yp - cyp) / ry), ((-xp - cxp) / rx, (-yp - cyp) / ry)
    t1, dt = ang((1, 0), u), ang(u, v)
    if not fs and dt > 0:
        dt -= 2 * np.pi
    elif fs and dt < 0:
        dt += 2 * np.pi
    ts = t1 + dt * np.linspace(0, 1, n + 1)[1:]
    return [(ccx + rx * np.cos(t) * cp - ry * np.sin(t) * sp, ccy + rx * np.cos(t) * sp + ry * np.sin(t) * cp) for t in ts]


def svg_path(d, x0, y0, s):
    """Parse an SVG path (M L H V A Z, absolute or relative) into a matplotlib Path at (x0, y0), scale s (y down)."""
    toks = re.findall(r"[MmLlHhVvAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", d)
    nargs = {"M": 2, "L": 2, "H": 1, "V": 1, "A": 7}
    polys, cur, pos, start, cmd, i = [], [], np.zeros(2), np.zeros(2), None, 0
    while i < len(toks):
        if toks[i].isalpha():
            cmd = toks[i]
            i += 1
            if cmd in "Zz":
                if cur:
                    polys.append(cur)
                cur, pos = [], start.copy()
                continue
        C, rel = cmd.upper(), cmd.islower()
        a = [float(t) for t in toks[i:i + nargs[C]]]
        i += nargs[C]
        base = pos if rel else np.zeros(2)
        if C == "M":
            if cur:
                polys.append(cur)
            pos = base + a
            start, cur = pos.copy(), [tuple(pos)]
            cmd = "l" if rel else "L"
        elif C == "L":
            pos = base + a
            cur.append(tuple(pos))
        elif C == "H":
            pos = np.array([(pos[0] if rel else 0) + a[0], pos[1]])
            cur.append(tuple(pos))
        elif C == "V":
            pos = np.array([pos[0], (pos[1] if rel else 0) + a[0]])
            cur.append(tuple(pos))
        else:
            end = base + a[5:7]
            cur += _arc(pos, a[0], a[1], a[2], int(a[3]), int(a[4]), end)
            pos = end
    if cur:
        polys.append(cur)
    verts, codes = [], []
    for p in polys:
        verts += [(x0 + s * x, y0 + s * y) for x, y in p] + [(0, 0)]
        codes += [MPath.MOVETO] + [MPath.LINETO] * (len(p) - 1) + [MPath.CLOSEPOLY]
    return MPath(verts, codes)


# 1 Background ---------------------------------------------------------------------------------------------------------
y = 5
head(y, 1, "Background: ", "a frontier model edits weights directly")
c = y + 17
# the chart, which gains a bar for Astra answering MATH-500 itself, starts after the second arrow and fills the row.
GAP, AL, AL2, BW = 4.0, 30.0, 20.0, 16.0
GW = 9 * 3.0 + 8 * 0.8
inv = ax.transData.inverted()
# the editor, named as in Sections 2-3; its icon is centred over its label, which starts at the left margin
lab = text(0.6, c + 12, "GPT-6 Astra", TINY)
lw_ = lab.get_window_extent(R).width * 72 / fig.dpi
LX0 = 0.6 + lw_ / 2 - BW / 2
LX1 = LX0 + BW
a1 = LX1 + GAP
g0 = a1 + AL + GAP
a2 = g0 + GW + GAP
CL = a2 + AL2 + GAP                     # left edge of the chart's tick labels
# MATH-500 accuracy. Qwen before and after the published edit: author-reported (Sec. 1, 2.1). GPT-6 Astra answering
# MATH-500 itself: 97.9% (1,958 of 2,000 answers, 500 problems x 4; gpt-6-astra at max effort, one tool-free session per
# answer, provider-managed sampling, the open models' grader), measured in this project's five-way evaluation (its
# summary file is not in this repository); not author-reported, so its bar is drawn open.
text(CL, y + 9.5, "MATH-500 accuracy (%): Qwen reported, Astra ours", TINY)
RX1 = 240.0
rb = inset(CL + 10, y + 12.5, RX1 - CL - 10, 16)
vals1 = [7.9, 48.1, 97.9]
rb.bar([0, 1, 2], vals1, width=0.6, color=[G50, GRAY, "white"], edgecolor=[G50, GRAY, GRAY], linewidth=0.7, zorder=2)
for i, v in enumerate(vals1):
    # the open Astra bar carries its value inside, below its top, clear of the chart title
    rb.text(i, v - 5 if i == 2 else v + 3.5, f"{v:.1f}", ha="center", va="top" if i == 2 else "bottom",
            fontsize=TINY, color=INK, zorder=3)
rb.set_xlim(-0.6, 2.6)
rb.set_ylim(0, 118)
rb.set_xticks([0, 1, 2])
rb.set_xticklabels(["before", "after", "Astra"])
rb.set_yticks([0, 50, 100])
rb.grid(True, axis="y", color=GRID, lw=0.4)
# shift the chart so that its tick labels start exactly at CL
off = CL - inv.transform((rb.get_tightbbox(R).x0, 0))[0]
p = rb.get_position()
rb.set_position([p.x0 + off / W, p.y0, (RX1 - (CL + 10 + off)) / W, p.height])
# the GPT mark, BW x BW, centred where the box was (its 24-unit viewBox spans the mark to within 0.6 units)
ax.add_patch(PathPatch(svg_path(GPT_D, LX0, c - BW / 2, BW / 24), fc=GRAY, ec="none", lw=0))
arrow(a1, c, a1 + AL, c)
am = a1 + AL / 2
text(am, c - 3.8, "writes", TINY, ha="center")
# no optimizer: the same orange slash as the crossed-out loop in band 3
text(am, c + 5.2, r"$\nabla$ optimizer", TINY, ha="center")
ax.plot([am - 13, am + 13], [c + 6.4, c + 2.4], color=ORANGE, lw=0.9, solid_capstyle="round", zorder=6)
gx = grid(g0, c - 7.3, 9, 4, 3.0, 0.8, marked={(1, 1), (6, 0), (4, 3), (7, 2)})
text((g0 + gx) / 2, c + 12, "Qwen3.5-0.8B weights", TINY, ha="center")
arrow(a2, c, a2 + AL2, c)

# 2 Challenge ----------------------------------------------------------------------------------------------------------
y = 47
head(y, 2, "Challenge: ", "the score does not show what the edit did")
text(12, y + 9, "MATH-500 accuracy (%)", TINY)
bx = inset(24, y + 12.5, 92, 21)
vals = [8.6, 49.6, 55.4]
bx.bar(range(3), vals, width=0.6, color=[G50, GRAY, "white"], edgecolor=[G50, GRAY, GRAY], linewidth=0.7,
       hatch=None, zorder=2)
for i, v in enumerate(vals):
    bx.text(i, v + 2.5, f"{v:.1f}", ha="center", va="bottom", fontsize=TINY, color=INK)
bx.set_xlim(-0.55, 2.55)
bx.set_ylim(0, 76)
bx.set_xticks(range(3))
bx.set_xticklabels(["base", "edited", "base, forced"])
bx.set_yticks([0, 50])
bx.grid(True, axis="y", color=GRID, lw=0.4)
# three things a score leaves open
QX, LX = 130, 186
r = y + 11
grid(QX, r - 5.1, 4, 3, 2.9, 0.7, marked={(2, 1)})
arrow(QX + 17, r, QX + 26, r)
qmark(QX + 31.5, r)
text(LX, r, "what changed inside?", SMALL)
r = y + 23
for k, col in enumerate([INK, G50, GRAY, G25]):
    box(QX + k * 3.7, r - 1.5, 3.0, 3.0, col)
    box(QX + 26 + k * 3.7, r - 1.5, 3.0, 3.0, col if k != 2 else "white")
    if k == 2:
        ax.add_patch(Rectangle((QX + 26 + k * 3.7, r - 1.5), 3.0, 3.0, fc="none", ec=GRAY, lw=0.5, ls=(0, (1, 1))))
arrow(QX + 16.5, r, QX + 24, r)
qmark(QX + 45.5, r)
text(LX, r, "at what cost?", SMALL)
r = y + 35
box(QX, r - 2.5, 5, 5, GRAY)
arrow(QX + 7.5, r, QX + 16.5, r)
box(QX + 18.5, r - 5, 10, 10, G25)
qmark(QX + 23.5, r)
text(LX, r, "in other models?", SMALL)

# 3 Question -----------------------------------------------------------------------------------------------------------
y = 98
box(0, y - 6, W, 27, OTINT)
head(y, 3, "Question")
# what computation does each edit change?
c = y + 6.5
grid(62, c - 5.1, 4, 3, 2.9, 0.7, marked={(2, 1)}, mark=ORANGE, fill="white")
arrow(79, c, 87, c)
ax.add_patch(Circle((93, c), 4.3, fc="white", ec=INK, lw=0.7))
text(93, c + 0.2, "?", 6.8, ha="center", fontweight="bold")
arrow(99, c, 107, c)
tag(108, c, 18, "loop", GRAY)
ax.plot([106.5, 127.5], [c + 4.6, c - 4.6], color=ORANGE, lw=0.9, solid_capstyle="round", zorder=5)
text(94, y + 16.8, "what does each edit change?", TINY, ha="center", fontstyle="italic")
# which changes carry over?
xs = [150, 168, 190, 216]
for k, (s, lab) in enumerate(((4.0, "0.8B"), (6.0, "2B"), (8.0, "4B"), (10.0, "9B"))):
    box(xs[k], c + 4.5 - s, s, s, ORANGE if k == 0 else "white")
    text(xs[k] + s / 2, c + 4.5 - s - 3.6, lab, 5.2, ha="center")
    if k:
        x0 = xs[k - 1] + (4.0, 6.0, 8.0)[k - 1] + 1.5
        arrow(x0, c + 1.5, xs[k] - 1.5, c + 1.5)
        text(xs[k] + s / 2, c + 4.5 - s / 2 + 0.2, "?", 6.0, ha="center", fontweight="bold")
text(190, y + 16.8, "which changes carry over?", TINY, ha="center", fontstyle="italic")

# 4 Approach -----------------------------------------------------------------------------------------------------------
y0 = 128
head(y0, 4, "Approach: ", "watch what each edit does to a run")
X0, CELL, GAP = 55.0, 3.4, 0.9
PITCH = CELL + GAP
LIMIT = X0 + 24 * PITCH + 1.2
FRESH = [G25, G15, G35, G15, G25, G35, G25, G15, G25, G35, G15, G35, G25, G15, G25, G35, G15, G25]
LOOP = [INK, GRAY, G50]
B1, B2, TW, BH = 186.0, 219.5, 17.0, 4.6  # bar columns: left edges, full-scale width, height
C1, C2 = B1 + TW / 2 + 4, B2 + TW / 2 + 4
text(LIMIT, y0 + 9.5, "token limit", TINY, ha="center")
text(B1, y0 + 5, "runs that\nloop", TINY, ha="left", linespacing=0.95)
text(B2, y0 + 5, "loops that\nend", TINY, ha="left", linespacing=0.95)


def strip(yy, n_fresh, n_loop, n_after=0, answer=None):
    k = 0
    for i in range(n_fresh):
        box(X0 + k * PITCH, yy - CELL / 2, CELL, CELL, FRESH[i % len(FRESH)])
        k += 1
    if n_loop:
        xa = X0 + k * PITCH
        for i in range(n_loop):
            box(X0 + k * PITCH, yy - CELL / 2, CELL, CELL, LOOP[i % 3])
            k += 1
        ax.plot([xa, X0 + k * PITCH - GAP], [yy + CELL / 2 + 1.4, yy + CELL / 2 + 1.4], color=INK, lw=0.6,
                solid_capstyle="butt")
    for i in range(n_after):
        box(X0 + k * PITCH, yy - CELL / 2, CELL, CELL, FRESH[(i + 5) % len(FRESH)])
        k += 1
    if answer:
        tag(X0 + k * PITCH + 0.8, yy, 21, "answer", answer)


rows = [("base", G50, 90.6, 1.3), ("base, forced", "white", 90.6, None),
        ("escape edit", INK, 87.7, 46.8), ("prevention edit", ORANGE, 38.1, 28.0)]
ys = [y0 + 19.5 + 9.6 * i for i in range(4)]
for (name, col, a, b), yy in zip(rows, ys):
    ax.add_patch(Rectangle((0, yy - 2.4), 2.2, 4.8, fc=col, ec=GRAY if col == "white" else "none", lw=0.5))
    text(4.8, yy, name, SMALL)
    for bx0, v in ((B1, a), (B2, b)):
        box(bx0, yy - BH / 2, TW, BH, G15)
        if v is None:  # every capped run is made to answer
            ax.add_patch(Rectangle((bx0, yy - BH / 2), TW, BH, fc="white", ec=GRAY, lw=0.5))
            text(bx0 + TW / 2, yy + 0.1, "forced", 5.2, ha="center", fontstyle="italic")
            continue
        box(bx0, yy - BH / 2, TW * v / 100, BH, G50 if col == "white" else col)
        text(bx0 + TW + 1.5, yy, f"{v:.0f}%", SMALL)
strip(ys[0], 8, 16)
strip(ys[1], 8, 16)
tag(LIMIT + 2.2, ys[1], 21, "answer", GRAY)
strip(ys[2], 8, 9, n_after=2, answer=INK)
strip(ys[3], 14, 0, answer=ORANGE)
ax.plot([LIMIT, LIMIT], [ys[0] - 5.5, ys[3] + 4.5], color=INK, lw=1.0, solid_capstyle="butt")
text(X0 + 8 * PITCH, ys[0] - 5.6, "loop", TINY)
xb = X0 + 17 * PITCH - GAP / 2
ax.add_patch(Polygon([[xb - 1.7, ys[2] - 4.9], [xb + 1.7, ys[2] - 4.9], [xb, ys[2] - 2.4]], closed=True, fc=INK,
                     ec="none"))

# 5 Results ------------------------------------------------------------------------------------------------------------
y = 187
head(y, 5, "Results: ", "two classes; one carries from 0.8B to 9B")
PW, P1, P2, PY = 124.0, 46.0, 59.0, y + 7
QY = PY + P1 + 3
for px, py, ph, bar in ((0, PY, P1, INK), (PW + 4, PY, P1, ORANGE), (0, QY, P2, ORANGE), (PW + 4, QY, P2, ORANGE)):
    box(px, py, PW, ph, G08)
    box(px, py, 2.2, ph, bar)


def title(px, py, a, b):
    inline(px + 5.5, py + 6.5, [(a, "bold", "normal"), (b, "normal", "normal")], SMALL)


# escape
px = 0
title(px, PY, "Escape: ", "a repetition detector neuron")
text(px + 5.5, PY + 13.5, "its activation at each occurrence of a passage", TINY)
ea = inset(px + 20, PY + 17, 97, 20)
act = [0.08, -0.74, -1.72, -2.04, -2.18]
ea.axhline(0, color=GRAY, lw=0.5, zorder=1)
ea.plot(range(1, 6), act, color=INK, lw=1.1, marker="o", ms=3.0, mec=G08, mew=0.6, zorder=3, clip_on=False)
ea.text(5.15, -0.22, "copying 95% → 51%", fontsize=TINY, va="top", ha="right", color=INK)
ea.set_xlim(0.7, 5.2)
ea.set_ylim(-2.6, 0.5)
ea.set_xticks(range(1, 6))
ea.set_xticklabels(["1st", "2nd", "3rd", "4th", "5th"])
ea.set_yticks([0, -2])
ea.set_yticklabels(["0", "−2"])
ea.grid(True, axis="y", color=GRID, lw=0.4)
# prevention
px = PW + 4
title(px, PY, "Prevention: ", "decay of four GDN heads")
text(px + 5.5, PY + 13.5, "runs that loop (%) as the horizon shrinks", TINY)
pa = inset(px + 20, PY + 17, 97, 20)
share = [90.6, 85.1, 74.0, 55.4, 38.1]
pa.plot(range(5), share, color=ORANGE, lw=1.1, zorder=2, clip_on=False)
pa.plot(range(1, 5), share[1:], ls="none", marker="o", ms=3.0, mfc=ORANGE, mec=G08, mew=0.6, zorder=3, clip_on=False)
pa.plot([0], share[:1], ls="none", marker="o", ms=3.0, mfc=G50, mec=G08, mew=0.6, zorder=3, clip_on=False)
pa.text(-0.2, 4, "copying 95% → 80%", fontsize=TINY, va="bottom", ha="left", color=INK)
pa.set_xlim(-0.3, 4.3)
pa.set_ylim(0, 108)
pa.set_xticks(range(5))
pa.set_xticklabels(["base", "÷4", "÷32", "÷256", "÷4096"])
pa.set_yticks([0, 100])
pa.grid(True, axis="y", color=GRID, lw=0.4)
# how
px = 0
title(px, QY, "How: ", "short loops go, long ones stay")
text(px + 5.5, QY + 13.5, "loops per 2,000 runs", TINY)
ma = inset(px + 24, QY + 17, 93, 32)
wbar = 0.3
ma.bar([-wbar / 2 - 0.02, 1 - wbar / 2 - 0.02], [338, 141], width=wbar, color=G50, linewidth=0, zorder=2)
ma.bar([wbar / 2 + 0.02, 1 + wbar / 2 + 0.02], [38, 164], width=wbar, color=ORANGE, linewidth=0, zorder=2)
for x, a, b in ((0, 338, 38), (1, 141, 164)):
    ma.text(x - wbar / 2 - 0.02, a + 8, str(a), ha="center", va="bottom", fontsize=TINY, color=INK)
    ma.text(x + wbar / 2 + 0.02, b + 8, str(b), ha="center", va="bottom", fontsize=TINY, color=INK)
ma.set_xlim(-0.5, 2.05)
ma.set_ylim(0, 430)
ma.set_xticks([0, 1])
ma.set_xticklabels(["period < 256", "period ≥ 1,024"])
ma.set_yticks([0, 200, 400])
ma.grid(True, axis="y", color=GRID, lw=0.4)
for yk, lab, col in ((330, "base", G50), (235, "÷4096", ORANGE)):
    ma.add_patch(Rectangle((1.52, yk - 28), 0.085, 56, fc=col, ec="none", zorder=3))
    ma.text(1.65, yk, lab, fontsize=TINY, va="center", ha="left", color=INK)
# held-out
px = PW + 4
title(px, QY, "Held-out: ", "the rule across sizes")
text(px + 5.5, QY + 13.5, "Δ accuracy (points), 95% CI", TINY)
ra = inset(px + 20, QY + 16, 98, 33)
rrows = [("2B", (14.5, 12.5, 16.6), (4.3, 2.8, 5.7)), ("4B", (5.2, 3.6, 6.7), (-0.3, -1.4, 0.9)),
         ("9B", (4.6, 3.4, 6.0), (0.5, -0.7, 1.6))]
ra.axvline(0, color=GRAY, lw=0.5, zorder=1)
for i, (name, pl, fo) in enumerate(rrows):
    yy = len(rrows) - 1 - i
    for (m, lo, hi), dy, mfc in ((pl, 0.23, ORANGE), (fo, -0.23, G08)):
        ra.plot([lo, hi], [yy + dy, yy + dy], color=ORANGE, lw=0.7, zorder=3, solid_capstyle="butt")
        ra.plot([m], [yy + dy], marker="o", ms=3.2, mfc=mfc, mec=ORANGE, mew=0.8 if mfc == G08 else 0.5, zorder=4)
        ra.text(hi + 0.7, yy + dy, f"{m:+.1f}".replace("-", "−"), fontsize=TINY, va="center", ha="left", color=INK)
    text(px + 5.5, QY + 16 + (i + 0.5) * 33 / len(rrows), name, SMALL)
ra.set_xlim(-2.5, 21.5)
ra.set_ylim(-0.5, len(rrows) - 0.5)
ra.set_yticks([])
ra.spines["left"].set_visible(False)
ra.set_xticks([0, 5, 10, 15, 20])
ra.grid(True, axis="x", color=GRID, lw=0.4)
for yk, lab, mfc in ((0.62, "plain", ORANGE), (0.1, "both forced", G08)):
    ra.plot([12.4], [yk], marker="o", ms=3.2, mfc=mfc, mec=ORANGE, mew=0.8 if mfc == G08 else 0.5, ls="none", zorder=4)
    ra.text(13.5, yk, lab, fontsize=TINY, va="center", ha="left", color=INK)

(HERE / "out").mkdir(exist_ok=True)
fig.savefig(HERE / "out" / "fig1.pdf")
fig.savefig(HERE / "out" / "fig1.png", dpi=300)
print("wrote", HERE / "out" / "fig1.pdf")
