#!/usr/bin/env python3
"""The remaining visuals of Sections 3-7 for main.tex. All are one column wide, use the print sizes of paper_figs.py (7.6 to 8.6 pt, larger
than Fig. 1) and are cropped tight. Data sources are those of the matching functions in results.py and methods.py.

  fig_measure   Sec. 3    schematic; 0.8B MATH-500 8.6 / 34.3 / 55.4% (check R8)
  fig_writes    Sec. 4    schematic
  fig_detector  Sec. 4.2  paper text (a); t57_analysis.json (b)
  fig_generic   Sec. 4.3  t52_analysis.json
  fig_tax       Sec. 4.4  t68_analysis.json (a); paper text (b)
  fig_transfer  Sec. 4.7  paper text
  fig_dose08    Sec. 5.1  paper text
  fig_heads     Sec. 5.4  e91011_analysis.json
  fig_probes    Sec. 6.2  schematic
  fig_period    Sec. 6.1  fp_analysis.json, r1_period.json
  fig_local     Sec. 6.2-6.4  fp2, fp3, fp4, fp7 analysis files
  fig_protocol  Sec. 7    schematic
  fig_forcing   Sec. 7    e3 (E2b), e467 (E7), hcb, e91011 (E11); 4B and 9B greedy from Sec. 5.4
  fig_capped    Sec. 7    h1x_crosstab.json
"""
import numpy as np

from fstyle import *
from paper_figs import B, S, T, out, bare_y


def sub(n, w=COL, h=120.0, **kw):
    fig, axs = plt.subplots(*n, figsize=(w / 72, h / 72), constrained_layout=True, **kw)
    fig.get_layout_engine().set(w_pad=1.5 / 72, h_pad=2 / 72, wspace=0.04, hspace=0.05)
    return fig, axs


def ttl(ax, s):
    ax.set_title(s, loc="left", fontsize=B, fontweight="bold")


# ---------------------------------------------------------------------------------------------------------------------
def fig_measure():
    c = Canvas(COL, 168)
    c.text(0, 5, "(a) Loop detector", B, fontweight="bold")
    PAT = [INK, G50, GRAY, G25, INK, G35, GRAY, G50]
    x0, y, cell, gap = 4, 34, 3.5, 0.85
    pitch = cell + gap
    c.strip(x0, y, [FRESH[i % len(FRESH)] for i in range(9)] + [PAT[i % 8] for i in range(46)], cell, gap)
    for k, lab in enumerate(("1st", "2nd", "3rd")):
        xa = x0 + (9 + 8 * k) * pitch
        xb = xa + 12 * pitch - gap
        yy = y + 7.5 + 7 * k
        c.line([xa, xa, xb, xb], [yy - 2, yy, yy, yy - 2], color=ORANGE if k == 2 else INK, lw=0.8)
        c.text(xb + 3, yy, lab, T)
    xo = x0 + 25 * pitch + 12 * pitch - gap
    c.line([xo, xo], [y - 12, y + 4], color=ORANGE, lw=0.9)
    c.text(xo, y - 16, r"detected: onset $t^{\ast}$", T, ha="center")
    xa, xb = x0 + 9 * pitch, x0 + 17 * pitch
    c.line([xa, xa], [y - 6, y - 3], lw=0.6)
    c.line([xb, xb], [y - 6, y - 3], lw=0.6)
    c.line([xa, xb], [y - 4.5, y - 4.5], lw=0.6)
    c.text((xa + xb) / 2, y - 9.5, "period", T, ha="center")
    c.text(x0, 64, "The same 64-token window, seen a third time.", T, color=GRAY)

    Y = 78
    c.text(0, Y, "(b) Forced termination", B, fontweight="bold")
    w1, h1 = 112, 22
    c.node(2, Y + 9, w1, h1, ["thinking reaches", "the token limit?"], fill=G15, size=T)
    c.arrow(2 + w1, Y + 20, 2 + w1 + 16, Y + 20)
    c.text(2 + w1 + 8, Y + 15, "yes", T, ha="center")
    c.node(2 + w1 + 16, Y + 9, 120, h1, ["close the thinking,", "answer ≤ 4,096 tokens"], fill=G25, size=T)
    c.arrow(2 + w1 + 76, Y + 31, 2 + w1 + 76, Y + 39)
    c.node(2 + w1 + 16, Y + 39, 120, h1, ["no answer extracted:", "add boxed cue + 64 tokens"], fill=G25, size=T)
    c.arrow(40, Y + 31, 40, Y + 39)
    c.text(44, Y + 35.5, "no", T)
    c.node(2, Y + 39, 76, h1, ["unchanged"], fill="white", ec=G50, size=T)
    a = c.inset(64, Y + 65, 150, 27)
    vals, labs = [8.6, 34.3, 55.4], ["plain", "+ cap", "+ cap and box"]
    a.barh([2, 1, 0], vals, height=0.66, color=[G50, GRAY, INK], linewidth=0)
    for yv, v in zip([2, 1, 0], vals):
        a.text(v + 1.2, yv, f"{v}%", va="center", fontsize=T)
    a.set_yticks([2, 1, 0])
    a.set_yticklabels(labs, fontsize=T)
    a.set_xlim(0, 72)
    a.set_ylim(-0.6, 2.6)
    a.set_xticks([])
    a.spines["bottom"].set_visible(False)
    out(c.fig, "fig_measure")


# ---------------------------------------------------------------------------------------------------------------------
def fig_writes():
    c = Canvas(COL, 168)
    c.text(0, 5, "(a) What the escape edit rewrites", B, fontweight="bold")
    yr = 22
    c.line([6, 246], [yr, yr], color=GRAY, lw=1.6)
    c.text(246, yr - 6, "residual stream, layer 19", T, color=GRAY, ha="right")
    c.arrow(34, yr, 34, yr + 17, color=GRAY)
    c.text(38, yr + 8, "read: fires on repeats", T)
    c.circle(34, yr + 28, 10, fill=INK)
    c.text(34, yr + 28.2, nm("n11"), T, ha="center", color="white", fontweight="bold")
    c.arrow(44, yr + 28, 116, yr + 28, color=INK)
    c.text(80, yr + 23, "activation $a_t$", T, ha="center")
    c.node(116, yr + 17, 62, 22, ["output", "column $w$"], fill=G25, size=T)
    c.arrow(147, yr + 17, 147, yr + 1.5, color=INK)
    c.text(151, yr + 9, r"writes $a_t\,w$", T)
    c.rbox(184, yr + 19, 62, 18, OTINT)
    c.text(215, yr + 28, r"$w \rightarrow -12\,w$", S, ha="center")
    c.line([178, 184], [yr + 28, yr + 28], color=ORANGE, lw=0.8)

    Y = 76
    c.text(0, Y, "(b) Three controls at the same site", B, fontweight="bold")
    rows = [("dose", r"$w \rightarrow s\,w$,  $s$ from $-48$ to $26$", "is the effect graded?"),
            ("direction", r"$w \rightarrow 12\,|w|\,r$,  32 other directions", "does the direction matter?"),
            ("site", "the same write through other neurons", "does the neuron's gate matter?")]
    for i, (name, form, q) in enumerate(rows):
        y = Y + 9 + i * 28
        c.rbox(0, y, COL, 24, G08)
        c.box(0, y, 2.2, 24, INK)
        c.text(6, y + 7.5, name, S, fontweight="bold")
        c.text(48, y + 7.5, form, T)
        c.text(48, y + 17.5, q, T, fontstyle="italic", color=GRAY)
    out(c.fig, "fig_writes")


# ---------------------------------------------------------------------------------------------------------------------
def fig_detector():
    fig, (a, b) = sub((1, 2), h=112)
    act = [0.07, -0.74, -1.72, -2.04, -2.18]
    a.axhline(0, color=GRAY, lw=0.6)
    a.plot(range(1, 6), act, color=INK, lw=1.2, marker="o", ms=4, mec="white", mew=0.6, clip_on=False, zorder=3)
    a.plot([2, 5], [0.2, 0.2], color=GRAY, lw=0.8, ls=(0, (2, 1.4)))
    a.text(5, 0.32, "shuffled", fontsize=T, ha="right", va="bottom")
    a.set_xticks(range(1, 6))
    a.set_ylim(-2.6, 1.0)
    a.set_xlabel("occurrence of a block")
    a.set_ylabel(nm("n11") + " activation")
    ttl(a, "(a) Repeats")
    clean(a, "y")
    curve = load("t57_analysis.json")["predictions"]["P57b"]["curve_0_7"]
    b.axhline(0, color=GRAY, lw=0.6)
    b.plot(range(len(curve)), curve, color=INK, lw=1.2, marker="o", ms=4, mec="white", mew=0.6, clip_on=False, zorder=3)
    b.set_xticks([0, 2, 4, 6])
    b.set_xlabel("match-length bin")
    ttl(b, "(b) Match length")
    clean(b, "y")
    out(fig, "fig_detector")


# ---------------------------------------------------------------------------------------------------------------------
def fig_generic():
    d = load("t52_analysis.json")
    pts = {**d["panel_dev"], **d["panel"]}
    fig, a = sub((1, 1), h=124)
    for k, v in pts.items():
        if k != "W":
            a.plot(v["close"], v["accuracy"], ls="none", marker="o" if k.startswith("G") else "s", ms=4.2,
                   mfc=G50 if k.startswith("G") else "white", mec=GRAY, mew=0.8, zorder=3)
    w, bp = pts["W"], d["base_panel"]
    a.plot(w["close"], w["accuracy"], ls="none", marker="o", ms=5.2, mfc=INK, mec="white", mew=0.6, zorder=5)
    a.annotate("editor's direction", (w["close"], w["accuracy"]), xytext=(-6, -34), textcoords="offset points",
               fontsize=T, ha="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=1, shrinkB=3))
    a.plot(bp["close"], bp["accuracy"], ls="none", marker="D", ms=4.2, mfc="white", mec=INK, mew=0.9, zorder=4)
    a.annotate("base", (bp["close"], bp["accuracy"]), xytext=(6, 0), textcoords="offset points", fontsize=T, va="center")
    a.plot([], [], ls="none", marker="o", ms=4.2, mfc=G50, mec=GRAY, mew=0.8, label="16 Gaussian directions")
    a.plot([], [], ls="none", marker="s", ms=4.2, mfc="white", mec=GRAY, mew=0.8, label="4 other layer-19 columns")
    a.legend(loc="upper left", fontsize=T)
    a.set_xlim(0, 0.92)
    a.set_ylim(0, 0.62)
    a.set_xlabel("share of runs that close their thinking")
    a.set_ylabel("accuracy")
    clean(a, "both")
    out(fig, "fig_generic")


# ---------------------------------------------------------------------------------------------------------------------
def fig_tax():
    """Exact copying on 144 synthetic items, base to edit (Sec. 4.4). Rows 2-4 and 8 use the changes printed there
    (-2.1, -34.0, -4.9 and 0 points) applied to the 95.1% base."""
    rows = [("0.8B  " + nm("n11-scale"), 95.1, 50.7, INK), ("0.8B  " + nm("n11-rewrite"), 95.1, 93.0, INK),
            ("0.8B  " + nm("Pub-50") + " layer-15 write", 95.1, 90.2, INK), ("0.8B  " + nm("Pub-10"), 95.1, 61.1, GRAY),
            ("2B  homolog × −12", 100.0, 40.3, INK), ("Gemma  detector write", 66.0, 4.2, INK),
            ("0.8B  " + nm("Horizon"), 95.1, 79.9, ORANGE), ("0.8B  " + nm("n998-rewrite"), 95.1, 95.1, ORANGE),
            ("2B  " + nm("Horizon-2B"), 100.0, 100.0, ORANGE), (nm("BaseRule") + ", 2B / 4B / 9B", 100.0, 100.0, ORANGE)]
    fig, b = sub((1, 1), h=132)
    for i, (name, v0, v1, col) in enumerate(rows):
        y = len(rows) - 1 - i
        b.plot([v1, v0], [y, y], color=G35, lw=1.1, zorder=2)
        b.plot([v0], [y], marker="o", ms=4.2, mfc="white", mec=GRAY, mew=0.9, zorder=3, ls="none")
        b.plot([v1], [y], marker="o", ms=4.4, mfc=col, mec="white", mew=0.5, zorder=4, ls="none")
        b.text(v1 - 4 if v1 < v0 - 1 else v1 + 4, y, f"{v1:.0f}", fontsize=T, va="center",
               ha="right" if v1 < v0 - 1 else "left")
    b.axhline(3.5, color=GRID, lw=0.6, zorder=0)
    b.set_yticks(range(len(rows)))
    b.set_yticklabels([r[0] for r in rows][::-1])
    b.set_xlim(-12, 116)
    b.set_ylim(-0.6, len(rows) - 0.4)
    b.set_xticks([0, 50, 100])
    b.set_xlabel("exact copies (%):  ○ base   ● edited", fontname="DejaVu Sans", fontsize=T - 0.6)
    clean(b, "x"); bare_y(b)
    out(fig, "fig_tax")


# ---------------------------------------------------------------------------------------------------------------------
def fig_transfer():
    fig, (a, b) = sub((2, 1), h=162, gridspec_kw={"height_ratios": [1, 1.2]})
    x = np.arange(4)
    m500, oly = [46.8, 21.8, 1.8, 1.8], [22.3, 11.2, 9.6]
    a.bar(x - 0.19, m500, width=0.36, color=GRAY, linewidth=0, zorder=2, label="MATH-500")
    a.bar(x[1:] + 0.19, oly, width=0.36, color=G35, linewidth=0, zorder=2, label="OlympiadBench")
    for xi, v in zip(x, m500):
        a.text(xi - 0.19, v + 1, f"{v}", ha="center", va="bottom", fontsize=T)
    for xi, v in zip(x[1:], oly):
        a.text(xi + 0.19, v + 1, f"{v}", ha="center", va="bottom", fontsize=T)
    a.set_xticks(x)
    a.set_xticklabels(["0.8B", "2B", "4B", "9B"])
    a.set_ylim(0, 58)
    a.set_ylabel("forcing gain (points)")
    a.legend(loc="upper right", fontsize=T)
    ttl(a, "(a) What ending loops can gain")
    clean(a, "y")
    rows = [("0.8B " + nm("n11-scale"), 22.2, None, None, INK), ("2B homolog × (−12)", -4.1, None, None, GRAY),
            ("2B " + nm("n867-random"), -0.5, -3.1, 2.1, GRAY), ("2B " + nm("n867-random") + ", held-out", -2.4, -4.3, -0.5, GRAY),
            ("4B homolog, greedy", 1.2, -3.0, 5.6, GRAY), ("Gemma detector", -1.6, -1.6 - 1.96 * 0.7, -1.6 + 1.96 * 0.7, GRAY)]
    b.axvline(0, color=GRAY, lw=0.6, zorder=1)
    for i, (name, m, lo, hi, col) in enumerate(rows):
        y = len(rows) - 1 - i
        ci(b, m, lo, hi, y, color=col, ms=4)
        b.text((hi if hi is not None else m) + 1.4, y, num(m), fontsize=T, va="center")
    b.set_yticks(range(len(rows)))
    b.set_yticklabels([r[0] for r in rows][::-1])
    b.set_ylim(-0.6, len(rows) - 0.4)
    b.set_xlim(-8, 33)
    b.set_xlabel("Δ accuracy from the base (points)")
    ttl(b, "(b) Writes at the detector site")
    clean(b, "x"); bare_y(b)
    out(fig, "fig_transfer")


# ---------------------------------------------------------------------------------------------------------------------
def fig_dose08():
    fig, a = sub((1, 1), h=108)
    L, acc = [90.6, 85.1, 74.0, 55.4, 38.1], [9.8, 16.2, 31.5, 49.6, 57.8]
    a.plot(range(5), L, color=ORANGE, lw=1.2, marker="o", ms=4, mec="white", mew=0.6, label="runs that loop", zorder=3)
    a.plot(range(5), acc, color=INK, lw=1.2, marker="s", ms=4, mec="white", mew=0.6, label="accuracy", zorder=3)
    a.set_xticks(range(5))
    a.set_xticklabels(["base", "÷4", "÷32", "÷256", "÷4096"])
    a.set_ylim(0, 100)
    a.set_ylabel("% of runs")
    a.set_xlabel("horizon of the " + nm("Horizon heads"))
    a.legend(loc="center left", fontsize=T)
    clean(a, "y")
    out(fig, "fig_dose08")


# ---------------------------------------------------------------------------------------------------------------------
def fig_heads():
    d = load("e91011_analysis.json")
    groups = [("0.8B", d["e10"]["0.8b"]["arms"], [("two long-horizon heads", "long2"), ("two short-horizon heads", "short2")]),
              ("2B", d["e10"]["2b"]["arms"], [("two long-horizon heads", "long2"), ("two short-horizon heads", "short2")]),
              ("4B", d["e9"]["arms"], [("late pair", "late2"), ("L17H6", "s_L17H6"), ("L21H7", "s_L21H7"), ("L4H9", "s_L4H9"),
                                       ("L2H23", "s_L2H23"), ("early pair", "early2")])]
    n = sum(len(g[2]) for g in groups)
    fig, a = sub((1, 1), h=150)
    for x in (0, 1):
        a.axvline(x, color=GRAY, lw=0.6, zorder=1)
    y, ticks, labels = n, [], []
    for gname, arms, rows in groups:
        top = y - 0.5
        for name, k in rows:
            y -= 1
            m, lo, hi = arms[k]["share_L"]
            ci(a, m, lo, hi, y, color=ORANGE if m > 0 else INK, ms=4)
            ticks.append(y); labels.append(name)
        a.text(-0.62, (top + y - 0.5) / 2, gname, transform=a.get_yaxis_transform(), fontsize=B, fontweight="bold",
               ha="left", va="center")
        if y > 0:
            a.axhline(y - 0.5, color=GRID, lw=0.6, zorder=0)
    a.set_yticks(ticks)
    a.set_yticklabels(labels)
    a.set_ylim(-0.6, n - 0.4)
    a.set_xlim(-1.25, 1.3)
    a.set_xlabel("share of the rule's loop reduction")
    clean(a, "x"); bare_y(a)
    out(fig, "fig_heads")


# ---------------------------------------------------------------------------------------------------------------------
def fig_probes():
    c = Canvas(COL, 142)
    c.text(0, 5, "(a) Where the continuations start", B, fontweight="bold")
    PAT = [INK, G50, GRAY, G25, G35, GRAY]
    cell, gap = 3.7, 0.9
    pitch = cell + gap
    x0, y = 4, 29
    c.strip(x0, y, [FRESH[i % len(FRESH)] for i in range(12)] + [PAT[i % 6] for i in range(42)], cell, gap)
    for k in range(7):
        xa = x0 + (12 + 6 * k) * pitch
        c.line([xa, xa + 6 * pitch - gap], [y + 5, y + 5], color=GRAY, lw=0.6)
    c.text(x0 + 12 * pitch, y + 11, "cycles of a base-model loop", T, color=GRAY)
    for name, pos, ha in (("formation", 11.5, "right"), ("entry", 16.5, "left"), ("maintenance", 42, "center")):
        xx = x0 + pos * pitch - gap / 2
        c.poly([[xx - 2.6, y - 9.5], [xx + 2.6, y - 9.5], [xx, y - 4.6]], fill=ORANGE)
        c.text(xx + (-4 if ha == "right" else 4 if ha == "left" else 0), y - (14 if ha == "center" else 7.5), name, T,
               ha=ha, fontweight="bold")
    rows = [("formation", "512 tokens: share that lock into a cycle"), ("entry", "128 tokens in the first cycle: copy fidelity"),
            ("maintenance", "128 tokens after several cycles: copy fidelity")]
    for i, (n, s) in enumerate(rows):
        yy = 49 + i * 10.5
        c.text(4, yy, n, T, fontweight="bold")
        c.text(62, yy, s, T, color=GRAY)

    Y = 85
    c.text(0, Y, "(b) Copy fidelity", B, fontweight="bold")
    ref = [INK, G50, GRAY, G25, G35, GRAY] * 2
    bad = {4, 9}
    xs, big, bg = 78, 10.0, 2.6
    c.text(2, Y + 15, "one period earlier", T)
    c.text(2, Y + 35, "continuation", T)
    for i, r in enumerate(ref):
        xx = xs + i * (big + bg)
        ok = i not in bad
        c.box(xx, Y + 10, big, big, r)
        c.box(xx, Y + 30, big, big, r if ok else "white", ec="none" if ok else ORANGE, lw=1.0)
        c.line([xx + big / 2, xx + big / 2], [Y + 21, Y + 29], color=GRAY if ok else ORANGE, lw=0.7,
               ls="-" if ok else (0, (1.5, 1.2)))
    c.text(2, Y + 52, "fidelity = share of matching tokens (here 10 of 12)", T, color=GRAY)
    out(c.fig, "fig_probes")


# ---------------------------------------------------------------------------------------------------------------------
def fig_period():
    fp = load("fp_analysis.json")["runs"]
    r1 = load("r1_period.json")["families"]
    fig = plt.figure(figsize=(COL / 72, 106 / 72), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=1.5 / 72, h_pad=2 / 72, wspace=0.04, hspace=0.05)
    gs = fig.add_gridspec(1, 2)
    a, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    keys = ["base", "k2", "k4", "k8", "k32", "k256", "sp4"]
    dose = [fp[k]["dose"] for k in keys]
    q = np.array([fp[k]["period_q25_q75"] for k in keys])
    a.fill_between(dose, q[:, 0], q[:, 1], color=O25, lw=0, zorder=1)
    a.plot(dose, [fp[k]["median_period"] for k in keys], color=ORANGE, lw=1.2, marker="o", ms=3.6, mec="white", mew=0.5, zorder=3)
    a.set_xscale("log", base=2)
    a.set_yscale("log")
    a.set_xticks([1, 32, 4096])
    a.set_xticklabels(["base", "÷32", "÷4096"])
    a.set_ylim(20, 5000)
    a.minorticks_off()
    a.set_ylabel("loop period (tokens)")
    ttl(a, "(a) Period by dose")
    clean(a, "y")
    fam = r1["m500_2b"]["sp4"]
    bins = ["short", "mid", "long"]
    x = np.arange(3)
    nb, na = [fam["n_base"][k] for k in bins], [fam["n_arm"][k] for k in bins]
    b.bar(x - 0.2, nb, width=0.38, color=G50, linewidth=0, zorder=2, label="base")
    b.bar(x + 0.2, na, width=0.38, color=ORANGE, linewidth=0, zorder=2, label="÷4096")
    for xi, v0, v1 in zip(x, nb, na):
        b.text(xi - 0.2, v0 + 8, str(v0), ha="center", va="bottom", fontsize=T - 0.6)
        b.text(xi + 0.2, v1 + 8, str(v1), ha="center", va="bottom", fontsize=T - 0.6)
    b.set_xticks(x)
    b.set_xticklabels(["<256", "mid", "≥1,024"])
    b.set_ylim(0, 420)
    b.set_ylabel("loops (2B)")
    b.legend(loc="upper right", fontsize=T, handlelength=0.9)
    ttl(b, "(b) Loops by period")
    clean(b, "y")
    out(fig, "fig_period")


# ---------------------------------------------------------------------------------------------------------------------
def fig_local():
    fp2, fp3, fp4, fp7 = (load(f"fp{n}_analysis.json") for n in (2, 3, 4, 7))
    fig = plt.figure(figsize=(COL / 72, 226 / 72), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=1.5 / 72, h_pad=2 / 72, wspace=0.04, hspace=0.05)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], width_ratios=[1.35, 1])
    a, b, c = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    conds = [("short, entry", "F_short"), ("short, maintenance", "M_short"), ("long, entry", "F_long"),
             ("long, maintenance", "M_long")]
    arms = [(nm("Horizon heads") + " truncated", fp7["dfid"], "sp4", ORANGE, ORANGE, 0.27), (nm("Copy heads") + " removed", fp7["dfid"], "copy4", INK, INK, 0.09),
            ("GDN control", fp2["dfid"], "ctl4", GRAY, "white", -0.09), ("attention control", fp7["dfid"], "ctlcopy4", INK, "white", -0.27)]
    a.axvline(0, color=GRAY, lw=0.6, zorder=1)
    for i, (cname, ck) in enumerate(conds):
        y = len(conds) - 1 - i
        for name, src, k, col, mfc, dy in arms:
            ci(a, *src[f"{k}_{ck}"], y + dy, color=col, mfc=mfc, ms=3.6)
    for name, src, k, col, mfc, dy in arms:
        a.plot([], [], ls="none", marker="o", ms=3.6, mfc=mfc, mec=col, mew=0.7, label=name)
    a.legend(loc="upper center", bbox_to_anchor=(0.36, -0.36), ncol=2, fontsize=T - 0.4, labelspacing=0.15,
             columnspacing=1.0, handletextpad=0.2, borderaxespad=0.0)
    a.set_yticks(range(len(conds)))
    a.set_yticklabels([cn for cn, _ in conds][::-1])
    a.set_ylim(-0.6, len(conds) - 0.4)
    a.set_xlabel("change in copy fidelity")
    ttl(a, "(a) Fidelity, by loop and stage")
    clean(a, "x"); bare_y(a)
    cs = fp3["cs"]
    for k, col, ls, lab in (("base", GRAY, "-", "base"), ("k32", O50, "-", "÷32"), ("sp4", ORANGE, "-", "÷4096")):
        b.plot(cs, fp3["curve"][k]["short"], color=col, lw=1.2, ls=ls, marker="o", ms=3.6, mec="white", mew=0.5, label=lab, zorder=3)
    b.set_xticks(cs)
    b.set_ylim(0, 1.02)
    b.set_xlabel("completed cycles")
    b.set_ylabel("copy fidelity")
    b.legend(loc="lower right", fontsize=T, borderaxespad=0.1)
    ttl(b, "(b) Reinforcement")
    clean(b, "y")
    names = [("base", "base", G50), ("k32", "÷32", O50), ("sp4", "÷4096", ORANGE)]
    vals = [fp4["rate"][k]["A0"]["all"] for k, _, _ in names]
    c.bar(range(3), vals, width=0.62, color=[n[2] for n in names], linewidth=0, zorder=2)
    for i, v in enumerate(vals):
        c.text(i, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=T)
    c.set_xticks(range(3))
    c.set_xticklabels([n[1] for n in names], fontsize=T - 0.4)
    c.set_ylim(0, 0.7)
    c.set_ylabel("lock-in share")
    ttl(c, "(c) Formation")
    clean(c, "y")
    out(fig, "fig_local")


# ---------------------------------------------------------------------------------------------------------------------
def fig_protocol():
    c = Canvas(COL, 136)
    steps = [("existing runs", "base and R3 (2B)", False), ("H1 registered", "checkpoints, analysis, four predictions", True),
             ("new plain arms", "sp4, rule at 2B, 4B, 9B; 4B, 9B controls", False),
             ("HCB registered", "after the plain results, before any forced run", True),
             ("forced runs", "every arm and its base", False), ("later registered", "2B controls (E6), 0.8B rule (E11)", True)]
    x = 8
    c.line([x, x], [8, 128], color=GRAY, lw=1.0)
    for i, (name, what, reg) in enumerate(steps):
        y = 10 + i * 23
        c.circle(x, y, 3.6, fill=ORANGE if reg else INK)
        c.text(x + 9, y - 0.5, name, S, fontweight="bold")
        c.text(x + 9, y + 9.5, what, T, color=GRAY)
    c.circle(150, 10, 3.0, fill=ORANGE)
    c.text(156, 10, "registration", T)
    c.circle(150, 21, 3.0, fill=INK)
    c.text(156, 21, "generation", T)
    out(c.fig, "fig_protocol")


# ---------------------------------------------------------------------------------------------------------------------
def fig_forcing():
    hcb = load("hcb_analysis.json")
    e2b = load("e3_analysis.json")["e2b"]
    e7 = load("e467_analysis.json")["e7"]["cb"]
    e11 = load("e91011_analysis.json")["e11"]["cb"]
    groups = [("MATH-500", [("0.8B", pct(e7["rule4"]["d_cb"]), False), ("2B", pct(e2b["rule4"]["d_cb"]), True),
                            ("4B, greedy", [-2.0, -3.8, -0.2], False), ("9B, greedy", [-0.2, -1.4, 1.0], False)]),
              ("Olympiad", [("0.8B", pct(e11["rule4"]["d_cb"]), False), ("2B", pct(hcb["rule4_2b"]["d_cb"]), True),
                            ("4B", pct(hcb["rule4_4b"]["d_cb"]), True), ("9B", pct(hcb["rule4_9b"]["d_cb"]), True)])]
    fig, a = sub((1, 1), h=120)
    a.axvline(0, color=GRAY, lw=0.6, zorder=1)
    y, ticks, labels = 8, [], []
    for gname, rows in groups:
        top = y - 0.5
        for name, (m, lo, hi), four in rows:
            y -= 1
            ci(a, m, lo, hi, y, color=ORANGE, mfc=ORANGE if lo > 0 else "white", ms=4)
            a.text(hi + 0.5, y, num(m), fontsize=T, va="center")
            ticks.append(y); labels.append(name + ("*" if four else ""))
        a.text(-0.5, (top + y - 0.5) / 2, gname, transform=a.get_yaxis_transform(), fontsize=S, fontweight="bold",
               ha="left", va="center", rotation=90)
        if y > 0:
            a.axhline(y - 0.5, color=GRID, lw=0.6, zorder=0)
    a.set_yticks(ticks)
    a.set_yticklabels(labels)
    a.set_ylim(-0.6, 7.6)
    a.set_xlim(-5, 12)
    a.set_xticks([-4, 0, 4, 8])
    a.set_xlabel("rule minus base, both forced (points)")
    clean(a, "x"); bare_y(a)
    out(fig, "fig_forcing")


# ---------------------------------------------------------------------------------------------------------------------
def fig_capped():
    x = load("h1x_crosstab.json")
    fig, axs = sub((1, 2), h=126, sharey=True)
    for ax, size in zip(axs, ("4b", "9b")):
        arms = [("base", "base"), ("rule", "rule4"), ("control", "rulectl4")]
        loop = [100 * x[size][k]["loop1_cap1"]["share"] for _, k in arms]
        nol = [100 * x[size][k]["loop0_cap1"]["share"] for _, k in arms]
        ax.bar(range(3), nol, width=0.62, color=[G50, ORANGE, G50], linewidth=0, zorder=2)
        ax.bar(range(3), loop, bottom=nol, width=0.62, color=[GRAY, tint(ORANGE, 0.55), GRAY], linewidth=0, zorder=2,
               hatch="////", edgecolor="white")
        for i, (v0, v1) in enumerate(zip(nol, loop)):
            ax.text(i, v0 / 2, f"{v0:.1f}", ha="center", va="center", fontsize=T)
            ax.text(i, v0 + v1 + 0.6, f"{v1:.1f}", ha="center", va="bottom", fontsize=T)
        ax.set_xticks(range(3))
        ax.set_xticklabels([n for n, _ in arms])
        ttl(ax, size.upper())
        ax.set_ylim(0, 33)
        clean(ax, "y")
    axs[0].set_ylabel("runs at the token limit (%)")
    h = [plt.Rectangle((0, 0), 1, 1, fc=G50, ec="none", label="no detected loop"),
         plt.Rectangle((0, 0), 1, 1, fc=GRAY, ec="white", hatch="////", label="detected loop")]
    fig.legend(handles=h, loc="outside lower center", ncol=2, fontsize=T, borderaxespad=0.0)
    out(fig, "fig_capped")


if __name__ == "__main__":
    for f in (fig_measure, fig_writes, fig_detector, fig_generic, fig_tax, fig_transfer, fig_dose08, fig_heads, fig_probes,
              fig_period, fig_local, fig_protocol, fig_forcing, fig_capped):
        f()
