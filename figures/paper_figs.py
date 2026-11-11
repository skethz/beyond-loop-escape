#!/usr/bin/env python3
"""The five figures that main.tex includes from Sections 4-7, redrawn for print:
every label is larger than the text of Fig. 1 (smallest 7.6 pt here; Fig. 1 uses 5.8 to 7.4 pt), the files are cropped
tight so the caption sits close, and only the two main results span both columns.

  fig_heldout.pdf           two columns  Sec. 7     h1, hcb, e467 (E6), e91011 (E11)
  fig_rule_null.pdf         two columns  Sec. 5.4   e3_analysis.json
  fig_published.pdf         one column   Sec. 4.6   e12, e13, e14 analysis files
  fig_specific.pdf          one column   Sec. 6.7   hy_analysis.json
  fig_method_rule_col.pdf   one column   Sec. 5.4   schematic
Written straight into ../figures/. The exploratory versions stay in results.py and methods.py.
"""
import numpy as np

from fstyle import *

FIG = HERE.parent / "figures"
B, S, T = 8.6, 8.0, 7.6  # title, label, tick sizes (pt); Fig. 1 uses at most 7.4
plt.rcParams.update({"font.size": S, "axes.labelsize": S, "xtick.labelsize": T, "ytick.labelsize": T,
                     "axes.titlesize": S, "legend.fontsize": T, "lines.markersize": 3.6})


def out(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(HERE / f"paper_{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print("wrote", name)


def letter(ax, s):
    ax.text(0.0, 1.03, s, transform=ax.transAxes, fontsize=B, fontweight="bold", ha="left", va="bottom")


def bare_y(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


# ---------------------------------------------------------------------------------------------------------------------
def fig_heldout():
    h1, hcb = load("h1_analysis.json"), load("hcb_analysis.json")
    e6 = load("e467_analysis.json")["e6"]
    e11 = load("e91011_analysis.json")["e11"]
    groups = [("0.8B", [(nm("Horizon"), e11["arms"]["sp_p50"]["dacc"], e11["cb"]["sp_p50"]["d_cb"], ORANGE),
                        (nm("BaseRule"), e11["arms"]["rule4"]["dacc"], e11["cb"]["rule4"]["d_cb"], ORANGE),
                        ("control", e11["arms"]["rulectl4"]["dacc"], e11["cb"]["rulectl4"]["d_cb"], GRAY)]),
              ("2B", [(nm("Horizon-2B"), h1["2b"]["sp4"]["dacc"], hcb["sp4"]["d_cb"], ORANGE),
                      (nm("BaseRule"), h1["2b"]["rule4"]["dacc"], hcb["rule4_2b"]["d_cb"], ORANGE),
                      (nm("Horizon-2B") + " control", e6["arms"]["ctl4"]["dacc"], e6["cb"]["ctl4"]["d_cb"], GRAY),
                      (nm("BaseRule") + " control", e6["arms"]["rulectl4"]["dacc"], e6["cb"]["rulectl4"]["d_cb"], GRAY),
                      (nm("n867-random"), h1["2b"]["R3"]["dacc"], hcb["R3"]["d_cb"], INK)]),
              ("4B", [(nm("BaseRule"), h1["4b"]["rule4"]["dacc"], hcb["rule4_4b"]["d_cb"], ORANGE),
                      ("control", h1["4b"]["rulectl4"]["dacc"], hcb["rulectl4_4b"]["d_cb"], GRAY)]),
              ("9B", [(nm("BaseRule"), h1["9b"]["rule4"]["dacc"], hcb["rule4_9b"]["d_cb"], ORANGE),
                      ("control", h1["9b"]["rulectl4"]["dacc"], hcb["rulectl4_9b"]["d_cb"], GRAY)])]
    n = sum(len(g[1]) for g in groups)
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL / 72, 138 / 72), sharey=True, constrained_layout=True,
                               gridspec_kw={"width_ratios": [1.2, 1]})
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=1 / 72, wspace=0.03)
    ticks, labels = [], []
    for ax, idx in ((a, 1), (b, 2)):
        ax.axvline(0, color=GRAY, lw=0.6, zorder=1)
        y = n
        for gname, rows in groups:
            top = y - 0.5
            for r in rows:
                y -= 1
                m, lo, hi = pct(r[idx])
                ci(ax, m, lo, hi, y, color=r[3], mfc=r[3] if idx == 1 else "white", ms=3.8)
                ax.text(hi + 1.1, y, num(m), fontsize=T, va="center")
                if idx == 1:
                    ticks.append(y)
                    labels.append(r[0])
            if idx == 1:
                ax.text(-0.345, (top + y - 0.5) / 2, gname, transform=ax.get_yaxis_transform(), fontsize=B,
                        fontweight="bold", ha="left", va="center")
            if y > 0:
                ax.plot([-0.345 if idx == 1 else -0.06, 1], [y - 0.5, y - 0.5], transform=ax.get_yaxis_transform(),
                        color=GRAY, lw=0.6, ls=(0, (1, 2)), zorder=0, clip_on=False)
        ax.set_ylim(-0.6, n - 0.4)
        clean(ax, "x")
        bare_y(ax)
        ax.set_xlabel("Δ accuracy from the base (points)")
    a.set_yticks(ticks)
    a.set_yticklabels(labels)
    a.set_xlim(-7, 25.5)
    b.set_xlim(-16.5, 12.5)
    a.set_title("(a) Plain", loc="left", fontsize=B, fontweight="bold")
    b.set_title("(b) Arm and base both forced to answer", loc="left", fontsize=B, fontweight="bold")
    out(fig, "fig_heldout")


# ---------------------------------------------------------------------------------------------------------------------
def fig_rule_null():
    e3 = load("e3_analysis.json")["e3"]
    fig, axs = plt.subplots(1, 3, figsize=(FULL / 72, 116 / 72), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=1 / 72, wspace=0.03)
    for ax, (size, title) in zip(axs, (("2b", "(a) 2B (sampled)"), ("4b", "(b) 4B (greedy)"), ("9b", "(c) 9B (greedy, 4B indices)"))):
        arms = e3[size]["arms"]
        ax.axhline(0, color=GRAY, lw=0.6, zorder=1)
        ax.axvline(0, color=GRAY, lw=0.6, zorder=1)
        for k, v in arms.items():
            if k.startswith("rand"):
                ax.plot(100 * v["dL"][0], 100 * v["dacc"][0], ls="none", marker="o", ms=3.4, mfc=G35, mec="none", zorder=2)
        for k, mk, mec in (("long4", "^", INK), ("rulectl4", "o", GRAY)):
            v = arms[k]
            ax.plot(100 * v["dL"][0], 100 * v["dacc"][0], ls="none", marker=mk, ms=4.8, mfc="white", mec=mec, mew=1.0, zorder=4)
        v = arms["rule4"]
        x, xl, xh = pct(v["dL"]); y, yl, yh = pct(v["dacc"])
        ax.plot([xl, xh], [y, y], color=ORANGE, lw=0.9, zorder=5)
        ax.plot([x, x], [yl, yh], color=ORANGE, lw=0.9, zorder=5)
        ax.plot(x, y, ls="none", marker="o", ms=5.0, mfc=ORANGE, mec="white", mew=0.6, zorder=6)
        ax.set_title(title, loc="left", fontsize=B, fontweight="bold")
        ax.set_xlabel("Δ loop share (points)")
        clean(ax, "both")
    axs[0].set_ylabel("Δ accuracy (points)")
    h = [plt.Line2D([], [], ls="none", marker="o", ms=5.0, mfc=ORANGE, mec="white", label="rule, with 95% CI"),
         plt.Line2D([], [], ls="none", marker="o", ms=3.4, mfc=G35, mec="none", label="19 random sets"),
         plt.Line2D([], [], ls="none", marker="o", ms=4.8, mfc="white", mec=GRAY, mew=1.0, label="matched control"),
         plt.Line2D([], [], ls="none", marker="^", ms=4.8, mfc="white", mec=INK, mew=1.0, label="four longest horizons")]
    fig.legend(handles=h, loc="outside upper center", ncol=4, fontsize=T, columnspacing=1.6, borderaxespad=0.0)
    out(fig, "fig_rule_null")


# ---------------------------------------------------------------------------------------------------------------------
def fig_published():
    e12, e13, e14 = (load(f"e{n}_analysis.json")["arms"] for n in (12, 13, 14))
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL / 72, 180 / 72), constrained_layout=True,
                               gridspec_kw={"height_ratios": [4, 6]})
    fig.get_layout_engine().set(w_pad=1 / 72, h_pad=2 / 72, hspace=0.04)
    rows = [("layer-15 write alone", "L15"), ("layer-19 write alone", "L19"), (nm("n11") + "'s column alone", "only11"),
            ("edit without " + nm("n11"), "no11")]
    for x in (0, 1):
        a.axvline(x, color=GRAY, lw=0.6, zorder=1)
    for i, (name, k) in enumerate(rows):
        y = len(rows) - 1 - i
        ci(a, *e12[k]["share_esc"], y + 0.17, color=INK, ms=3.8)
        ci(a, *e12[k]["share_L"], y - 0.17, color=INK, mfc="white", ms=3.8)
    a.set_yticks(range(len(rows)))
    a.set_yticklabels([r[0] for r in rows][::-1])
    a.set_ylim(-0.6, len(rows) - 0.4)
    a.set_xlim(-0.12, 1.22)
    a.plot([], [], ls="none", marker="o", mfc=INK, mec=INK, label="looped runs that finish")
    a.plot([], [], ls="none", marker="o", mfc="white", mec=INK, mew=0.7, label="loop reduction")
    a.legend(loc="upper center", bbox_to_anchor=(0.36, -0.42), ncol=2, fontsize=T, handletextpad=0.2, columnspacing=1.0)
    a.set_xlabel("share of the full edit's effect")
    a.set_title("(a) Parts of " + nm("Pub-50"), loc="left", fontsize=B, fontweight="bold")
    clean(a, "x"); bare_y(a)

    rows = [("editor's direction × 0.5", [e14["s050"]], INK),
            ("part in marker span, full size", [e14["parN"]], GRAY),
            ("part outside the span, full size", [e14["perpN"]], GRAY),
            ("reversed", [e13["neg"]], GRAY),
            ("random (5 directions)", [e13[f"g{i}"] for i in range(1, 6)], G50),
            ("random × 4 (2 directions)", [e14["g1x4"], e14["g2x4"]], G50)]
    for x in (0, 1):
        b.axvline(x, color=GRAY, lw=0.6, zorder=1)
    for i, (name, arms, col) in enumerate(rows):
        y = len(rows) - 1 - i
        for arm in arms:
            ci(b, *arm["share_esc"], y, color=GRAY if col == G50 else col, mfc=col, ms=3.8)
    b.text(0.99, len(rows) - 0.75, "editor's write = 1", fontsize=T, ha="right", va="center")
    b.set_yticks(range(len(rows)))
    b.set_yticklabels([r[0] for r in rows][::-1])
    b.set_ylim(-0.6, len(rows) - 0.25)
    b.set_xlim(-0.06, 1.06)
    b.set_xlabel("share of the layer-15 write's rise")
    b.set_title("(b) Other writes at the layer-15 site", loc="left", fontsize=B, fontweight="bold")
    clean(b, "x"); bare_y(b)
    out(fig, "fig_published")


# ---------------------------------------------------------------------------------------------------------------------
def fig_specific():
    A = load("hy_analysis.json")["A"]
    fig, a = plt.subplots(figsize=(COL / 72, 122 / 72), constrained_layout=True)
    a.axhline(0, color=GRAY, lw=0.6, zorder=1)
    a.axvline(0, color=GRAY, lw=0.6, zorder=1)
    spec = [("rule4", "GDN heads truncated", ORANGE, ORANGE, (8, -10)), ("gdnabl4", "GDN heads removed", ORANGE, "white", (8, 5)),
            ("attnrule4", "attention heads removed", INK, INK, (8, 4)), ("rulectl4", "GDN controls", GRAY, GRAY, (-4, 9)),
            ("gdnablctl4", None, GRAY, "white", (0, 0))]
    for k, lab, col, mfc, off in spec:
        x, xl, xh = pct(A[k]["dL"]); y, yl, yh = pct(A[k]["dacc"])
        a.plot([xl, xh], [y, y], color=col, lw=0.8, zorder=3)
        a.plot([x, x], [yl, yh], color=col, lw=0.8, zorder=3)
        a.plot(x, y, ls="none", marker="o", ms=4.6, mfc=mfc, mec=col, mew=0.9, zorder=4)
        if lab:
            a.annotate(lab, (x, y), xytext=off, textcoords="offset points", fontsize=T)
    a.set_xlim(-19, 9)
    a.set_ylim(-6, 20)
    a.set_xlabel("Δ loop share (points)")
    a.set_ylabel("Δ accuracy (points)")
    clean(a, "both")
    out(fig, "fig_specific")


# ---------------------------------------------------------------------------------------------------------------------
def fig_method_rule_col():
    c = Canvas(COL, 112)
    x0, y = 4, 30
    cell, gap = 3.6, 0.9
    pitch = cell + gap
    c.strip(x0, y, tokens(26, 0) + tokens(0, 28), cell, gap)
    xo = x0 + 26 * pitch - gap / 2
    c.line([xo, xo], [y - 10, y + 6], color=INK, lw=0.9)
    c.text(xo + 3, y - 13.5, r"loop onset $t^{\ast}$", T)
    c.text(x0, y - 13.5, "base loop sample, teacher-forced", T, color=GRAY)
    xa, xb = x0 + 6 * pitch, x0 + 15 * pitch - gap
    c.box(xa - 1, y - 4.6, xb - xa + 2, 9.2, "none", ec=GRAY, lw=0.8, ls=(0, (2, 1.2)), z=4)
    c.text(x0, y + 12, r"control window $[t^{\ast}{-}1024,\,t^{\ast}{-}512)$", T)
    xa, xb = xo + gap / 2, xo + gap / 2 + 7 * pitch - gap
    c.box(xa - 1, y - 4.6, xb - xa + 2, 9.2, "none", ec=ORANGE, lw=0.9, z=4)
    c.text(COL - 2, y + 12, r"onset window $[t^{\ast},\,t^{\ast}{+}64)$", T, ha="right")
    steps = [("1", "truncate one head", r"($\div 4096$), keep the rest"), ("2", r"$\Delta\log p$ of the next token", "in each window"),
             ("3", r"score = $\Delta_{\rm onset} - \Delta_{\rm control}$", "mean over 16 base loops"),
             ("4", "truncate the four", "most negative heads")]
    w, h = 122, 25
    for i, (n, l1, l2) in enumerate(steps):
        xx = 1 + (i % 2) * (w + 6)
        yy = 56 + (i // 2) * (h + 5)
        c.rbox(xx, yy, w, h, G08)
        c.circle(xx + 8, yy + h / 2, 5.0, fill=ORANGE if i == 3 else INK)
        c.text(xx + 8, yy + h / 2 + 0.2, n, T, ha="center", color="white", fontweight="bold")
        c.text(xx + 16.5, yy + 7.5, l1, T)
        c.text(xx + 16.5, yy + 17.5, l2, T, color=GRAY)
        if i % 2 == 0:
            c.arrow(xx + w + 0.8, yy + h / 2, xx + w + 5.2, yy + h / 2, ms=3.5)
    out(c.fig, "fig_method_rule_col")


if __name__ == "__main__":
    for f in (fig_heldout, fig_rule_null, fig_published, fig_specific, fig_method_rule_col):
        f()
