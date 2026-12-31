"""Render the aggregate TRACE figures from the accompanying CSV tables."""

import argparse
from collections import Counter
import csv
from math import isclose
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, PathPatch
from matplotlib.path import Path as Curve

here = Path(__file__).resolve().parent
out = Path("figures")
MM = 72 / 25.4
fonts = {q.name for q in fontManager.ttflist}
FONT = next(s for s in ["Times New Roman", "Liberation Serif", "STIXGeneral"] if s in fonts)
mpl.rcParams.update(
    {
        "font.family": FONT,
        "font.size": 7.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "stix",
        "axes.unicode_minus": True,
    }
)
ink = "#261F30"
purple = "#644881"
lilac = "#C3BAD9"
tint = "#EFEBF6"
petal = "#E6BACB"
rose = "#A45173"
blush = "#F8E9EF"
jade = "#327566"
slate = "#514D63"
grey = "#BCB3C4"
white = "#FFFFFF"


def rows(name):
    with (here / "cells" / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def export(fig, name):
    for ext, meta in (("pdf", {"CreationDate": None}), ("svg", {"Date": None})):
        fig.savefig(out / (name + "." + ext), facecolor="white", metadata=meta)
    plt.close(fig)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def decision_counts():
    scene = "mum20_month_to_modma"
    arms = {r["arm"]: r for r in rows("factorial.csv") if r["scene"] == scene}
    (paired,) = [
        r
        for r in rows("contrasts.csv")
        if r["scene"] == scene and r["reference"] == "101" and r["metric"] == "acc"
    ]
    old, new = arms["101"], arms["111"]
    for arm in (old, new):
        check(
            int(arm["n"]) == 53
            and int(arm["tp"]) + int(arm["fn"]) == 24
            and int(arm["tn"]) + int(arm["fp"]) == 29,
            "Participants mismatch",
        )
        check(
            isclose((int(arm["tp"]) + int(arm["tn"])) / 53, float(arm["acc"])), "Incorrect accuracy"
        )
    # All original case decisions are correct. The aggregate paired counts then
    # determine each flow uniquely without reconstructing participant order.
    check(
        int(old["fn"]) == 0 and int(new["fn"]) == int(paired["worse"]),
        "An additional case or control transition is possible",
    )
    check(int(new["tn"]) - int(old["tn"]) == int(paired["better"]), "Paired control gains mismatch")
    check(
        int(old["tn"]) + int(new["tp"]) + int(new["fp"]) == int(paired["same"]),
        "Total unchanged mismatch",
    )
    check(
        isclose(float(new["acc"]) - float(old["acc"]), float(paired["full_minus_other"])),
        "Incorrect paired difference",
    )
    return old, new


class Panel:
    def __init__(self, width_mm, height_mm):
        self.w, self.h = width_mm * MM, height_mm * MM
        self.fig = plt.figure(
            figsize=(width_mm / 25.4, height_mm / 25.4), facecolor="white", dpi=600
        )
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, self.w), ylim=(self.h, 0))
        self.ax.set_axis_off()

    def text(self, x, y, s, size=7.6, b=False, c=ink, ha="center"):
        self.ax.text(
            x,
            y,
            s,
            ha=ha,
            va="center",
            fontsize=size,
            color=c,
            fontweight="bold" if b else "normal",
            zorder=8,
        )

    def line(self, x, y, x2, y2, c=grey, lw=0.46, z=2):
        self.ax.plot([x, x2], [y, y2], color=c, lw=lw, solid_capstyle="butt", zorder=z)

    def rect(self, x, y, width, height, c, z=1):
        self.ax.add_patch(Rectangle((x, y), width, height, fc=c, ec="none", lw=0, zorder=z))

    def band(self, x1, x2, y1, y2, height, c):
        dx = (x2 - x1) * 0.44
        v = [
            (x1, y1),
            (x1 + dx, y1),
            (x2 - dx, y2),
            (x2, y2),
            (x2, y2 + height),
            (x2 - dx, y2 + height),
            (x1 + dx, y1 + height),
            (x1, y1 + height),
            (x1, y1),
        ]
        codes = (
            [Curve.MOVETO]
            + [Curve.CURVE4] * 3
            + [Curve.LINETO]
            + [Curve.CURVE4] * 3
            + [Curve.CLOSEPOLY]
        )
        self.ax.add_patch(PathPatch(Curve(v, codes), fc=c, ec="none", lw=0, zorder=1))


def transitions(old, new):
    f = Panel(width_mm=85, height_mm=46.1)
    W = f.w
    for x, row, title in [(54, old, "Source midpoint"), (W - 54, new, "Adjusted midpoint")]:
        f.text(x, 6.35, title, 8.45, True)
        f.text(x - 23, 16.5, f"Acc {100 * float(row['acc']):.2f}%", 7.7, True, purple)
        f.text(x + 23, 16.5, f"AUC {float(row['auc']):.4f}", 7.55)
    f.line(2, 22, W - 2, 22)
    left, right = 56.5, W - 56.5
    unit, gap = 1.28, 4.0
    for name, y, field, total in [("Cases", 35, "tp", 24), ("Controls", 85.5, "tn", 29)]:
        first, second = int(old[field]), int(new[field])
        small, big = sorted((first, second))
        f.text(W / 2, y - 6.5, f"{name} ({total})", 8.2, True)
        # The same thickness represents one participant in both strata.
        for lo, hi, shade, lab in [
            (0, small, tint, f"{small} unchanged"),
            (
                small,
                big,
                petal if second < first else lilac,
                f"{big - small} newly missed" if second < first else f"{big - small} corrected",
            ),
            (big, total, blush, f"{total - big} unchanged"),
        ]:
            if lo == hi:
                continue
            y1 = y + lo * unit + (gap if lo >= first else 0)
            y2 = y + lo * unit + (gap if lo >= second else 0)
            h = (hi - lo) * unit
            f.band(left, right, y1, y2, h, shade)
            if h > 7.5:
                f.text(W / 2, (y1 + y2 + h) / 2, lab, 7.4, lo == small)
        for x, k, s in [(left, first, -1), (right, second, 1)]:
            f.rect(x - 1.5, y, 3, k * unit, purple, 3)
            if k < total:
                f.rect(x - 1.5, y + k * unit + gap, 3, (total - k) * unit, rose, 3)
            a = "right" if s < 0 else "left"
            f.text(
                x + s * 5.8,
                y + k * unit / 2,
                f"{k} " + ("detected" if name == "Cases" else "correct"),
                7.65,
                True,
                purple,
                a,
            )
            if k < total:
                f.text(
                    x + s * 5.8,
                    y + (k + total) * unit / 2 + gap,
                    f"{total - k} " + ("missed" if name == "Cases" else "false positives"),
                    7.05,
                    False,
                    rose,
                    a,
                )
    f.line(2, 72.6, W - 2, 72.6)
    export(f.fig, "boundary")


def simulations():
    data = rows
    fig, axes = plt.subplots(1, 3, figsize=(178 / 25.4, 43 / 25.4))
    fig.subplots_adjust(left=0.016, right=0.976, top=0.82, bottom=0.23, wspace=0.14)
    for i, (ax, title, unit, lim, xt) in enumerate(
        zip(
            axes,
            ["a   Spectrum", "b   Boundary", "c   Joint probability"],
            [
                "Reduction in log-power MAE",
                "Change in BA (percentage points)",
                "Reduction in Brier score (×10$^{-4}$)",
            ],
            [(-0.25, 0.21), (-11, 14), (-2.8, 1.55)],
            [[-0.2, 0, 0.2], [-10, 0, 10], [-2, -1, 0, 1]],
        )
    ):
        if i == 0:
            g = {v["setting"]: v for v in data("gain.csv")}
            key = "mae_gain"
            items = [
                ("Amplitude doubled", g["amplitude_x2"]),
                ("True broadband power ×4", g["true_broadband_x4"]),
                ("True slow power ×2", g["true_low_x2"]),
            ]
            scale = 1
        elif i == 1:
            g = {v["setting"]: v for v in data("boundary.csv") if v["n_control"] == "3"}
            key = "BA_gain"
            items = [
                ("Source offset only", g["source_only"]),
                ("No offset", g["centred"]),
                ("Offset in both cohorts", g["shared"]),
            ]
            scale = 100
        else:
            g = {
                v["dependence"]: v for v in data("joint.csv") if v["repeatability"] == "both_exact"
            }
            key = "dependence_gain"
            items = [
                ("Matched dependence", g["matched"]),
                ("Independent events", g["independent"]),
                ("Reversed dependence", g["reversed"]),
            ]
            scale = 10000
        for side in ["top", "left", "right"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set(linewidth=0.45, color=slate)
        ax.set_xlim(*lim)
        ax.set_xticks(xt)
        ax.set_ylim(-0.4, 3)
        ax.set_yticks([])
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8.5, pad=5, color=ink)
        ax.axvline(0, color=slate, lw=0.6, ls=":", zorder=0)
        for j, (label, rec) in enumerate(items):
            y = 2 - j
            m = float(rec[key]) * scale
            e = float(rec[key + "_mcse"]) * scale
            col = purple if m > 0 else rose
            ax.text(
                lim[0],
                y + 0.28,
                label,
                fontsize=7.55,
                va="bottom",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.1),
            )
            ax.plot([0, m], [y, y], color=col, lw=1.4)
            ax.errorbar(m, y, xerr=1.96 * e, fmt="o", color=col, lw=0.8, capsize=2, markersize=3.7)
        ax.tick_params(length=2, pad=2, labelsize=7.1)
        ax.set_xlabel(unit, labelpad=3, fontsize=7.35)
    export(fig, "mechanisms")


def colours(*cols):
    return LinearSegmentedColormap.from_list("custom", cols)


def chart(mm, h):
    return plt.figure(figsize=(mm / 25.4, h / 25.4))


def draw_maps(fig, gh=False):
    """Use identical interpolation, contours and colour scales in both figures."""
    fw, fh = fig.get_size_inches() * 25.4
    xs = [18.1, 43.6, 72.1] if not gh else [14.4, 42, 71.5]
    groups = [("GH", 26.9)] if gh else [("MODMA", 55.6), ("M20", 28.3)]
    coords = rows("coords.csv")
    xy = np.array([[float(r["x"]), float(r["y"])] for r in coords])
    X, Y = np.meshgrid(np.linspace(-1, 1, 151), np.linspace(-1, 1, 151))
    w = 1 / np.maximum((X[:, :, None] - xy[:, 0]) ** 2 + (Y[:, :, None] - xy[:, 1]) ** 2, 1e-10)
    w = w / w.sum(-1, keepdims=True)
    lookup = {
        (r["dataset"], r["group"], r["channel"]): float(r["AB"]) for r in rows("relative_beta.csv")
    }
    assert len(lookup) == 108
    pala = colours("#FBF6F3", "#DCD6EC", "#B4A5CD", "#8C6FA8", "#654786", "#3E285C")
    palb = LinearSegmentedColormap.from_list(
        "difference",
        [
            (0, jade),
            (1 / 12, "#FFFAF4"),
            (0.31, "#F6DAE0"),
            (0.53, "#DB99B0"),
            (0.78, "#AC5278"),
            (1, "#782547"),
        ],
    )
    for x, label in zip(xs, ["Cases", "Controls", "Case − control"]):
        fig.text(
            x / fw,
            1 - 3.3 / fh,
            label,
            ha="center",
            va="center",
            size=8.25,
            weight="bold",
            color=ink,
        )
    for co, y in groups:
        if not gh:
            fig.text(
                2.75 / fw,
                y / fh,
                co,
                rotation=90,
                ha="center",
                va="center",
                size=8.1,
                weight="bold",
                color=ink,
            )
        for j, (g, x) in enumerate(zip(["MDD", "HC", "MDD-HC"], xs)):
            u = np.array([lookup[co, g, c["channel"]] for c in coords])
            low, high, pal, step = (4, 21, pala, 2) if j < 2 else (-1, 11, palb, 1)
            assert u.min() >= low and u.max() <= high
            z = w @ u
            z[X**2 + Y**2 > 1] = np.nan
            ax = fig.add_axes([(x - 12.6) / fw, (y - 12.6) / fh, 25.2 / fw, 25.2 / fh])
            ax.set_xlim(-1.17, 1.17)
            ax.set_ylim(-1.11, 1.24)
            ax.set_aspect("equal")
            ax.set_axis_off()
            field = ax.contourf(
                X, Y, z, levels=np.linspace(low, high, 51), cmap=pal, antialiased=False
            )
            field.set_edgecolor("face")
            field.set_linewidth(0.22)
            levels = [
                v for v in np.arange(low, high, step) if v > u.min() + 0.01 and v < u.max() - 0.01
            ]
            if levels:
                ax.contour(X, Y, z, levels=levels, colors=[ink], alpha=0.43, linewidths=0.29)
            ax.add_patch(plt.Circle((0, 0), 1, fc="none", ec=ink, lw=0.68))
            ax.plot([-0.148, 0, 0.148], [0.987, 1.175, 0.987], c=ink, lw=0.64)
            for sign in [-1, 1]:
                ax.plot(
                    sign * np.array([0.98, 1.085, 1.092, 1.061, 0.984]),
                    [0.169, 0.14, 0.004, -0.146, -0.189],
                    lw=0.63,
                    c=ink,
                )
            ax.scatter(*xy.T, s=4.9, ec=white, fc="#221D28", lw=0.38, zorder=12)
    divider = 57.9 if not gh else 56.5
    fig.add_artist(
        Line2D(
            [divider / fw] * 2,
            [14.2 / fh, 1 - 6.05 / fh],
            transform=fig.transFigure,
            color=grey,
            lw=0.4,
            ls="--",
        )
    )
    left_edge = 6.9 if not gh else 3.0
    for left, width, pal, lims, ticks, title in [
        (left_edge, 54.1 - left_edge, pala, (4, 21), [4, 8, 12, 16, 21], "Relative beta power (%)"),
        (60.7, 23, palb, (-1, 11), [0, 5, 10], "Difference (pp)"),
    ]:
        ax = fig.add_axes([left / fw, 10.5 / fh, width / fw, 2.15 / fh])
        fig.colorbar(
            mpl.cm.ScalarMappable(norm=Normalize(lims[0], lims[1]), cmap=pal),
            cax=ax,
            orientation="horizontal",
            ticks=ticks,
        )
        ax.tick_params(labelsize=7.3, length=1.5, pad=1.2, width=0.4)
        ax.spines["outline"].set_linewidth(0.35)
        fig.text(
            (left + width / 2) / fw,
            2.45 / fh,
            title,
            ha="center",
            va="bottom",
            fontsize=7.65,
            color=ink,
        )


def maps():
    fig = chart(86, 74)
    draw_maps(fig)
    export(fig, "topography")


def draw_clouds(fig, gh=False):
    fw, fh = fig.get_size_inches() * 25.4
    items = [s for s in rows("summary.csv") if (s["dataset"] == "GH") == gh]
    assert len(items) == (2 if gh else 3)
    labels = []
    for s in items:
        desc = "Cases" if s["diagnosis"] == "MDD" else "Controls"
        prefix = "" if gh else s["dataset"] + "\n"
        labels.append(prefix + desc + " (" + s["n"] + ")")
    n_groups = len(items)
    left = 108.1 if gh else 19.9
    ax = fig.add_axes([left / fw, 12.1 / fh, (fw - left - 1.62) / fw, (fh - 13.1) / fh])
    ax.set(xlim=(-2.12, 2.55), ylim=(-0.53, n_groups - 0.41))
    for k in ["top", "left", "right"]:
        ax.spines[k].set_visible(False)
    ax.spines["bottom"].set(color=slate, linewidth=0.43)
    ax.axvline(0, color=ink, ls=(0, (3, 3)), lw=0.69, zorder=0)
    ax.set_yticks(list(range(n_groups))[::-1], labels)
    ax.tick_params(axis="y", length=0, pad=6, labelsize=7.95, colors=ink)
    ax.tick_params(axis="x", length=2, pad=2, labelsize=7.45, colors=ink)
    ax.set_xticks(np.arange(-2, 2.51, 0.5))
    ax.set_xlabel("Contribution of beta power to the TRACE score", size=7.75, labelpad=3)
    ax.set_axisbelow(True)
    for y in range(n_groups - 1):
        ax.axhline(y + 0.53, color="#DDD6E2", lw=0.38)
    top = max(float(r["density"]) for r in rows("density.csv"))
    colours = {"MDD": (purple, "#DACEEA"), "HC": (jade, "#C4E0D4")}
    for j, s in enumerate(items):
        v = n_groups - 1 - j
        fc, shade = colours[s["diagnosis"]]
        match = lambda r: r["dataset"] == s["dataset"] and r["diagnosis"] == s["diagnosis"]
        data = [r for r in rows("density.csv") if match(r)]
        x = np.array([float(r["x"]) for r in data])
        d = np.array([float(r["density"]) for r in data])
        y = v + 0.109
        h = 0.373 * d / top
        ax.fill_between(x, y, y + h, facecolor=shade, edgecolor="none")
        ax.plot(x, y + h, color=fc, lw=0.87)
        lo, q1, q2, q3, hi = map(
            float, [s[k] for k in ["whisker_low", "q25", "median", "q75", "whisker_high"]]
        )
        ax.plot([lo, hi], [v, v], lw=0.72, c=fc)
        ax.vlines([lo, hi], v - 0.045, v + 0.045, colors=fc, lw=0.7)
        ax.add_patch(Rectangle((q1, v - 0.065), q3 - q1, 0.13, fc="white", ec=fc, lw=0.8, zorder=3))
        ax.plot([q2, q2], [v - 0.063, v + 0.063], lw=1.45, c=fc, zorder=4)
        n = 0
        for r in rows("bins.csv"):
            if match(r):
                m = int(r["count"])
                n += m
                ax.scatter(
                    [float(r["centre"])] * m,
                    v - 0.151 - 0.089 * np.arange(m),
                    s=12.2,
                    fc=fc,
                    ec="white",
                    lw=0.33,
                )
        assert n == int(s["n"])


def clouds():
    fig = plt.figure(figsize=(86 / 25.4, 74 / 25.4))
    draw_clouds(fig)
    export(fig, "rain")


def gh_panel():
    fig = chart(174, 46)
    draw_maps(fig, gh=True)
    draw_clouds(fig, gh=True)
    fig.add_artist(
        Line2D([0.5, 0.5], [0.035, 0.965], transform=fig.transFigure, color=grey, lw=0.48)
    )
    export(fig, "gh_panel")


SCENES = [
    ("mum20_to_modma", "MODMA", 53, 24),
    ("mum20_month_to_modma", "MODMA*", 53, 24),
    ("modma_to_mum20", "M20", 29, 25),
    ("modma_to_mum22", "M22", 23, 1),
    ("modma_to_gh", "Gülhane", 47, 22),
]


def attribution_gaps():
    gaps = {
        (r["scene"], r["method"], r["reference"], r["metric"]): r
        for r in rows("attribution/differences.csv")
    }
    fig = plt.figure(figsize=(86 / 25.4, 59 / 25.4))
    for j, (metric, title, xlim, xticks) in enumerate(
        [
            ("R", "Sign recurrence", (-2.12, 3.12), [-2, -1, 0, 1, 2, 3]),
            ("H", "Class-aligned recurrence", (-6.55, 6.85), [-6, -3, 0, 3, 6]),
        ]
    ):
        ax = fig.add_axes([0.226 + 0.404 * j, 0.205, 0.347, 0.556])
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.5, 4.5)
        ax.set_xticks(xticks)
        ax.set_yticks(range(4, -1, -1), [name for _, name, _, _ in SCENES] if not j else [""] * 5)
        ax.tick_params(axis="y", length=0, pad=5, labelsize=7.75)
        ax.tick_params(axis="x", length=2, pad=2, labelsize=7.25)
        for key in ["left", "right", "top"]:
            ax.spines[key].set_visible(False)
        ax.spines["bottom"].set(linewidth=0.45, color=slate)
        ax.set_title(title, fontsize=7.55, weight="bold", color=ink, pad=4.3)
        for y in [0.5, 1.5, 2.5, 3.5]:
            ax.axhline(y, color="#DED9E4", lw=0.45)
        ax.axvline(0, color=slate, lw=0.67, ls=(0, (2.5, 1.7)))
        for i, (scene, name, n, cases) in enumerate(SCENES):
            for m, y, col, mark in [
                ("SHAP", 4 - i + 0.165, purple, "o"),
                ("IG", 4 - i - 0.165, rose, "s"),
            ]:
                r = gaps[scene, "TRACE", m, metric]
                d = 100 * float(r["difference"])
                assert xlim[0] < d < xlim[1]
                if r["low"]:
                    lo = 100 * float(r["low"])
                    hi = 100 * float(r["high"])
                    assert xlim[0] < lo <= d <= hi < xlim[1]
                    ax.errorbar(
                        d,
                        y,
                        xerr=[[d - lo], [hi - d]],
                        fmt=mark,
                        color=col,
                        lw=0.95,
                        capsize=1.8,
                        capthick=0.78,
                        markersize=3.4,
                    )
                else:
                    ax.plot(d, y, marker=mark, color=col, markersize=3.4)
    fig.legend(
        handles=[
            Line2D([], [], marker=marker, color=col, label=title, lw=1.0, markersize=3.5)
            for title, col, marker in [("TRACE − SHAP", purple, "o"), ("TRACE − IG", rose, "s")]
        ],
        bbox_to_anchor=(0.51, 1),
        loc="upper center",
        ncol=2,
        fontsize=7.65,
        frameon=False,
        handlelength=1.58,
        handletextpad=0.45,
        columnspacing=2,
        borderaxespad=0,
    )
    fig.text(
        0.603,
        0.028,
        "Paired difference (percentage points)",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=ink,
    )
    export(fig, "attribution_gaps")


def identity():
    fig = chart(86, 54)
    ax = fig.add_axes([0.34, 0.204, 0.631, 0.704])
    ax.set_xlim(-0.01, 0.723)
    ax.set_ylim(-0.5, 2.5)
    ax.set_xticks(np.arange(0, 0.71, 0.1))
    ax.set_yticks(
        [2, 1, 0], ["MODMA cases\n24 people", "MODMA controls\n29 people", "M20 cases\n25 people"]
    )
    ax.tick_params(axis="y", length=0, pad=6, labelsize=7.6)
    ax.tick_params(axis="x", length=2, pad=2, labelsize=7)
    for key in ["left", "right", "top"]:
        ax.spines[key].set_visible(False)
    ax.spines["bottom"].set(linewidth=0.45, color=slate)
    ax.set_xlabel("Within-person minus between-person similarity", fontsize=7.2)
    ax.grid(axis="x", color="#EEE9EF", lw=0.5)
    ax.set_axisbelow(True)
    for v in [0.5, 1.5]:
        ax.axhline(v, color="#D6D0DD", lw=0.5)
    for i, (key, name, col, marker) in enumerate(
        [
            ("signed69", "All terms", purple, "o"),
            ("without_power67", "Power terms omitted", rose, "s"),
            ("measured_shape672", "Spectral shape", jade, "^"),
        ]
    ):
        for j, pair in enumerate([("MODMA", "MDD"), ("MODMA", "HC"), ("M20", "MDD")]):
            (r,) = [
                a
                for a in rows("identity.csv")
                if (a["dataset"], a["diagnosis"]) == pair and a["profile"] == key
            ]
            low, m, high = map(float, [r["low"], r["delta"], r["high"]])
            ax.errorbar(
                m,
                2 - j + (1 - i) * 0.225,
                xerr=[[m - low], [high - m]],
                fmt=marker,
                color=col,
                lw=1.05,
                capsize=1.8,
                markersize=3.4,
                label=name if j == 0 else None,
            )
    fig.legend(
        ncol=3,
        bbox_to_anchor=(0.5, 1.000),
        loc="upper center",
        fontsize=7.2,
        frameon=False,
        handlelength=1.05,
        handletextpad=0.4,
        columnspacing=1.1,
        borderaxespad=0,
    )
    export(fig, "identity")


def decisions_all():
    groups = [
        ("mum20_to_modma", "MODMA", 29, 24),
        ("modma_to_mum20", "Mumtaz M20", 4, 27),
        ("modma_to_mum22", "Mumtaz M22", 22, 1),
        ("modma_to_gh", "Gülhane", 25, 22),
    ]
    fig = plt.figure(figsize=(178 / 25.4, 108 / 25.4))
    ink = "#282433"
    purple = "#624879"
    lilac = "#AE9ABE"
    rose = "#A43C61"
    for j, (source, title, n, m) in enumerate(groups):
        if j < 3:
            r = [a for a in rows("classification.csv") if a["scenario"] == source]
        else:
            r = rows("comparedata.csv") + rows("gh_neural.csv")
        check(len(r) == len({a["model"] for a in r}) == 24, "Expected 24 models per setting")
        assert all(int(a["fp"]) + int(a["tn"]) == n and int(a["tp"]) + int(a["fn"]) == m for a in r)
        pts = Counter((int(a["fp"]), int(a["tp"])) for a in r if a["model"] != "hull")
        (star,) = [(int(a["fp"]), int(a["tp"])) for a in r if a["model"] == "hull"]
        ax = fig.add_axes([0.097 + (j % 2) * 0.48, 0.551 - (j // 2) * 0.424, 0.385, 0.301])
        ax.set_title(
            "abcd"[j] + "    " + title, loc="left", weight="bold", fontsize=10.8, pad=5, color=ink
        )
        ax.set_title(
            f"{m} case" + ("" if m == 1 else "s") + f", {n} controls",
            loc="right",
            fontsize=9,
            pad=5,
            color=ink,
        )
        ax.set(xlim=(-n * 0.05, n * 1.05), ylim=(-m * 0.096, m * 1.096))

        def marks(n):
            if n <= 4:
                return list(range(n + 1))
            return [k for k in range(0, n - 2, 5)] + [n]

        ax.set_xticks(marks(n))
        ax.set_yticks(marks(m))
        ax.tick_params(length=2, pad=3, color=ink, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(lw=0.4, c="#E8E2EB")
        for key, s in ax.spines.items():
            if key in ["top", "right"]:
                s.set_visible(False)
            else:
                s.set_linewidth(0.6)
                s.set_color(ink)
        ax.plot([0, n], [0, m], color="#888293", lw=0.85, ls=(0, (4, 3)), zorder=1)
        for (x, y), count in pts.items():
            ax.scatter(x, y, s=count * 15, fc=lilac, edgecolor=purple, lw=0.72, zorder=2)
        if star in pts:
            ax.annotate(
                f"{pts[star]} matches" if pts[star] > 1 else "1 match",
                xy=star,
                xytext=(star[0] - 2.5, star[1] + 5),
                ha="center",
                va="bottom",
                color=rose,
                fontsize=9.2,
                arrowprops=dict(arrowstyle="-", color=rose, lw=0.85, shrinkA=2, shrinkB=5),
            )
        ax.scatter(*star, s=130, marker="*", fc=rose, ec="white", lw=0.6, zorder=5)
        if j % 2 == 0:
            ax.set_ylabel("Cases detected", fontsize=9.6, color=ink)
        if j > 1:
            ax.set_xlabel("Controls classified as cases", fontsize=9.6, labelpad=3, color=ink)
    for k in [1, 3, 5]:
        ax.scatter(
            [],
            [],
            s=k * 15,
            fc=lilac,
            ec=purple,
            lw=0.72,
            label=str(k) + " comparator" + ("s" if k > 1 else ""),
        )
    ax.scatter([], [], s=130, marker="*", fc=rose, ec="white", lw=0.5, label="TRACE")
    ax.plot([], [], lw=0.85, ls=(0, (4, 3)), color="#888293", label="BA of 50%")
    fig.legend(
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.012),
        frameon=False,
        fontsize=9.3,
        columnspacing=1.38,
        handlelength=1.45,
        handletextpad=0.5,
    )
    export(fig, "decisions_all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for PDF and editable SVG plots")
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    transitions(*decision_counts())
    simulations()
    maps()
    clouds()
    attribution_gaps()
    identity()
    gh_panel()
    decisions_all()
