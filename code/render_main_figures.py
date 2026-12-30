#!/usr/bin/env python3
"""Render Figures 1 and 2 to vector SVG/PDF from the supplied source data.

Numerical labels are derived from the stored raw values. Output is written to
a new directory and existing files are not overwritten.
"""
from __future__ import annotations

import argparse
import json
import os
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import mpmath as mp
from matplotlib.colors import Normalize, to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter

from figure_style import (
    COL_ALPHA,
    COL_ALPHA_TEXT,
    COL_BETA,
    COL_BETA_TEXT,
    COL_COMMON,
    COL_GRID,
    COL_MUTED,
    COL_NEG,
    COL_POS,
    COL_TM,
    COL_TP,
    COL_WINDOWS,
    COL_ZERO,
    LAYOUT_COLOR,
    LAYOUT_MARKER,
    LAYOUT_TEX,
    SIGN_TEX,
    configure,
    despine,
    signed_cmap,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/figure_data.json"
DEFAULT_OUTDIR = ROOT / "reproduced_figures"
os.environ.setdefault("SOURCE_DATE_EPOCH", "1798588800")
TWOMOV_REFERENCE_IDS = {
    "F2-TWOMOV-alpha": "0.06335550611889484",
    "F2-TWOMOV-beta": "0.06335551648006624",
    "F2-TWOMOV-diff": "-1.0361171393080681e-08",
}
# High-precision reference values for the two-moving joint affinities.
TWOMOV_HP_REFERENCE = {
    "F2-TWOMOV-alpha": "0.063355506118894989846393683217818252637312230679161596610163920215522916350043054",
    "F2-TWOMOV-beta": "0.063355516480066391992240611112620723119990465257271696757963918971586238365543952",
    "F2-TWOMOV-diff": "-0.000000010361171402145846927894802470482678234578110100147799998756063322015500898346531",
}


def _dec(raw: str) -> Decimal:
    return Decimal(str(raw))


def fmt_lead(raw: str, digits: int = 6) -> str:
    """Format a raw sub-unit value with fixed decimals and no leading zero."""
    q = Decimal(1).scaleb(-digits)
    return format(_dec(raw).quantize(q, rounding=ROUND_HALF_EVEN), "f")[1:]


def fmt_fixed(raw: str, digits: int) -> str:
    q = Decimal(1).scaleb(-digits)
    return format(_dec(raw).quantize(q, rounding=ROUND_HALF_EVEN), "f")


def diff_coefficient(raw: str) -> str:
    """Return the sign and 9-significant-digit coefficient relative to 1e-8."""
    x = _dec(raw) / Decimal("1e-8")
    s = format(x.quantize(Decimal("0.00000001"), rounding=ROUND_HALF_EVEN), "f")
    return s


def wave_marker(ax, x, y, color, layout, scale=25, filled=True, zorder=5, transform=None):
    kw = dict(
        s=scale,
        marker=LAYOUT_MARKER[layout],
        linewidths=0.7,
        zorder=zorder,
    )
    if transform is not None:
        kw["transform"] = transform
    if filled:
        kw.update(facecolor=color, edgecolor="white")
    else:
        kw.update(facecolor="white", edgecolor=color)
    ax.scatter([x], [y], **kw)


def arrow(ax, x0, y0, x1, y1, color=COL_MUTED, lw=0.8, style="-|>"):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle=style,
            mutation_scale=8,
            color=color,
            linewidth=lw,
            shrinkA=0,
            shrinkB=0,
            transform=ax.transAxes,
        )
    )


def axis_period_label(ax, x, y, text, color=COL_COMMON, size=6.8, **kw):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=size, color=color, **kw)


def draw_schematic(ax, d):
    """Panel a: shared optical train, four disjoint windows and complementary routing."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.plot([0.515, 0.515], [0.015, 0.97], color="#D5DAE1", lw=0.6)

    # ----- optical train (left half): schematic only, no fabricated device detail -----
    arrow(ax, 0.012, 0.60, 0.066, 0.60)
    # Keep the incident-light label in the empty left margin above the arrow;
    # two short lines end well before the grating begins at x=0.075.
    axis_period_label(ax, 0.038, 0.684, "incident\nlight", ha="center", va="bottom", size=6.2, linespacing=1.06)
    # grating with alternating dielectric stripes
    gx0, gx1, gy0, gy1 = 0.075, 0.137, 0.37, 0.80
    nstrip = 8
    for k in range(nstrip):
        ax.add_patch(
            Rectangle(
                (gx0 + (gx1 - gx0) * k / nstrip, gy0),
                (gx1 - gx0) / nstrip,
                gy1 - gy0,
                transform=ax.transAxes,
                facecolor="#CCD6E0" if k % 2 == 0 else "#F7F9FB",
                edgecolor="#7B8794",
                lw=0.35,
                zorder=2,
            )
        )
    ax.add_patch(Rectangle((gx0, gy0), gx1 - gx0, gy1 - gy0, transform=ax.transAxes, fill=False, edgecolor="#4B5563", lw=0.65))
    axis_period_label(ax, (gx0 + gx1) / 2, 0.96, "phase grating", ha="center", size=7.0, weight="bold")
    axis_period_label(ax, (gx0 + gx1) / 2, 0.27, "depth $1/2$\nperiod 16 px", ha="center", va="top", size=6.3, color=COL_MUTED, linespacing=1.12)
    arrow(ax, 0.145, 0.60, 0.206, 0.60)

    # Q pupil with three orders; 0-order has additional phase
    qx0, qx1, qy0, qy1 = 0.212, 0.397, 0.31, 0.84
    ax.add_patch(
        FancyBboxPatch(
            (qx0, qy0),
            qx1 - qx0,
            qy1 - qy0,
            boxstyle="round,pad=0.006,rounding_size=0.02",
            transform=ax.transAxes,
            facecolor="#FBFCFD",
            edgecolor="#6B7785",
            lw=0.65,
            zorder=1,
        )
    )
    axis_period_label(ax, (qx0 + qx1) / 2, 0.895, "Q pupil", ha="center", size=7.0, weight="bold")
    spots_x = [0.253, 0.3045, 0.356]
    labels = [r"$-1$", r"$0$", r"$+1$"]
    for i, (xx, lab) in enumerate(zip(spots_x, labels)):
        if i == 1:
            ax.scatter([xx], [0.60], transform=ax.transAxes, s=34, facecolor="white", edgecolor=COL_COMMON, linewidth=0.9, zorder=4)
            ax.scatter([xx], [0.60], transform=ax.transAxes, s=6, facecolor=COL_COMMON, edgecolor="none", zorder=5)
        else:
            ax.scatter([xx], [0.60], transform=ax.transAxes, s=32, facecolor="#7F8C9A", edgecolor="#4B5563", linewidth=0.5, zorder=4)
        axis_period_label(ax, xx, 0.68, lab, ha="center", size=6.8, weight="bold")
    axis_period_label(ax, (qx0 + qx1) / 2, 0.39, r"$0$ order: $\pi/2+\varepsilon$", ha="center", size=6.5, color=COL_COMMON)
    arrow(ax, 0.405, 0.60, 0.447, 0.60)

    # Integrating pixel row
    px0, px1 = 0.454, 0.515
    py0, py1 = 0.48, 0.72
    ncell = 6
    for idx in range(ncell):
        ax.add_patch(
            Rectangle(
                (px0 + (px1 - px0) * idx / ncell, py0),
                (px1 - px0) / ncell,
                py1 - py0,
                transform=ax.transAxes,
                facecolor="#DDE5EC" if idx % 2 == 0 else "#F4F6F8",
                edgecolor="#65717D",
                lw=0.4,
                zorder=2,
            )
        )
    ax.plot([px0, px1], [py0 - 0.055, py0 - 0.055], color="#6B7785", lw=0.5, transform=ax.transAxes, clip_on=False)
    axis_period_label(ax, (px0 + px1) / 2, 0.79, "pixel integration", ha="center", size=6.6, weight="bold")
    axis_period_label(ax, (px0 + px1) / 2, 0.34, "period 16 px\n20 µm pitch", ha="center", va="top", size=6.2, color=COL_MUTED, linespacing=1.1)
    axis_period_label(ax, 0.018, 0.025, "optical schematic, not to scale", size=6.0, color="#7B8794")

    # ----- shared timeline and routing (right half) -----
    axis_period_label(ax, 0.545, 0.948, "one batch: truth → public $S$ once → route (time: periods)", size=6.8, color=COL_COMMON, weight="bold")
    axis_period_label(ax, 0.545, 0.892, r"observed: public $S$ and counts $(N_{pb})_{16\times2}$", size=6.35, color=COL_MUTED)
    # timeline coordinate map [0,4.25] -> [0.565,0.974]
    x0, x1 = 0.565, 0.985
    total = 4.25
    xm = lambda t: x0 + (x1 - x0) * (t / total)
    ty0, ty1 = 0.70, 0.815
    for w in d["windows"]:
        i = w["index"]
        ax.add_patch(
            Rectangle(
                (xm(w["start"]), ty0),
                xm(w["end"]) - xm(w["start"]),
                ty1 - ty0,
                transform=ax.transAxes,
                facecolor=COL_WINDOWS[i],
                edgecolor="#4E6171",
                lw=0.65,
                zorder=3,
            )
        )
        axis_period_label(ax, xm((w["start"] + w["end"]) / 2), (ty0 + ty1) / 2, f"w{i}", ha="center", va="center", size=6.9, weight="bold")
    # time axis and ticks
    yaxis = 0.665
    ax.plot([x0, x1], [yaxis, yaxis], color="#6B7785", lw=0.55, transform=ax.transAxes, clip_on=False)
    for t, lab in [(0, "0"), (1, "1"), (2, "2"), (3, "3"), (4.25, "4.25")]:
        ax.plot([xm(t), xm(t)], [yaxis - 0.012, yaxis + 0.013], color="#6B7785", lw=0.55, transform=ax.transAxes, clip_on=False)
        axis_period_label(ax, xm(t), yaxis - 0.035, lab, ha="center", va="top", size=6.25, color=COL_MUTED)
    for w in d["windows"]:
        txt = f"[{w['start_text']}, {w['end_text']})"
        # Extra lower margin between time ticks and window intervals.
        axis_period_label(ax, xm((w["start"] + w["end"]) / 2), 0.485, txt, ha="center", va="center", size=6.05, color="#4B5563")
    ax.plot([0.545, 0.985], [0.430, 0.430], color="#E0E5EA", lw=0.5, transform=ax.transAxes)
    axis_period_label(ax, 0.545, 0.385, "single-photon routing: one destination; two bins per pixel", size=6.3, color=COL_MUTED, weight="bold")
    axis_period_label(ax, 0.546, 0.315, r"$\tau=+1$:", size=7.0, color=COL_COMMON, weight="bold")
    axis_period_label(ax, 0.635, 0.315, r"bin 1 $=w_0+w_1$", size=6.75)
    axis_period_label(ax, 0.802, 0.315, r"bin 2 $=w_2+w_3$", size=6.75)
    axis_period_label(ax, 0.546, 0.235, r"$\tau=-1$:", size=7.0, color=COL_COMMON, weight="bold")
    axis_period_label(ax, 0.635, 0.235, r"bin 1 $=w_1+w_2$", size=6.75)
    axis_period_label(ax, 0.802, 0.235, r"bin 2 $=w_3+w_0$", size=6.75)
    ax.plot([0.545, 0.985], [0.175, 0.175], color="#E0E5EA", lw=0.5, transform=ax.transAxes)
    axis_period_label(ax, 0.546, 0.108, r"$\mathrm{A}$: $\tau_p=S$ for all $p$", size=7.0, color=COL_ALPHA_TEXT, weight="bold")
    wave_marker(ax, 0.540, 0.108, COL_ALPHA, "alpha", scale=24)
    axis_period_label(ax, 0.546, 0.028, r"$\mathrm{B}$: $\tau_p=(-1)^p S$", size=7.0, color=COL_BETA_TEXT, weight="bold")
    wave_marker(ax, 0.540, 0.028, COL_BETA, "beta", scale=22)
    # The single-photon rule is not a rule about aggregate counts: distinct
    # buckets can be positive together.  Conditional on the public sign and
    # parameters the bucket counts are independent Poisson variables.
    axis_period_label(ax, 0.985, 0.097, r"given $S$: independent Poisson counts", ha="right", size=6.0, color=COL_MUTED)
    axis_period_label(ax, 0.985, 0.027, "counts may both be positive", ha="right", size=6.0, color=COL_MUTED)


def draw_fig1_b(data, ax):
    rows = sorted(data["fig1"]["baseline"], key=lambda r: r["p"])
    p = np.array([r["p"] for r in rows])
    y = np.array([r["display_value"] for r in rows])
    nodes = np.array([r["is_spatial_node"] for r in rows])
    ax.plot(p, y, color=COL_COMMON, lw=0.9, zorder=2)
    ax.scatter(p[~nodes], y[~nodes], s=19, facecolor=COL_COMMON, edgecolor="white", linewidth=0.45, zorder=3)
    ax.scatter(p[nodes], y[nodes], s=37, facecolor="white", edgecolor=COL_COMMON, linewidth=1.0, marker="o", zorder=4)
    ax.axhline(0, color="#AAB2BD", lw=0.5)
    ax.set_xlim(-0.7, 15.7)
    ax.set_ylim(0, 2.45)
    ax.set_xticks([0, 4, 8, 12, 15])
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xlabel("pixel index $p$")
    # Keep the rotated axis title short so it cannot collide with the panel letter.
    ax.set_ylabel(r"Optical factor $X_1(kp)$")
    ax.set_title("Static baseline at $c=1$, $\\psi=0$, $x=0$", loc="left", pad=4)
    ax.grid(axis="y", color=COL_GRID, lw=0.45, alpha=0.75)
    ax.grid(axis="x", color=COL_GRID, lw=0.35, alpha=0.38)
    despine(ax)
    ax.annotate(
        "spatial nodes $p=0,8$\n$\\sin(kp)=0$, yet $X_1>0$",
        xy=(8.0, 0.225),
        xytext=(0.44, 0.86),
        textcoords="axes fraction",
        fontsize=6.15,
        color=COL_MUTED,
        va="center",
        linespacing=1.12,
        arrowprops=dict(arrowstyle="-|>", color=COL_MUTED, lw=0.5, mutation_scale=6.5, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )


def draw_fig1_c(data, ax):
    rows = data["fig1"]["temporal"]
    phi = np.array([r["phi_rad"] for r in rows])
    tp = np.array([r["Tplus"] for r in rows])
    tm = np.array([r["Tminus"] for r in rows])
    ax.axhline(0, color="#AAB2BD", lw=0.55, zorder=1)
    for xv in (np.pi / 4, 3 * np.pi / 4):
        ax.axvline(xv, color="#D7DDE4", lw=0.7, ls=(0, (2, 2)), zorder=1)
    ax.plot(phi, tp, color=COL_TP, lw=1.25, ls="-", zorder=3)
    ax.plot(phi, tm, color=COL_TM, lw=1.25, ls=(0, (4.2, 2.0)), zorder=3)
    ax.scatter([np.pi / 4], [0], s=34, facecolor="white", edgecolor=COL_TM, linewidth=1.1, zorder=5)
    ax.scatter([3 * np.pi / 4], [0], s=34, facecolor="white", edgecolor=COL_TP, linewidth=1.1, zorder=5)
    ax.set_xlim(0, np.pi)
    ax.set_ylim(-1.06, 1.36)
    ax.set_xticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    ax.set_xticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel(r"phase $\phi$ (rad)")
    ax.set_ylabel(r"$T_{1,\tau}(\phi)$")
    ax.set_title("Temporal response: sign-selective zeros", loc="left", pad=4)
    despine(ax)
    # Direct labels with line-style/colour redundancy.
    ax.text(np.pi * 0.985, -0.82, r"$T_{1,+}$", ha="right", va="center", color=COL_TP, fontsize=7.2, weight="bold")
    ax.text(np.pi * 0.985, 0.90, r"$T_{1,-}$", ha="right", va="center", color=COL_TM, fontsize=7.2, weight="bold")
    ax.annotate(r"$T_{1,-}=0$ at $\pi/4$", xy=(np.pi / 4, 0.015), xytext=(0.06, 1.08), textcoords="data", fontsize=6.2, color=COL_TM, ha="left", arrowprops=dict(arrowstyle="-", color=COL_TM, lw=0.5, connectionstyle="arc3,rad=0.08"))
    ax.annotate(r"$T_{1,+}=0$ at $3\pi/4$", xy=(3 * np.pi / 4, 0.015), xytext=(1.73, 1.08), textcoords="data", fontsize=6.2, color=COL_TP, ha="left", arrowprops=dict(arrowstyle="-", color=COL_TP, lw=0.5, connectionstyle="arc3,rad=-0.08"))


def draw_fig1_d(data, ax_plus, ax_minus, cax, fig):
    rows = data["fig1"]["bucket"]
    layouts = ["alpha", "beta"]
    phis = ["pi/4", "3pi/4"]
    labels = [
        r"$\mathrm{A},\ \pi/4$",
        r"$\mathrm{B},\ \pi/4$",
        r"$\mathrm{A},\ 3\pi/4$",
        r"$\mathrm{B},\ 3\pi/4$",
    ]
    cmap = signed_cmap()
    norm = Normalize(vmin=-0.38, vmax=0.38)
    for S, ax in [(1, ax_plus), (-1, ax_minus)]:
        arr = np.zeros((4, 16))
        zero = np.zeros((4, 16), dtype=bool)
        for r in rows:
            if r["S"] != S:
                continue
            ri = phis.index(r["phi_tag"]) * 2 + layouts.index(r["layout"])
            arr[ri, r["p"]] = r["display_value"]
            zero[ri, r["p"]] = bool(r["is_analytic_zero"])
        # Draw every cell as a filled vector rectangle: no embedded raster image in SVG/PDF.
        for ri in range(4):
            for p in range(16):
                val = arr[ri, p]
                fc = cmap(norm(val))
                ax.add_patch(
                    Rectangle(
                        (p - 0.5, ri),
                        1.0,
                        1.0,
                        facecolor=fc,
                        edgecolor="none",
                        linewidth=0.0,
                        zorder=1,
                    )
                )
                # Redundant sign glyph keeps the sign readable in grayscale/CVD;
                # exact zeros use the open-circle mask below instead.
                if (not zero[ri, p]) and val != 0:
                    rgb = to_rgb(fc)[:3]
                    lin = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
                    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
                    glyph_color = "white" if (1.05 / (lum + 0.05)) >= ((lum + 0.05) / 0.05) else "#111827"
                    ax.text(
                        p, ri + 0.5, "+" if val > 0 else "−",
                        ha="center", va="center", fontsize=6.0, fontweight="bold",
                        color=glyph_color, zorder=3,
                    )
        ax.set_yticks([0.5, 1.5, 2.5, 3.5])
        ax.set_yticklabels(labels, fontsize=6.6)
        ax.set_xticks(range(16))
        ax.set_xticklabels([str(i) for i in range(16)], fontsize=6.1)
        ax.tick_params(axis="both", length=2.2, width=0.45, pad=1.5)
        ax.set_xlabel("pixel index $p$", fontsize=7.2, labelpad=2.0)
        ax.set_title(("$S=+1$" if S == 1 else "$S=-1$"), loc="center", fontsize=8.0, pad=3)
        ax.set_xlim(-0.5, 15.5)
        ax.set_ylim(4.0, 0.0)
        # Exact analytic zeros get a redundant open marker.
        yy, xx = np.where(zero)
        ax.scatter(xx, yy + 0.5, s=8.5, facecolor="white", edgecolor="#343A40", linewidth=0.45, zorder=5)
        for spine in ax.spines.values():
            spine.set_linewidth(0.45)
            spine.set_color("#7B8794")
    # Vector-only colour scale: 257 narrow rectangles, no AxesImage.
    cax.set_xlim(-0.38, 0.38)
    cax.set_ylim(0.0, 1.0)
    ncell = 257
    for i in range(ncell):
        lo = -0.38 + 0.76 * i / ncell
        hi = -0.38 + 0.76 * (i + 1) / ncell
        cax.add_patch(Rectangle((lo, 0.0), hi - lo, 1.0, facecolor=cmap(norm((lo + hi) / 2)), edgecolor="none", linewidth=0.0))
    cax.set_yticks([])
    cax.set_xticks([-0.36, -0.18, 0.0, 0.18, 0.36])
    cax.set_xticklabels([r"$-0.36$", r"$-0.18$", r"$0$", r"$0.18$", r"$0.36$"])
    cax.tick_params(labelsize=6.4, length=2.1, width=0.45, pad=1.5)
    for spine in cax.spines.values():
        spine.set_linewidth(0.45)
        spine.set_color("#46515C")
    cax.set_xlabel(r"$D_p^{\mathrm{plot}}=16(m_{p1}-m_{p2})$  (unit incident; open circles: exact zero)", fontsize=6.8, labelpad=2.0)
    # fig-level text for the panel purpose and d label/title
    fig.text(0.022, 0.399, "d", fontsize=9.2, fontweight="bold", ha="left", va="top")
    fig.text(0.043, 0.399, r"Signed bucket contrast $D_p^{\mathrm{plot}}=16(m_{p1}-m_{p2})$ at $c_1=1$, $\psi_1=0$, $x=q$ (unit incident; rows: layout, phase; symmetric scale)", fontsize=7.0, fontweight="bold", ha="left", va="top", color="#20262E")


def save_vector(fig, stem, title, outdir: Path):
    if not os.environ.get("SOURCE_DATE_EPOCH", "").isdigit():
        raise SystemExit("SOURCE_DATE_EPOCH must be a nonnegative integer for reproducible figure/PDF metadata")
    outdir.mkdir(parents=True, exist_ok=True)
    svg = outdir / (stem + ".svg")
    pdf = outdir / (stem + ".pdf")
    for target in (svg, pdf):
        if target.exists():
            raise SystemExit(f"refusing to overwrite existing figure: {target}")
    svg_md = {
        "Title": title,
        "Creator": f"Matplotlib {plt.matplotlib.__version__}",
    }
    pdf_md = {
        "Title": title,
        "Subject": "Scientific figure generated from supplied source data",
        "Creator": f"Matplotlib {plt.matplotlib.__version__}",
    }
    fig.savefig(svg, format="svg", metadata=svg_md, facecolor="white")
    fig.savefig(pdf, format="pdf", metadata=pdf_md, facecolor="white")
    svg.write_bytes(svg.read_bytes().replace(b"\r\n", b"\n"))
    plt.close(fig)
    return svg, pdf


def render_fig1(data, outdir=DEFAULT_OUTDIR):
    configure()
    fig = plt.figure(figsize=(7.0, 7.08), dpi=300)
    ax_a = fig.add_axes([0.022, 0.735, 0.956, 0.215])
    draw_schematic(ax_a, data["fig1"])
    fig.text(0.022, 0.972, "a", fontsize=9.5, fontweight="bold", ha="left", va="top")
    fig.text(0.043, 0.971, "From three Q orders to 32 bins: one public sign, four disjoint windows", fontsize=7.3, fontweight="bold", ha="left", va="top", color="#20262E")

    ax_b = fig.add_axes([0.073, 0.505, 0.395, 0.185])
    draw_fig1_b(data, ax_b)
    fig.text(0.022, 0.714, "b", fontsize=9.5, fontweight="bold", ha="left", va="top")
    ax_c = fig.add_axes([0.565, 0.505, 0.405, 0.185])
    draw_fig1_c(data, ax_c)
    fig.text(0.515, 0.714, "c", fontsize=9.5, fontweight="bold", ha="left", va="top")

    ax_plus = fig.add_axes([0.100, 0.132, 0.350, 0.215])
    ax_minus = fig.add_axes([0.565, 0.132, 0.350, 0.215])
    cax = fig.add_axes([0.385, 0.056, 0.23, 0.011])
    draw_fig1_d(data, ax_plus, ax_minus, cax, fig)
    return save_vector(fig, "fig1_optical_to_counts", "Figure 1. From three diffraction orders to two-bucket counts and signed contrast", outdir)


def draw_fig2_a(data, ax):
    f2 = data["fig2"]
    pi4 = next(x for x in f2["phase_data"] if x["label"] == "pi/4")
    frows = f2["fisher_rows"]
    cond = {(r["layout"], r["S"]): r for r in frows if r["phi_tag"] == "pi/4"}
    joint_rows = {r["layout"]: r for r in f2["joint_affinity_rows"] if r["phi_tag"] == "pi/4"}
    for lname in ("alpha", "beta"):
        if str(pi4["layouts"][lname]["I_phiphi_joint"]) != str(joint_rows[lname]["I_phiphi_joint"]):
            raise SystemExit(f"Fig2a joint I_phiphi mismatch between phase_data and joint_affinity_rows: {lname}")
    plot_val = lambda r: 0.0 if r["analytic_zero"] else float(r["raw_value"])
    vals = {
        "alpha": [plot_val(cond[("alpha", 1)]), plot_val(cond[("alpha", -1)]), float(joint_rows["alpha"]["I_phiphi_joint"])],
        "beta": [plot_val(cond[("beta", 1)]), plot_val(cond[("beta", -1)]), float(joint_rows["beta"]["I_phiphi_joint"])],
    }
    joint_val = vals["alpha"][2]
    gx = np.arange(3, dtype=float)
    off = {"alpha": -0.16, "beta": 0.16}
    ax.axhline(joint_val, color="#9AA5B1", lw=0.7, ls=(0, (2, 2)), zorder=1)
    for i, key in enumerate(("plus", "minus", "joint")):
        for lname in ("alpha", "beta"):
            x = gx[i] + off[lname]
            y = vals[lname][i]
            if y > 0:
                ax.vlines(x, 0, y, color=LAYOUT_COLOR[lname], lw=1.15, alpha=0.95, zorder=2)
            ax.scatter(x, y, s=24, marker=LAYOUT_MARKER[lname], facecolor=LAYOUT_COLOR[lname], edgecolor="white", linewidth=0.55, zorder=4)
    # value annotations
    a_pos = cond[("alpha", 1)]
    a_neg = cond[("alpha", -1)]
    b_pos = cond[("beta", 1)]
    b_neg = cond[("beta", -1)]
    assert a_pos["analytic_zero"] is True
    ax.text(gx[0] + off["alpha"] - 0.03, 0.006, "0 (analytic)", ha="right", va="bottom", fontsize=6.15, color=COL_ALPHA_TEXT)
    ax.text(gx[0] + off["beta"], 0.041, fmt_lead(b_pos["raw_value"], 6), ha="center", va="bottom", fontsize=6.15, color=COL_BETA_TEXT)
    ax.text(gx[1] + off["alpha"], 0.0793, fmt_lead(a_neg["raw_value"], 6), ha="center", va="bottom", fontsize=6.15, color=COL_ALPHA_TEXT)
    ax.text(gx[1] + off["beta"], 0.041, fmt_lead(b_neg["raw_value"], 6), ha="center", va="bottom", fontsize=6.15, color=COL_BETA_TEXT)
    ja, jb = fmt_lead(joint_rows["alpha"]["I_phiphi_joint"], 6), fmt_lead(joint_rows["beta"]["I_phiphi_joint"], 6)
    assert ja == jb
    ax.text(gx[2], 0.0408, f"both {ja}", ha="center", va="bottom", fontsize=6.15, color=COL_COMMON)
    ax.set_xlim(-0.48, 2.48)
    # Leave symbol space below zero so the analytic-zero diamond is not clipped.
    ax.set_ylim(-0.006, 0.091)
    ax.set_xticks(gx)
    ax.set_xticklabels([r"$S=+1$ (cond.)", r"$S=-1$ (cond.)", r"joint"])
    ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08])
    ax.set_ylabel(r"$I_{\phi\phi}/M$", labelpad=2.5)
    # Figure-level panel title above supplies the parameter reference and avoids a duplicated title.
    despine(ax)
    ax.grid(axis="y", color=COL_GRID, lw=0.45, alpha=0.75)
    # legend markers only
    handles = [
        Line2D([0], [0], marker="D", color="none", markerfacecolor=COL_ALPHA, markeredgecolor="white", markersize=5.5, label=r"$\mathrm{A}$"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_BETA, markeredgecolor="white", markersize=5.5, label=r"$\mathrm{B}$"),
    ]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.997, 1.0), ncol=2, frameon=False, handletextpad=0.25, columnspacing=0.7, borderaxespad=0.15)


def draw_fig2_b(data, ax):
    f2 = data["fig2"]
    cond = {(r["layout"], r["S"]): float(r["raw_value"]) for r in f2["conditional_affinity_rows"] if r["dataset"] == "fig2.conditional_affinity" and r["phi_tag"] == "pi/4"}
    joint = {r["layout"]: float(r["raw_value"]) for r in f2["joint_affinity_rows"] if r["phi_tag"] == "pi/4"}
    pi4 = next(x for x in f2["phase_data"] if x["label"] == "pi/4")
    for lname in ("alpha", "beta"):
        if abs(joint[lname] - float(pi4["layouts"][lname]["rho_joint"])) > 1e-14:
            raise SystemExit(f"Fig2b joint rho mismatch between phase_data and joint_affinity_rows: {lname}")
    gx = np.arange(3, dtype=float)
    off = {"alpha": -0.15, "beta": 0.15}
    vals = {
        "alpha": [cond[("alpha", 1)], cond[("alpha", -1)], joint["alpha"]],
        "beta": [cond[("beta", 1)], cond[("beta", -1)], joint["beta"]],
    }
    for i in range(3):
        for lname in ("alpha", "beta"):
            x = gx[i] + off[lname]
            y = vals[lname][i]
            ax.vlines(x, 0, y, color=LAYOUT_COLOR[lname], lw=1.15, alpha=0.95, zorder=2)
            ax.scatter(x, y, s=24, marker=LAYOUT_MARKER[lname], facecolor=LAYOUT_COLOR[lname], edgecolor="white", linewidth=0.55, zorder=4)
    raw_cond = {(r["layout"], r["S"]): r["raw_value"] for r in f2["conditional_affinity_rows"] if r["dataset"] == "fig2.conditional_affinity" and r["phi_tag"] == "pi/4"}
    raw_joint = {r["layout"]: r["raw_value"] for r in f2["joint_affinity_rows"] if r["phi_tag"] == "pi/4"}
    raw_by_col = {
        "alpha": [raw_cond[("alpha", 1)], raw_cond[("alpha", -1)], raw_joint["alpha"]],
        "beta": [raw_cond[("beta", 1)], raw_cond[("beta", -1)], raw_joint["beta"]],
    }
    for i in range(3):
        for lname in ("alpha", "beta"):
            col = COL_ALPHA_TEXT if lname == "alpha" else COL_BETA_TEXT
            ax.text(gx[i] + off[lname], vals[lname][i] + 0.008, fmt_lead(raw_by_col[lname][i], 6), ha="center", va="bottom", fontsize=6.15, color=col)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 0.52)
    ax.set_xticks(gx)
    ax.set_xticklabels([r"$S=+1$", r"$S=-1$", r"joint"])
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_ylabel(r"affinity $\rho$ at $M=200$")
    ax.set_title(r"Conditional vs joint affinity at $\phi=\pi/4$", loc="left", pad=4)
    despine(ax)
    ax.grid(axis="y", color=COL_GRID, lw=0.45, alpha=0.75)
    ax.text(0.985, 0.985, "order flips;\njoint = mean of exponentials", transform=ax.transAxes, ha="right", va="top", fontsize=6.05, color=COL_MUTED, linespacing=1.1)


def draw_fig2_c(data, ax):
    rows = data["fig2"]["joint_affinity_rows"]
    order = ["0", "0.13", "pi/4", "pi/2", "3pi/4"]
    xlabels = ["$0$", "$0.13$", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$"]
    raw = {(r["phi_tag"], r["layout"]): r["raw_value"] for r in rows}
    vals = {k: float(v) for k, v in raw.items()}
    gx = np.arange(5, dtype=float)
    off = {"alpha": -0.11, "beta": 0.11}
    for i, tag in enumerate(order):
        ya, yb = vals[(tag, "alpha")], vals[(tag, "beta")]
        for lname, y in [("alpha", ya), ("beta", yb)]:
            xx = gx[i] + off[lname]
            ax.scatter(xx, y, s=27, marker=LAYOUT_MARKER[lname], facecolor=LAYOUT_COLOR[lname], edgecolor="white", linewidth=0.55, zorder=4)
        sa, sb = fmt_lead(raw[(tag, "alpha")], 6), fmt_lead(raw[(tag, "beta")], 6)
        if sa == sb:
            ax.text(gx[i], ya + 0.009, f"both {sa}", ha="center", va="bottom", fontsize=6.05, color=COL_COMMON)
        else:
            ax.text(gx[i] + off["alpha"], ya + 0.008, sa, ha="center", va="bottom", fontsize=6.0, color=COL_ALPHA_TEXT)
            ax.text(gx[i] + off["beta"], yb - 0.015, sb, ha="center", va="top", fontsize=6.0, color=COL_BETA_TEXT)
    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(0, 0.30)
    ax.set_xticks(gx)
    ax.set_xticklabels(xlabels)
    ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax.set_xlabel(r"phase $\phi$ (rad) in $\theta_1(\phi)=(1,0,q,\phi)$")
    ax.set_ylabel(r"joint affinity $\rho$")
    ax.set_title("Joint affinity: five discrete pairs", loc="left", pad=4)
    despine(ax)
    ax.grid(axis="y", color=COL_GRID, lw=0.45, alpha=0.75)
    handles = [
        Line2D([0], [0], marker="D", color="none", markerfacecolor=COL_ALPHA, markeredgecolor="white", markersize=5.2, label=r"$\mathrm{A}$"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_BETA, markeredgecolor="white", markersize=5.2, label=r"$\mathrm{B}$"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 1.0), ncol=2, frameon=False, handletextpad=0.25, columnspacing=0.7, borderaxespad=0.15)


def validate_fig2_d_closure(data):
    """Validate the three two-moving values before any Fig. 2d drawing/export.

    Each final string is compared against a high-precision reference with
    absolute tolerance 1e-30. The A-B=diff identity is checked independently
    at high precision.
    An isolated A change or a simultaneous +1e-14 shift of A and the
    difference is therefore rejected before any vector output is written.
    """
    rows_list = data["fig2"]["two_moving"]
    if len(rows_list) != 3 or {r["id"] for r in rows_list} != set(TWOMOV_REFERENCE_IDS):
        raise SystemExit("Fig2d two-moving row IDs/count drift")
    rows = {r["id"]: r for r in rows_list}
    ra_raw = rows["F2-TWOMOV-alpha"]["raw_value"]
    rb_raw = rows["F2-TWOMOV-beta"]["raw_value"]
    rd_raw = rows["F2-TWOMOV-diff"]["raw_value"]
    with mp.workdps(100):
        ra_m, rb_m, rd_m = mp.mpf(ra_raw), mp.mpf(rb_raw), mp.mpf(rd_raw)
        closure_err = abs((ra_m - rb_m) - rd_m)
        reference_err = max(
            abs(ra_m - mp.mpf(TWOMOV_HP_REFERENCE["F2-TWOMOV-alpha"])),
            abs(rb_m - mp.mpf(TWOMOV_HP_REFERENCE["F2-TWOMOV-beta"])),
            abs(rd_m - mp.mpf(TWOMOV_HP_REFERENCE["F2-TWOMOV-diff"])),
        )
        if closure_err > mp.mpf("1e-55"):
            raise SystemExit(f"Fig2d A, B, difference closure failure: {mp.nstr(closure_err, 12)}")
        if reference_err > mp.mpf("1e-30"):
            raise SystemExit(f"Fig2d high-precision reference mismatch: {mp.nstr(reference_err, 12)}")
        if rd_m >= 0:
            raise SystemExit("Fig2d signed difference A-B must be negative")
    return ra_raw, rb_raw, rd_raw


def draw_fig2_d(data, axL, axR):
    ra_raw, rb_raw, rd_raw = validate_fig2_d_closure(data)
    rows = {r["id"]: r for r in data["fig2"]["two_moving"]}
    ra, rb, rd = float(ra_raw), float(rb_raw), float(rd_raw)
    for i, (lname, y) in enumerate([("alpha", ra), ("beta", rb)]):
        axL.vlines(i, 0, y, color=LAYOUT_COLOR[lname], lw=1.25, zorder=2)
        axL.scatter(i, y, s=29, marker=LAYOUT_MARKER[lname], facecolor=LAYOUT_COLOR[lname], edgecolor="white", linewidth=0.55, zorder=4)
    axL.text(0, ra + 0.0018, r"$\approx$ " + fmt_fixed(ra_raw, 12), ha="center", va="bottom", fontsize=6.05, color=COL_ALPHA_TEXT)
    axL.text(1, rb + 0.0018, r"$\approx$ " + fmt_fixed(rb_raw, 12), ha="center", va="bottom", fontsize=6.05, color=COL_BETA_TEXT)
    axL.set_xlim(-0.55, 1.55)
    axL.set_ylim(0, 0.073)
    axL.set_xticks([0, 1])
    axL.set_xticklabels([r"$\mathrm{A}$", r"$\mathrm{B}$"])
    axL.set_yticks([0, 0.02, 0.04, 0.06])
    axL.set_ylabel(r"joint affinity $\rho$")
    axL.set_title("Joint affinity: original linear scale", loc="left", pad=4)
    despine(axL)
    axL.grid(axis="y", color=COL_GRID, lw=0.45, alpha=0.75)
    axL.text(0.5, 0.020, "native linear scale:\nmagnitudes nearly overlap", ha="center", va="bottom", fontsize=6.0, color=COL_MUTED, linespacing=1.1)

    axR.axhline(0, color="#3E4650", lw=0.7, ls=(0, (3, 2)), zorder=1)
    rd8 = rd * 1e8
    axR.vlines(0, 0, rd8, color=COL_COMMON, lw=1.15, zorder=2)
    axR.scatter(0, rd8, s=37, marker="D", facecolor=COL_COMMON, edgecolor="white", linewidth=0.6, zorder=4)
    coef = diff_coefficient(rd_raw)
    axR.text(-0.58, -1.35, rf"$\rho_{{\mathrm{{A}}}}-\rho_{{\mathrm{{B}}}}\approx {coef}\times10^{{-8}}$", ha="left", va="top", fontsize=6.15, color=COL_COMMON)
    axR.set_xlim(-0.62, 0.62)
    axR.set_ylim(-1.65, 1.65)
    axR.set_xticks([])
    axR.set_yticks([-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5])
    axR.set_ylabel(r"$(\rho_{\mathrm{A}}-\rho_{\mathrm{B}})\times10^{8}$")
    axR.set_title(r"Signed difference ($\mathrm{A}-\mathrm{B}$); zero line", loc="left", pad=4)
    despine(axR, bottom=False)
    axR.grid(axis="y", color=COL_GRID, lw=0.45, alpha=0.75)
    return ra_raw, rb_raw, rd_raw


def render_fig2(data, outdir=DEFAULT_OUTDIR):
    validate_fig2_d_closure(data)
    configure()
    fig = plt.figure(figsize=(7.0, 7.05), dpi=300)
    # a
    ax_a = fig.add_axes([0.095, 0.770, 0.875, 0.155])
    draw_fig2_a(data, ax_a)
    fig.text(0.020, 0.984, "a", fontsize=9.5, fontweight="bold", ha="left", va="top")
    fig.text(0.042, 0.984, r"Fisher information per unit incident $I_{\phi\phi}/M$: derivative at moving endpoint $\theta_1=(1,0,q,\pi/4)$", fontsize=7.0, fontweight="bold", ha="left", va="top", color="#20262E")
    fig.text(0.042, 0.952, r"Reference $\theta_0=(c_*,0,0,0)$; sign-averaged joint $4\times4$ $I$, mean $V$, and both KL directions match; conditional entries need not.", fontsize=6.15, ha="left", va="top", color=COL_MUTED)
    # b
    ax_b = fig.add_axes([0.080, 0.495, 0.415, 0.205])
    draw_fig2_b(data, ax_b)
    fig.text(0.020, 0.727, "b", fontsize=9.5, fontweight="bold", ha="left", va="top")
    # c
    ax_c = fig.add_axes([0.565, 0.495, 0.405, 0.205])
    draw_fig2_c(data, ax_c)
    fig.text(0.515, 0.727, "c", fontsize=9.5, fontweight="bold", ha="left", va="top")
    # d
    ax_dl = fig.add_axes([0.075, 0.135, 0.43, 0.215])
    ax_dr = fig.add_axes([0.585, 0.135, 0.385, 0.215])
    draw_fig2_d(data, ax_dl, ax_dr)
    fig.text(0.020, 0.418, "d", fontsize=9.5, fontweight="bold", ha="left", va="top")
    fig.text(0.042, 0.418, r"Two-moving pair at $M=200$: $\theta_L=(1,0,q,\pi/4)$ and $\theta_R=(1,\pi/8,q,3\pi/4)$;", fontsize=6.9, fontweight="bold", ha="left", va="top", color="#20262E")
    fig.text(0.042, 0.396, r"both candidates dynamic; joint affinities at original linear scale; signed difference A$-$B at right.", fontsize=6.1, ha="left", va="top", color=COL_MUTED)
    fig.text(0.987, 0.039, r"All affinities at $M=200$. $H^2=1-\rho$: lower affinity means larger squared Hellinger distance.", ha="right", fontsize=6.1, color=COL_MUTED)
    fig.text(0.987, 0.020, r"Not total-variation or error ordering. Separate point pairs, not a scanned curve or task-risk estimate.", ha="right", fontsize=6.1, color=COL_MUTED)
    return save_vector(fig, "fig2_fisher_affinity_limits", "Figure 2. Conditional and joint Fisher information, affinities, and two-moving counterexample", outdir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_PATH))
    ap.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    ap.add_argument("--only", choices=["all", "fig1", "fig2"], default="all")
    args = ap.parse_args()
    data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    outdir = Path(args.outdir)
    p1 = render_fig1(data, outdir) if args.only in {"all", "fig1"} else []
    p2 = render_fig2(data, outdir) if args.only in {"all", "fig2"} else []
    print("RENDER_FIGURES_OK")
    for p in [*p1, *p2]:
        print(p.name, p.stat().st_size)


if __name__ == "__main__":
    main()
