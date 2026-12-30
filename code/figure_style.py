#!/usr/bin/env python3
"""Shared publication-style constants for the vector figures."""
from __future__ import annotations

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap


COL_ALPHA = "#D55E00"   # Okabe-Ito vermillion: layout alpha throughout
COL_BETA = "#0072B2"    # Okabe-Ito blue: layout beta throughout
COL_ALPHA_TEXT = "#8A3C00"  # darker text-safe variant of layout A (contrast on white > 7:1)
COL_BETA_TEXT = "#004C73"   # darker text-safe variant of layout B (contrast on white > 9:1)
COL_COMMON = "#30363D"  # common / neutral information
COL_MUTED = "#59636E"
COL_GRID = "#D9DEE5"
COL_NEG = "#2D3477"     # diverging signed-contrast palette
COL_POS = "#9A5A08"
COL_ZERO = "#F8F8F5"
COL_WINDOWS = ["#D5DEE7", "#BDCCD9", "#A8BACB", "#93A7BA"]
COL_TP = "#7E22CE"      # tau=+ temporal response (solid)
COL_TM = "#0F766E"      # tau=- temporal response (dashed)

LAYOUTS = ("alpha", "beta")
LAYOUT_COLOR = {"alpha": COL_ALPHA, "beta": COL_BETA}
LAYOUT_MARKER = {"alpha": "D", "beta": "o"}
LAYOUT_TEX = {"alpha": r"$\alpha$", "beta": r"$\beta$"}
SIGN_TEX = {1: r"$S=+1$", -1: r"$S=-1$"}


def configure() -> None:
    mpl.rcdefaults()
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.6,
            "axes.titlesize": 8.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.8,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.major.pad": 2.0,
            "ytick.major.pad": 2.0,
            "axes.labelpad": 2.4,
            "axes.unicode_minus": True,
            "axes.formatter.use_mathtext": True,
            "mathtext.fontset": "dejavusans",
            "mathtext.default": "it",
            "lines.linewidth": 1.05,
            "lines.markersize": 4.0,
            "patch.linewidth": 0.55,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "path",
            "svg.hashsalt": "finite-exposure-figure-style",
            "path.simplify": False,
        }
    )


def signed_cmap() -> LinearSegmentedColormap:
    """Blue-yellow diverging map with a near-white neutral at exact zero; no red/green reliance."""
    return LinearSegmentedColormap.from_list(
        "signed_affinity_contrast",
        ["#2D3477", "#657DB8", "#C9D3EC", "#F8F8F5", "#F2D69A", "#CB8E21", "#8C4F07"],
        N=513,
    )


def despine(ax, left=True, bottom=True, top=False, right=False) -> None:
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    ax.spines["top"].set_visible(top)
    ax.spines["right"].set_visible(right)
    if left:
        ax.spines["left"].set_color("#59636E")
    if bottom:
        ax.spines["bottom"].set_color("#59636E")
