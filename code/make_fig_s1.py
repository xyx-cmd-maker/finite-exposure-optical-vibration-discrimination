#!/usr/bin/env python3
"""Recompute Figure S1 from stored decision records and render the vector figure.

The 32 plotted points and their simultaneous intervals are recomputed from the
per-batch decision bits. The published point table is used only for a
post-computation numerical check, never as plotting input.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEFAULT_OUTDIR = ROOT / "reproduced"
os.environ.setdefault("SOURCE_DATE_EPOCH", "1798588800")

N = 18432
BUDGETS = (50, 100, 200, 400)
LAYOUTS = "ABP"
SERIES_NAMES = {"A": "Uniform A", "B": "Alternating B", "P": "Pooled"}
TAIL = 0.025 / 1188
FIELDNAMES = [
    "panel",
    "M_incident",
    "phi_over_pi",
    "series",
    "counts_left",
    "counts_right",
    "n_per_cell",
    "value",
    "lower",
    "upper",
    "units",
    "source_indices_0based",
    "n_points",
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inputs(data_dir: Path = DATA_DIR) -> None:
    required = [data_dir / f"decision_bits_m{m}.npz" for m in BUDGETS]
    required.append(data_dir / "FigS1_points.csv")
    missing = [p for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("missing input files: " + ", ".join(str(p) for p in missing))


def interval(count: int, n: int = N):
    """Two-sided Clopper-Pearson interval with a shared alpha of 0.05/1188."""
    from scipy.special import betainccinv, betaincinv

    x = int(count)
    if x < 0 or x > n:
        raise ValueError(x)
    low = 0.0 if x == 0 else float(betaincinv(x, n - x + 1, TAIL))
    high = 1.0 if x == n else float(betainccinv(x + 1, n - x, TAIL))
    return low, high


def recompute_rows(data_dir: Path = DATA_DIR, verbose: bool = False):
    import numpy as np

    intervals: dict[int, tuple[float, float]] = {}

    def bounds(count: int):
        if count not in intervals:
            intervals[count] = interval(count)
        return intervals[count]

    errors: dict[int, dict[str, "np.ndarray"]] = {}
    phases: list[dict] = []
    source_meta: dict[str, dict] = {}
    for m in BUDGETS:
        path = data_dir / f"decision_bits_m{m}.npz"
        source_meta[path.name] = {
            "bytes": path.stat().st_size,
            "sha256": sha(path),
        }
        with np.load(path, allow_pickle=False) as z:
            bits = z["bits"]
            cells = z["cells"]
            if bits.shape != (3, 99, 6144) or bits.dtype != np.uint16:
                raise RuntimeError(f"unexpected bits for M={m}")
            if int(bits.max()) >= 8192:
                raise RuntimeError(f"unexpected decision-bit range for M={m}")
            moving = ~np.isnan(cells[:, 2])
            if int(moving.sum()) != 88:
                raise RuntimeError(f"unexpected moving-cell count for M={m}")
            # Main rule = calibrated marginal likelihood, rule index zero.
            # Bits 0, 4, and 8 hold the A, B, and pooled decisions.
            err = {}
            for d, layout in enumerate(LAYOUTS):
                raw = (bits >> (4 * d)) & 1
                e = raw != moving[None, :, None]
                counts = e.sum(axis=(0, 2))
                err[layout] = counts
                # Independent optional cross-check of the decoded totals.
                if verbose:
                    print(
                        "M", m, layout, "max", int(counts.max()),
                        "idx", int(counts.argmax()),
                    )
            if m == 200:
                for j in range(8):
                    idx = 55 + j
                    if not (
                        np.isclose(cells[idx, 0], 1.0)
                        and np.isclose(cells[idx, 1], 0.0)
                        and np.isclose(cells[idx, 2], j / 8)
                        and bool(moving[idx])
                    ):
                        raise RuntimeError(f"unexpected phase-row state at idx {idx}")
                    phases.append({
                        "idx": idx,
                        "phi_over_pi": j / 8,
                        "counts": {d: int(err[d][idx]) for d in LAYOUTS},
                    })
            errors[m] = err

    out: list[dict] = []

    def add(row: dict):
        out.append(row)

    # Panel a: difference of each layout's maximum error count and B's maximum.
    for m in BUDGETS:
        cmax = {d: int(errors[m][d].max()) for d in LAYOUTS}
        imax = {d: int(errors[m][d].argmax()) for d in LAYOUTS}
        for left in ("A", "P"):
            x, y = cmax[left], cmax["B"]
            lx, ux = bounds(x)
            ly, uy = bounds(y)
            add({
                "panel": "a",
                "M_incident": m,
                "phi_over_pi": "",
                "series": f"{left}-B",
                "counts_left": x,
                "counts_right": y,
                "n_per_cell": N,
                "value": 100.0 * (x - y) / N,
                "lower": 100.0 * (lx - uy),
                "upper": 100.0 * (ux - ly),
                "units": "pp",
                "source_indices_0based": f"{imax[left]}/{imax['B']}",
                "n_points": 99,
            })
    # Panel b: eight nominal onset phases, M=200, c=1, psi=0.
    for phase in phases:
        for d in LAYOUTS:
            x = phase["counts"][d]
            lo, hi = bounds(x)
            add({
                "panel": "b",
                "M_incident": 200,
                "phi_over_pi": phase["phi_over_pi"],
                "series": d,
                "counts_left": x,
                "counts_right": "",
                "n_per_cell": N,
                "value": 100.0 * x / N,
                "lower": 100.0 * lo,
                "upper": 100.0 * hi,
                "units": "percent",
                "source_indices_0based": phase["idx"],
                "n_points": 1,
            })

    if len(out) != 32:
        raise RuntimeError(f"expected 32 points, got {len(out)}")
    return out, source_meta


def write_csv(rows: list[dict], out_csv: Path) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=FIELDNAMES, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = buf.getvalue()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_csv.write_text(data, encoding="utf-8", newline="")
    return data


def compare_published(rows: list[dict], ref_path: Path = DATA_DIR / "FigS1_points.csv") -> dict:
    with ref_path.open(encoding="utf-8-sig", newline="") as fp:
        reference = list(csv.DictReader(fp))
    if len(reference) != 32 or len(rows) != 32:
        raise RuntimeError("published/computed row count mismatch")
    key_fields = [
        "panel", "M_incident", "phi_over_pi", "series", "counts_left",
        "counts_right", "n_per_cell", "units", "source_indices_0based", "n_points",
    ]

    def key(row):
        return tuple(str(row[k]) for k in key_fields)

    ours = {key(row): row for row in rows}
    theirs = {key(row): row for row in reference}
    if set(ours) != set(theirs):
        raise RuntimeError(
            f"published table keys differ: missing={set(theirs)-set(ours)} extra={set(ours)-set(theirs)}"
        )
    max_abs = {"value": 0.0, "lower": 0.0, "upper": 0.0}
    worst = {}
    for k in ours:
        for f in max_abs:
            a, b = float(ours[k][f]), float(theirs[k][f])
            diff = abs(a - b)
            if diff > max_abs[f]:
                max_abs[f] = diff
                worst[f] = {"key": list(k), "ours": a, "reference": b}
    if max(max_abs.values()) > 1e-10:
        raise RuntimeError(f"Figure S1 table mismatch beyond 1e-10: {max_abs}")
    return {
        "status": "PASS",
        "points_compared": 32,
        "exact_fields": key_fields,
        "numeric_fields": ["value", "lower", "upper"],
        "max_abs_difference": max_abs,
        "worst_rows": worst,
        "tolerance": 1e-10,
        "published_table_sha256": sha(ref_path),
    }


def render(rows: list[dict], outdir: Path = DEFAULT_OUTDIR) -> tuple[Path, Path]:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    import numpy as np

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.6,
        "axes.labelsize": 8.7,
        "axes.titlesize": 10.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#526479",
        "axes.labelcolor": "#1c3045",
        "text.color": "#192f43",
        "xtick.color": "#34475a",
        "ytick.color": "#34475a",
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
        "svg.hashsalt": "finite-exposure-fig-s1",
        "mathtext.fontset": "dejavusans",
        "legend.frameon": False,
    })

    COL = {"A": "#C64D00", "B": "#006EA9", "P": "#596475"}
    fig_dir = outdir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_pdf = fig_dir / "FigS1_decision_tradeoff.pdf"
    fig_svg = fig_dir / "FigS1_decision_tradeoff.svg"
    for target in (fig_pdf, fig_svg):
        if target.exists():
            raise SystemExit(f"refusing to overwrite existing figure: {target}")

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(7.05, 3.22),
        gridspec_kw={"width_ratios": [0.94, 1.12]},
    )
    fig.subplots_adjust(left=0.083, right=0.985, bottom=0.255, top=0.760, wspace=0.37)

    def bars(ax, x, y, lo, hi, *, color, marker, label, filled=True, ms=4.3, dx=0.0):
        if not (np.all(lo <= y) and np.all(hi >= y)):
            raise RuntimeError("point outside its plotted interval")
        ax.errorbar(
            x + dx, y, yerr=np.stack((y - lo, hi - y)),
            fmt=marker, color=color, mfc=color if filled else "white",
            mec=color if filled else color, mew=0.9,
            ms=ms, elinewidth=1.05, capsize=2.55, capthick=1.0,
            linestyle="none", label=label, zorder=4,
        )

    # Panel a: differences of grid maxima.
    for ax, title in (
        (ax_a, "a  Difference of 99-state maxima"),
        (ax_b, "b  Miss rate at expected M = 200"),
    ):
        ax.set_title(title, loc="left", weight="bold", fontsize=9.6, pad=27)
        ax.grid(axis="y", color="#DFE6EC", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=3, width=0.7)

    ax_a.axhline(0, color="#43556a", lw=1.0, ls=(0, (4, 2)), zorder=2)
    idx_by_m = {m: i for i, m in enumerate(BUDGETS)}
    for series, dx, marker, filled, label in (
        ("A-B", -0.105, "o", True, r"A $-$ B"),
        ("P-B", 0.105, "^", False, r"Pooled $-$ B"),
    ):
        arr = [r for r in rows if r["panel"] == "a" and r["series"] == series]
        x = np.array([idx_by_m[int(r["M_incident"])] for r in arr])
        y = np.array([float(r["value"]) for r in arr])
        lo = np.array([float(r["lower"]) for r in arr])
        hi = np.array([float(r["upper"]) for r in arr])
        bars(
            ax_a, x, y, lo, hi,
            color=COL["A"] if series == "A-B" else COL["P"],
            marker=marker, label=label, filled=filled, dx=dx,
        )
    ax_a.set(
        xticks=range(4),
        xticklabels=[str(m) for m in BUDGETS],
        ylabel="Difference (percentage points)",
        xlabel="Expected incident photons per batch, $M$",
        xlim=(-0.48, 3.46),
        ylim=(-4.0, 6.85),
    )
    ax_a.yaxis.set_major_locator(MultipleLocator(2))
    ax_a.text(
        0.962, 0.075, "Positive values favor B",
        ha="right", va="bottom", transform=ax_a.transAxes,
        fontsize=7.25, color="#26597a",
    )
    ax_a.legend(
        loc="lower left", bbox_to_anchor=(-0.022, 1.006), ncol=2,
        fontsize=7.45, handlelength=1.25, handletextpad=0.35,
        columnspacing=1.1, borderaxespad=0,
    )

    # Panel b: eight onset phases at the fixed slice.  Alternate sign is already
    # averaged through the observed random sign; no equal-sign reweighting.
    b = [r for r in rows if r["panel"] == "b"]
    for phase_idx in range(8):
        if phase_idx in (0, 2):
            ax_b.axvspan(phase_idx - 0.36, phase_idx + 0.36, color="#D9E2EA", lw=0, zorder=1)
    for d, dx, marker, filled, ms in (
        ("A", -0.18, "o", True, 4.2),
        ("B", 0.0, "s", True, 4.0),
        ("P", 0.18, "^", False, 4.4),
    ):
        arr = [r for r in b if r["series"] == d]
        x = np.array([int(r["source_indices_0based"]) - 55 for r in arr])
        y = np.array([float(r["value"]) for r in arr])
        lo = np.array([float(r["lower"]) for r in arr])
        hi = np.array([float(r["upper"]) for r in arr])
        bars(
            ax_b, x, y, lo, hi, color=COL[d], marker=marker,
            label=SERIES_NAMES[d], filled=filled, ms=ms, dx=dx,
        )
    ax_b.set(
        xlim=(-0.56, 7.56),
        ylim=(0.0, 12.0),
        ylabel="Miss probability (%)",
        xlabel=r"Onset phase at $c=1$, $\psi=0$",
        xticks=range(8),
        xticklabels=[
            "0\nB worse", r"$\pi/8$", r"$\pi/4$" + "\nA worse",
            r"$3\pi/8$", r"$\pi/2$", r"$5\pi/8$", r"$3\pi/4$", r"$7\pi/8$",
        ],
    )
    ax_b.yaxis.set_major_locator(MultipleLocator(2))
    ax_b.legend(
        loc="lower left", bbox_to_anchor=(-0.022, 1.006), ncol=3,
        fontsize=7.35, handlelength=1.2, handletextpad=0.35,
        columnspacing=0.85, borderaxespad=0,
    )

    fig.text(
        0.021, 0.028,
        "Calibrated marginal-likelihood rule   |   18,432 batches per state at M = 200   |   95% simultaneous intervals",
        fontsize=7.1, color="#34475a",
    )
    fig.canvas.draw()
    # Reject any clipping of visible text or artists.
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(mpl.text.Text):
        if text.get_visible() and text.get_text():
            bb = text.get_window_extent(renderer)
            if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fig.bbox.width + 1 or bb.y1 > fig.bbox.height + 1:
                raise RuntimeError(f"text outside canvas: {text.get_text()!r} {bb}")
    for ax in (ax_a, ax_b):
        fig.canvas.draw()
        bbox = ax.get_window_extent(renderer)
        if bbox.x0 < 0 or bbox.x1 > fig.bbox.width or bbox.y0 < 0 or bbox.y1 > fig.bbox.height:
            raise RuntimeError("axes outside canvas")

    version = mpl.__version__
    fig.savefig(
        fig_pdf,
        format="pdf",
        facecolor="white",
        metadata={
            "Title": "Figure S1. Fixed-rule decision tradeoff",
            "Subject": "Scientific figure generated from stored decision records",
            "Creator": f"Matplotlib {version}",
        },
    )
    fig.savefig(
        fig_svg,
        format="svg",
        facecolor="white",
        metadata={
            "Title": "Figure S1. Fixed-rule decision tradeoff",
            "Creator": f"Matplotlib {version}",
        },
    )
    fig_svg.write_bytes(fig_svg.read_bytes().replace(b"\r\n", b"\n"))
    plt.close(fig)
    return fig_pdf, fig_svg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = ap.parse_args()
    verify_inputs(args.data_dir)
    rows, _ = recompute_rows(args.data_dir, verbose=False)
    result = compare_published(rows, args.data_dir / "FigS1_points.csv")
    out_csv = args.outdir / "FigS1_points.csv"
    fig_dir = args.outdir / "figures"
    targets = (
        out_csv,
        fig_dir / "FigS1_decision_tradeoff.pdf",
        fig_dir / "FigS1_decision_tradeoff.svg",
    )
    for target in targets:
        if target.exists():
            raise SystemExit(f"refusing to overwrite existing output: {target}")
    write_csv(rows, out_csv)
    fig_pdf, fig_svg = render(rows, args.outdir)
    print("FIG_S1_POINTS", len(rows))
    print("PUBLISHED_TABLE_MAX_ABS", result["max_abs_difference"])
    for p in (out_csv, fig_pdf, fig_svg):
        print(p, p.stat().st_size, sha(p))


if __name__ == "__main__":
    main()
