# Equal additive information and unequal minimax risks in finite-exposure optical vibration discrimination

**Authors (in order):**

- Ziming Zeng — affiliation 1
- Yuxuan Xia — affiliation 1; sole corresponding author
- Enyang Gao — affiliation 2
- Yuxuan Tu — affiliation 1

**Affiliations**

1. School of Automotive and Transportation Engineering, Shenzhen Polytechnic University, Shenzhen 518055, China
2. Dongguan Shenhai 3D Vision Technology Co., Ltd. (东莞市深海三维视觉科技有限公司), Room 417, Building 1, No. 11 Daxue Road, Songshan Lake Park, Dongguan 523808, China

**Correspondence:** Yuxuan Xia, xiayuxuan@mail.szpu.edu.cn

---

This repository contains the numerical source data, Python analysis code, and vector figure files associated with the article *Equal additive information and unequal minimax risks in finite-exposure optical vibration discrimination*. The manuscript and Supplement 1 are not hosted in this repository.

## Repository contents

| Path | Description |
|---|---|
| `code/model.py` | High-precision optical moments, two-bucket count means, Fisher information, affinity, and Hellinger-distance calculations |
| `code/render_main_figures.py` | Generates Figures 1 and 2 from `data/figure_data.json` |
| `code/make_fig_s1.py` | Recomputes Figure S1 from the stored per-batch decision records and generates the figure |
| `code/check_model.py` | Checks the analytic model against the stored constants, baselines, and bucket contrasts |
| `code/figure_style.py` | Shared plotting style |
| `data/figure_data.json` | Source values for Figures 1 and 2 and Table 1 |
| `data/csv/` | Tabular extracts of the same figure and table data |
| `data/FigS1_points.csv` | The 32 plotted values and simultaneous intervals for Figure S1 |
| `data/decision_bits_m*.npz` | Raw decision records for expected incident counts M = 50, 100, 200, and 400 |
| `figures/` | Final vector PDF and SVG files for Figures 1, 2, and S1 |
| `checksums.sha256` | SHA-256 checksums for the repository files, excluding this list itself |

See `data/README.md` for a description of the data fields.

## Reproducing the figures

The scripts were tested with Python 3.14.4. Install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

Generate Figures 1 and 2:

```bash
python code/render_main_figures.py
```

The files are written to a new `reproduced_figures/` directory. Numerical values used in annotations are derived from the supplied raw values, and the high-precision closure of the two-moving affinity values is checked before export.

Recompute and plot Figure S1:

```bash
python code/make_fig_s1.py
```

This writes `reproduced/FigS1_points.csv` and `reproduced/figures/FigS1_decision_tradeoff.{pdf,svg}`. The recomputed values are checked against `data/FigS1_points.csv` with a tolerance of `1e-10`. The scripts do not overwrite an existing output file.

Check the analytic model against the stored constants, static baseline, and signed bucket contrasts:

```bash
python code/check_model.py
```

Equation-level functions can also be imported directly from `code/model.py`.

## Data notes

- Values stored as strings in `figure_data.json` retain the high-precision decimal values used by the plotting scripts. Numeric fields alongside them are the values used for plotting.
- The Figure S1 records contain three repeated realizations of 6,144 batches per state, giving 18,432 batches per plotted state. The Figure S1 intervals use a two-sided Clopper–Pearson construction with tail mass `0.05 / 1188`.
- The selection of records, intervals, and panel definitions is implemented in `code/make_fig_s1.py`.

## Citation

Zeng, Z., Xia, Y., Gao, E., & Tu, Y. (2026). *Equal additive information and unequal minimax risks in finite-exposure optical vibration discrimination* [Data and code repository]. https://github.com/xyx-cmd-maker/finite-exposure-optical-vibration-discrimination

## License

The MIT License in `LICENSE` applies only to the Python source files in `code/`. All other materials, including figures, tables, data files, and documentation, remain © 2026 the authors. See `NOTICE.md` for details.
