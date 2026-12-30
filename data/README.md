# Data files

## `figure_data.json`

Source values for the vector Figures 1 and 2 and for Table 1. The top-level structure is:

- `constants`: optical and numerical constants used in the model.
- `fig1`: baseline intensity factors, temporal response, bucket contrast, window definitions, routing information, and the soft-routing witness.
- `fig2`: conditional and joint Fisher information, directed KL divergences, conditional and joint affinities, the two-moving case, and the averaged-exponent negative control.
- `table1`: rows of risk bounds and rate certificates.

Within records, `raw_value` and other `*_raw` fields retain high-precision decimal strings. `display_value` or similar per-panel fields are the numbers passed to the plotting code. Formulas, units, and normalization notes are stored alongside the values.

## `csv/`

Convenience CSV extracts:

- `fig1_baseline.csv`: 16 spatial samples of the static optical intensity factor.
- `fig1_temporal.csv`: 361 samples of the first-harmonic temporal response.
- `fig1_bucket_contrast.csv`: 128 signed bucket-contrast values (two layouts, two global signs, two phases, 16 pixels).
- `fig2_conditional_affinity.csv`: sign-conditioned affinities at five phases, including the averaged-exponent negative control.
- `fig2_fisher.csv`: conditional Fisher entries and derived metrics at five phases.
- `fig2_joint_affinity.csv`: sign-averaged Fisher, affinity, and divergence quantities.
- `fig2_two_moving.csv`: the two-moving affinity pair and its sign-averaged exponent difference.
- `table1_values.csv`: table bounds, expressions, raw values, display precision, and applicability notes.

## `FigS1_points.csv`

The 32 values shown in Figure S1, with their simultaneous Clopper–Pearson intervals. Panel `a` reports differences between maxima of the fixed marginal-likelihood rule; panel `b` reports miss rates at four selected phases for M = 200. The column `source_indices_0based` identifies the corresponding state rows in the `.npz` files.

## `decision_bits_m*.npz`

Raw fixed-rule decision records for M = 50, 100, 200, and 400. Each archive contains:

- `bits`: unsigned 16-bit decision bit fields with shape `(3, 99, 6144)`. The three axes are repeated blocks, states, and batches within a block.
- `cells`: state coordinates with shape `(99, 3)`, used to identify static and moving states.
- `threshold`, `reps`, `n`, and `totals`: calibration thresholds, block identifiers, batches per block, and count summaries.

`code/make_fig_s1.py` reads bits 0, 4, and 8 for the uniform, alternating, and pooled decisions under the calibrated marginal-likelihood rule, combines the three blocks of 6,144 batches, and evaluates error counts against the stored state labels. It recomputes the CSV before plotting.
