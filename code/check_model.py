#!/usr/bin/env python3
"""Check the analytic model against the stored source data."""
from __future__ import annotations

import json
from pathlib import Path

import mpmath as mp

import model


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/figure_data.json"


def main() -> None:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    constants = data["constants"]
    checks = {
        "eta": model.ETA,
        "F": model.F,
        "C": model.C,
        "q_rad": model.Q,
        "P_px": model.P,
        "c_star": model.C_STAR,
    }
    constant_errors = {}
    for key, value in checks.items():
        error = abs(mp.mpf(str(constants[key])) - value)
        constant_errors[key] = mp.nstr(error, 8)
        if error > mp.mpf("1e-45"):
            raise SystemExit(f"constant mismatch: {key} ({error})")

    baseline_error = mp.mpf("0")
    for row in data["fig1"]["baseline"]:
        expected = mp.mpf(str(row["raw_value"]))
        error = abs(model.baseline_static(int(row["p"])) - expected)
        baseline_error = max(baseline_error, error)
        if error > mp.mpf("1e-35"):
            raise SystemExit(f"baseline mismatch at p={row['p']}: {error}")

    row_map = {
        (int(row["S"]), row["layout"], row["phi_tag"], int(row["p"])): row
        for row in data["fig1"]["bucket"]
    }
    max_model_error = mp.mpf("0")
    max_direct_error = mp.mpf("0")
    max_data_error = mp.mpf("0")
    for phi_tag, phi in (("pi/4", mp.pi / 4), ("3pi/4", 3 * mp.pi / 4)):
        for layout, B in (("alpha", 0), ("beta", 1)):
            for S in (1, -1):
                analytic = [item["Dplot"] for item in model.analytic_bucket_contrast(phi, B, S)]
                direct = model.direct_bucket_contrast(phi, B, S)
                for p, (analytic_value, direct_value) in enumerate(zip(analytic, direct)):
                    stored = mp.mpf(str(row_map[(S, layout, phi_tag, p)]["raw_value"]))
                    max_model_error = max(max_model_error, abs(analytic_value - direct_value))
                    max_direct_error = max(max_direct_error, abs(direct_value - stored))
                    max_data_error = max(max_data_error, abs(analytic_value - stored))
    if max_model_error > mp.mpf("1e-55"):
        raise SystemExit(f"direct/analytic contrast mismatch: {max_model_error}")
    if max_data_error > mp.mpf("1e-35") or max_direct_error > mp.mpf("1e-35"):
        raise SystemExit(
            "stored contrast mismatch: analytic={max_data_error}, direct={max_direct_error}"
        )
    print("MODEL_CHECK PASS")
    print("constant_errors", constant_errors)
    print("baseline_max_abs", mp.nstr(baseline_error, 8))
    print("analytic_direct_max_abs", mp.nstr(max_model_error, 8))
    print("analytic_data_max_abs", mp.nstr(max_data_error, 8))
    print("direct_data_max_abs", mp.nstr(max_direct_error, 8))


if __name__ == "__main__":
    main()
