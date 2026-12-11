"""
Review Experiment34 outputs without retraining or changing any model.

Run from NVIDIA_SONA project root:
  .\\.venv\\Scripts\\python.exe .\\experiments\\experiment34_review_results.py

The script calculates raw vs calibrated Brier scores by SNR from the
nested grouped out-of-fold predictions, prints calibration-bin summaries,
and reports the fraction of OOF predictions below a 10% PER target.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "experiment34"

PREDICTIONS = OUT / "experiment34_nested_oof_predictions.csv"
BINS = OUT / "experiment34_calibration_bins.csv"
METRICS = OUT / "experiment34_nested_grouped_metrics.csv"

TARGET_PER = 0.10


def main() -> None:
    for path in [PREDICTIONS, BINS, METRICS]:
        if not path.exists():
            raise FileNotFoundError(f"Missing Experiment34 output: {path}")

    pred = pd.read_csv(PREDICTIONS)
    bins = pd.read_csv(BINS)
    metrics = pd.read_csv(METRICS)

    required = [
        "modulation",
        "snr_ebn0_db",
        "packet_error",
        "raw_oof_probability",
        "calibrated_oof_probability",
    ]
    missing = [col for col in required if col not in pred.columns]
    if missing:
        raise ValueError(
            f"OOF predictions file is missing columns: {missing}\n"
            f"Found: {list(pred.columns)}"
        )

    for col in ["packet_error", "raw_oof_probability", "calibrated_oof_probability"]:
        pred[col] = pd.to_numeric(pred[col], errors="raise")

    if pred[required].isna().any().any():
        raise ValueError("Required OOF prediction fields contain missing values.")

    # Score each SNR independently. Every row is still an outer-fold OOF prediction.
    rows = []
    for (modulation, snr), part in pred.groupby(["modulation", "snr_ebn0_db"]):
        y = part["packet_error"].to_numpy(dtype=float)
        raw = part["raw_oof_probability"].to_numpy(dtype=float)
        calibrated = part["calibrated_oof_probability"].to_numpy(dtype=float)

        raw_brier = float(np.mean((raw - y) ** 2))
        calibrated_brier = float(np.mean((calibrated - y) ** 2))

        rows.append(
            {
                "modulation": modulation,
                "snr_ebn0_db": snr,
                "samples": len(part),
                "actual_per": y.mean(),
                "raw_mean_per": raw.mean(),
                "calibrated_mean_per": calibrated.mean(),
                "raw_brier": raw_brier,
                "calibrated_brier": calibrated_brier,
                "brier_change_cal_minus_raw": calibrated_brier - raw_brier,
                "raw_fraction_below_10pct": float((raw <= TARGET_PER).mean()),
                "cal_fraction_below_10pct": float((calibrated <= TARGET_PER).mean()),
            }
        )

    by_snr = pd.DataFrame(rows).sort_values(["modulation", "snr_ebn0_db"])

    print("=" * 88)
    print("EXPERIMENT34 — SNR-BY-SNR PROBABILITY REVIEW")
    print("=" * 88)
    print("\nBrier change = calibrated Brier - raw Brier.")
    print("Negative means sigmoid calibration improved Brier at that SNR.")
    cols = [
        "modulation",
        "snr_ebn0_db",
        "samples",
        "actual_per",
        "raw_mean_per",
        "calibrated_mean_per",
        "raw_brier",
        "calibrated_brier",
        "brier_change_cal_minus_raw",
    ]
    print(by_snr[cols].round(4).to_string(index=False))

    print("\n" + "=" * 88)
    print("PREDICTIONS BELOW THE 10% PER TARGET")
    print("=" * 88)
    threshold_cols = [
        "modulation",
        "snr_ebn0_db",
        "raw_fraction_below_10pct",
        "cal_fraction_below_10pct",
    ]
    threshold_table = by_snr[threshold_cols].copy()
    threshold_table["raw_fraction_below_10pct"] *= 100
    threshold_table["cal_fraction_below_10pct"] *= 100
    print(threshold_table.round(1).to_string(index=False))
    print("\nPercentages are based on Experiment34's grouped out-of-fold predictions,")
    print("not on a new independent deployment test.")

    print("\n" + "=" * 88)
    print("CALIBRATION-BIN REVIEW")
    print("=" * 88)
    if not {"modulation", "model_type", "samples", "mean_predicted_per", "observed_per"}.issubset(bins.columns):
        raise ValueError(f"Unexpected calibration-bin columns: {list(bins.columns)}")

    bin_cols = [
        "modulation",
        "model_type",
        "probability_bin",
        "samples",
        "mean_predicted_per",
        "observed_per",
    ]
    print(
        bins[bin_cols]
        .sort_values(["modulation", "model_type", "probability_bin"])
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 88)
    print("OVERALL METRIC SUMMARY")
    print("=" * 88)
    metric_cols = [
        "modulation",
        "raw_brier",
        "calibrated_brier",
        "raw_log_loss",
        "calibrated_log_loss",
        "raw_roc_auc",
        "calibrated_roc_auc",
    ]
    print(metrics[metric_cols].round(4).to_string(index=False))

    report_path = OUT / "experiment34_snr_by_snr_review.csv"
    by_snr.to_csv(report_path, index=False)

    print("\nSaved:")
    print(report_path.relative_to(ROOT))
    print("\nREVIEW COMPLETE — no model files were changed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nREVIEW FAILED: {type(exc).__name__}: {exc}")
        raise
