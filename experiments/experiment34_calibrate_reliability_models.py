"""
Experiment 34 — Group-aware probability calibration for the OFDM reliability models.

This script:
  1. Loads the Experiment32 labelled dataset and model bundle.
  2. Evaluates raw vs sigmoid-calibrated predictions using nested,
     channel-grouped cross-validation.
  3. Ensures channel_id groups never cross training/validation boundaries.
  4. Reports Brier score, log loss, ROC-AUC, calibration bins and SNR slices.
  5. Trains final grouped-CV calibrated classifiers on the full dataset.
  6. Saves a NEW model bundle with the same controller-facing interface:
         bundle["models"][modulation]["packet_error_classifier"].predict_proba(X)
     The old additive calibration offsets are set to zero because the
     classifiers themselves now return sigmoid-calibrated probabilities.

The original Experiment32 bundle is never overwritten.

Run from the NVIDIA_SONA project root:
  .\\.venv\\Scripts\\python.exe .\\experiments\\experiment34_calibrate_reliability_models.py

After this script succeeds, point Experiment33 at:
  outputs/experiment34/experiment34_calibrated_model_bundle.joblib

Do not change the controller's target PER yet. Inspect the validation metrics
first; a calibrated model may still correctly predict that many links fail
a strict 10% packet-error target.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    balanced_accuracy_score,
)
from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "outputs" / "experiment32" / "ofdm_training_dataset.csv"
OLD_BUNDLE_PATH = (
    ROOT / "outputs" / "experiment32" / "experiment32_ofdm_reliability_models.joblib"
)
OUT_DIR = ROOT / "outputs" / "experiment34"

MODULATIONS = ("BPSK", "QPSK", "16QAM")
OUTER_FOLDS = 5
INNER_FOLDS = 5
FINAL_FOLDS = 5
RANDOM_STATE = 3401
N_BINS = 10


def make_calibrator(base_estimator: Any, cv_splits: list[tuple[np.ndarray, np.ndarray]]):
    """Handle sklearn's estimator/base_estimator parameter-name transition."""
    signature = inspect.signature(CalibratedClassifierCV)
    kwargs = {
        "method": "sigmoid",
        "cv": cv_splits,
        "ensemble": True,
    }
    if "estimator" in signature.parameters:
        kwargs["estimator"] = clone(base_estimator)
    elif "base_estimator" in signature.parameters:
        kwargs["base_estimator"] = clone(base_estimator)
    else:
        raise RuntimeError(
            "This scikit-learn version's CalibratedClassifierCV API is unsupported. "
            f"Constructor signature: {signature}"
        )
    return CalibratedClassifierCV(**kwargs)


def get_positive_probability(model: Any, X: np.ndarray) -> np.ndarray:
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError(f"Model has no packet_error=1 class. classes_={classes}")
    result = model.predict_proba(X)[:, classes.index(1)]
    if not np.isfinite(result).all():
        raise ValueError("Model returned NaN or infinite probabilities.")
    return np.clip(result, 0.0, 1.0)


def make_splits(X, y, groups, n_splits: int, seed: int):
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    splits = list(splitter.split(X, y, groups))
    for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
        train_groups = set(groups[train_idx])
        valid_groups = set(groups[valid_idx])
        overlap = train_groups.intersection(valid_groups)
        if overlap:
            raise RuntimeError(
                f"Group leakage in fold {fold}: {len(overlap)} groups overlap."
            )
        if len(np.unique(y[train_idx])) != 2:
            raise ValueError(f"Fold {fold} training partition lacks one class.")
        if len(np.unique(y[valid_idx])) != 2:
            raise ValueError(f"Fold {fold} validation partition lacks one class.")
    return splits


def calibration_bins(modulation: str, y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    ids = np.digitize(p, edges[1:-1], right=False)
    rows = []
    for bin_id in range(N_BINS):
        mask = ids == bin_id
        if mask.any():
            rows.append(
                {
                    "modulation": modulation,
                    "probability_bin": bin_id + 1,
                    "samples": int(mask.sum()),
                    "mean_predicted_per": float(p[mask].mean()),
                    "observed_per": float(y[mask].mean()),
                    "observed_minus_predicted": float(y[mask].mean() - p[mask].mean()),
                }
            )
    return pd.DataFrame(rows)


def metric_row(
    modulation: str,
    y: np.ndarray,
    raw_p: np.ndarray,
    calibrated_p: np.ndarray,
) -> dict:
    raw_clipped = np.clip(raw_p, 1e-7, 1.0 - 1e-7)
    cal_clipped = np.clip(calibrated_p, 1e-7, 1.0 - 1e-7)
    raw_class = (raw_p >= 0.5).astype(int)
    cal_class = (calibrated_p >= 0.5).astype(int)

    return {
        "modulation": modulation,
        "samples": int(len(y)),
        "observed_per": float(y.mean()),
        "raw_mean_predicted_per": float(raw_p.mean()),
        "calibrated_mean_predicted_per": float(calibrated_p.mean()),
        "raw_brier": float(brier_score_loss(y, raw_p)),
        "calibrated_brier": float(brier_score_loss(y, calibrated_p)),
        "raw_log_loss": float(log_loss(y, raw_clipped, labels=[0, 1])),
        "calibrated_log_loss": float(log_loss(y, cal_clipped, labels=[0, 1])),
        "raw_roc_auc": float(roc_auc_score(y, raw_p)),
        "calibrated_roc_auc": float(roc_auc_score(y, calibrated_p)),
        "raw_balanced_accuracy_at_0_5": float(
            balanced_accuracy_score(y, raw_class)
        ),
        "calibrated_balanced_accuracy_at_0_5": float(
            balanced_accuracy_score(y, cal_class)
        ),
        "calibrated_precision_at_0_5": float(
            precision_score(y, cal_class, zero_division=0)
        ),
        "calibrated_recall_at_0_5": float(
            recall_score(y, cal_class, zero_division=0)
        ),
        "calibrated_f1_at_0_5": float(
            f1_score(y, cal_class, zero_division=0)
        ),
        "brier_improvement_positive_is_better": float(
            brier_score_loss(y, raw_p) - brier_score_loss(y, calibrated_p)
        ),
        "log_loss_improvement_positive_is_better": float(
            log_loss(y, raw_clipped, labels=[0, 1])
            - log_loss(y, cal_clipped, labels=[0, 1])
        ),
    }


def main() -> None:
    print("=" * 78)
    print("EXPERIMENT 34 — GROUP-AWARE SIGMOID CALIBRATION")
    print("=" * 78)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training dataset not found: {DATA_PATH}")
    if not OLD_BUNDLE_PATH.exists():
        raise FileNotFoundError(f"Experiment32 model bundle not found: {OLD_BUNDLE_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA_PATH)
    old_bundle = joblib.load(OLD_BUNDLE_PATH)

    if not isinstance(old_bundle, dict):
        raise TypeError("Experiment32 model bundle must be a dictionary.")

    features = old_bundle.get("features")
    old_models = old_bundle.get("models")
    if not features or not isinstance(old_models, dict):
        raise ValueError(
            "Unexpected Experiment32 model-bundle structure. "
            f"Top-level keys: {list(old_bundle.keys())}"
        )

    required = list(features) + ["channel_id", "modulation", "packet_error", "snr_ebn0_db"]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"Training dataset is missing columns: {missing}")

    # Work only with the exact features used by the existing model bundle.
    numeric_features = data[features].apply(pd.to_numeric, errors="coerce")
    if numeric_features.isna().any().any():
        bad_cols = numeric_features.columns[numeric_features.isna().any()].tolist()
        raise ValueError(f"Missing/non-numeric feature values in columns: {bad_cols}")
    if not np.isfinite(numeric_features.to_numpy(dtype=float)).all():
        raise ValueError("Feature matrix contains infinite values.")

    all_outer_predictions = []
    all_bin_tables = []
    all_snr_tables = []
    summary_rows = []

    print(f"Rows: {len(data):,}")
    print(f"Channels: {data['channel_id'].nunique():,}")
    print(f"Features: {len(features)}")
    print(
        f"Nested CV: {OUTER_FOLDS} outer folds x {INNER_FOLDS} inner folds; "
        "all splits grouped by channel_id"
    )

    updated_bundle = dict(old_bundle)
    updated_models = dict(old_models)
    updated_bundle["models"] = updated_models

    for modulation in MODULATIONS:
        print("\n" + "-" * 78)
        print(f"MODULATION: {modulation}")
        print("-" * 78)

        if modulation not in old_models:
            raise KeyError(f"Modulation {modulation} is absent from the saved bundle.")

        part = data.loc[data["modulation"].astype(str) == modulation].copy()
        X = part[features].to_numpy(dtype=float)
        y = pd.to_numeric(part["packet_error"], errors="raise").to_numpy(dtype=int)
        groups = part["channel_id"].to_numpy()
        snr_values = pd.to_numeric(part["snr_ebn0_db"], errors="raise").to_numpy()

        if set(np.unique(y)) != {0, 1}:
            raise ValueError(
                f"{modulation}: packet_error labels must contain both 0 and 1."
            )

        saved_info = old_models[modulation]
        if "packet_error_classifier" not in saved_info:
            raise KeyError(
                f"{modulation} model entry lacks 'packet_error_classifier'. "
                f"Keys: {list(saved_info.keys())}"
            )
        base_model = saved_info["packet_error_classifier"]

        raw_oof = np.full(len(y), np.nan, dtype=float)
        calibrated_oof = np.full(len(y), np.nan, dtype=float)
        outer_fold_ids = np.full(len(y), -1, dtype=int)

        outer_splits = make_splits(
            X, y, groups, OUTER_FOLDS, RANDOM_STATE
        )

        for outer_fold, (outer_train_idx, outer_valid_idx) in enumerate(
            outer_splits, start=1
        ):
            X_train, y_train = X[outer_train_idx], y[outer_train_idx]
            g_train = groups[outer_train_idx]
            X_valid = X[outer_valid_idx]

            # Raw baseline trained only on outer-training channels.
            raw_model = clone(base_model)
            raw_model.fit(X_train, y_train)
            raw_p = get_positive_probability(raw_model, X_valid)

            # Calibrator's inner held-out predictions are formed only from
            # outer-training groups. Outer-validation groups are never seen.
            inner_splits = make_splits(
                X_train,
                y_train,
                g_train,
                INNER_FOLDS,
                RANDOM_STATE + outer_fold,
            )
            calibrated_model = make_calibrator(base_model, inner_splits)
            calibrated_model.fit(X_train, y_train)
            calibrated_p = get_positive_probability(calibrated_model, X_valid)

            raw_oof[outer_valid_idx] = raw_p
            calibrated_oof[outer_valid_idx] = calibrated_p
            outer_fold_ids[outer_valid_idx] = outer_fold

            train_groups = len(np.unique(g_train))
            valid_groups = len(np.unique(groups[outer_valid_idx]))
            print(
                f"Outer fold {outer_fold}/{OUTER_FOLDS}: "
                f"train_channels={train_groups:3d}, "
                f"valid_channels={valid_groups:3d}, "
                f"raw_mean={raw_p.mean():.4f}, "
                f"calibrated_mean={calibrated_p.mean():.4f}, "
                f"actual_PER={y[outer_valid_idx].mean():.4f}"
            )

        if (
            np.isnan(raw_oof).any()
            or np.isnan(calibrated_oof).any()
            or (outer_fold_ids < 0).any()
        ):
            raise RuntimeError(f"{modulation}: incomplete outer out-of-fold predictions.")

        row = metric_row(modulation, y, raw_oof, calibrated_oof)
        summary_rows.append(row)

        print("\nNested grouped out-of-fold comparison")
        print(f"  Actual PER          : {row['observed_per']:.4f}")
        print(f"  Raw mean predicted  : {row['raw_mean_predicted_per']:.4f}")
        print(f"  Calibrated mean     : {row['calibrated_mean_predicted_per']:.4f}")
        print(
            f"  Brier raw/calibrated: {row['raw_brier']:.4f} / "
            f"{row['calibrated_brier']:.4f}"
        )
        print(
            f"  Log loss raw/calibrated: {row['raw_log_loss']:.4f} / "
            f"{row['calibrated_log_loss']:.4f}"
        )
        print(
            f"  ROC-AUC raw/calibrated: {row['raw_roc_auc']:.4f} / "
            f"{row['calibrated_roc_auc']:.4f}"
        )

        oof_frame = pd.DataFrame(
            {
                "channel_id": groups,
                "snr_ebn0_db": snr_values,
                "modulation": modulation,
                "packet_error": y,
                "outer_fold": outer_fold_ids,
                "raw_oof_probability": raw_oof,
                "calibrated_oof_probability": calibrated_oof,
            }
        )
        all_outer_predictions.append(oof_frame)
        all_bin_tables.append(
            calibration_bins(modulation, y, raw_oof).assign(model_type="raw")
        )
        all_bin_tables.append(
            calibration_bins(modulation, y, calibrated_oof).assign(
                model_type="sigmoid_calibrated"
            )
        )

        # SNR-specific calibration view: aggregate predictions and outcomes
        # over the grouped outer OOF results.
        snr_frame = oof_frame.groupby("snr_ebn0_db", as_index=False).agg(
            samples=("packet_error", "size"),
            observed_per=("packet_error", "mean"),
            raw_mean_predicted_per=("raw_oof_probability", "mean"),
            calibrated_mean_predicted_per=("calibrated_oof_probability", "mean"),
        )
        snr_frame.insert(0, "modulation", modulation)
        all_snr_tables.append(snr_frame)

        # Final deployment model: grouped-CV calibrated ensemble trained using
        # all labelled rows. The saved object exposes predict_proba just like RF.
        final_splits = make_splits(
            X, y, groups, FINAL_FOLDS, RANDOM_STATE + 1000
        )
        final_calibrated_model = make_calibrator(base_model, final_splits)
        final_calibrated_model.fit(X, y)

        new_info = dict(saved_info)
        new_info["packet_error_classifier"] = final_calibrated_model
        updated_models[modulation] = new_info

        print(
            f"  Final deployment calibrator fitted on {len(y):,} rows "
            f"across {len(np.unique(groups)):,} channel groups."
        )

    # Preserve model-bundle metadata while clearly declaring that additive
    # residual offsets must no longer be added to calibrated probabilities.
    updated_bundle["packet_error_probability_calibration_offsets"] = {
        modulation: 0.0 for modulation in MODULATIONS
    }
    updated_bundle["probability_calibration_method"] = "sigmoid"
    updated_bundle["probability_calibration_cv"] = {
        "splitter": "StratifiedGroupKFold",
        "group_column": "channel_id",
        "folds": FINAL_FOLDS,
        "random_state": RANDOM_STATE + 1000,
        "ensemble": True,
    }
    updated_bundle["calibration_note"] = (
        "packet_error_classifier is now a CalibratedClassifierCV object. "
        "Its predict_proba output is sigmoid-calibrated. Do not add the old "
        "Experiment32 residual quantile offsets."
    )

    metrics = pd.DataFrame(summary_rows)
    predictions = pd.concat(all_outer_predictions, ignore_index=True)
    bins = pd.concat(all_bin_tables, ignore_index=True)
    by_snr = pd.concat(all_snr_tables, ignore_index=True)

    bundle_path = OUT_DIR / "experiment34_calibrated_model_bundle.joblib"
    metrics_path = OUT_DIR / "experiment34_nested_grouped_metrics.csv"
    predictions_path = OUT_DIR / "experiment34_nested_oof_predictions.csv"
    bins_path = OUT_DIR / "experiment34_calibration_bins.csv"
    snr_path = OUT_DIR / "experiment34_metrics_by_snr.csv"
    summary_path = OUT_DIR / "experiment34_summary.json"

    joblib.dump(updated_bundle, bundle_path)
    metrics.to_csv(metrics_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    bins.to_csv(bins_path, index=False)
    by_snr.to_csv(snr_path, index=False)

    summary = {
        "method": "Nested grouped cross-validation with sigmoid calibration",
        "outer_folds": OUTER_FOLDS,
        "inner_folds": INNER_FOLDS,
        "final_deployment_folds": FINAL_FOLDS,
        "group_column": "channel_id",
        "metrics": metrics.to_dict(orient="records"),
        "model_bundle": str(bundle_path.relative_to(ROOT)),
        "important_note": (
            "The outer-fold predictions are the evaluation results. The final "
            "deployment bundle is then fitted on all available labelled data. "
            "The original Experiment32 bundle was not modified."
        ),
    }
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, default=float)

    print("\n" + "=" * 78)
    print("FINAL NESTED GROUPED VALIDATION")
    print("=" * 78)
    cols = [
        "modulation",
        "observed_per",
        "raw_mean_predicted_per",
        "calibrated_mean_predicted_per",
        "raw_brier",
        "calibrated_brier",
        "raw_log_loss",
        "calibrated_log_loss",
        "raw_roc_auc",
        "calibrated_roc_auc",
    ]
    print(metrics[cols].round(4).to_string(index=False))

    print("\nSaved outputs:")
    for path in [
        bundle_path,
        metrics_path,
        predictions_path,
        bins_path,
        snr_path,
        summary_path,
    ]:
        print(f"  {path.relative_to(ROOT)}")

    print("\nIMPORTANT NEXT STEP")
    print("The original Experiment32 bundle is unchanged.")
    print("To test the calibrated model, change Experiment33's model-bundle path to:")
    print("  outputs/experiment34/experiment34_calibrated_model_bundle.joblib")
    print("Do not change the PER target yet.")
    print("\nEXPERIMENT 34 COMPLETE")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nEXPERIMENT 34 FAILED")
        print(f"{type(exc).__name__}: {exc}")
        print("Original Experiment32 model files were not overwritten.")
        raise
