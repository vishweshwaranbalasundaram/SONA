"""Independent diagnostics and seed-held-out calibration for the OFDM PER model.

Evaluation is built from the opportunity table (one row per seed/channel/SNR),
never from threshold-expanded adaptive decisions. Calibration estimates use
rotating leave-one-seed-out folds; uncertainty resamples channel clusters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = ROOT / "outputs/sona/ofdm_independent_validation_opportunities.csv"
OUTPUT_DIR = ROOT / "outputs/sona"
MODULATIONS = ("BPSK", "QPSK", "16QAM")
CONFUSION_THRESHOLDS = (0.10, 0.20, 0.30, 0.50)
ECE_BINS = 10
BOOTSTRAP_REPLICATES = 300
CALIBRATORS_FILE = "ofdm_per_calibrators.joblib"


def extract_evaluation_dataset(opportunities: pd.DataFrame) -> pd.DataFrame:
    """Return one row per underlying condition and modulation.

    The five threshold-expanded controller rows are deliberately not inputs.
    """
    keys = ["random_seed", "channel_id", "snr_ebn0_db"]
    missing = set(keys) - set(opportunities.columns)
    for modulation in MODULATIONS:
        missing |= {
            f"predicted_per_{modulation}",
            f"actual_packet_error_{modulation}",
        } - set(opportunities.columns)
    if missing:
        raise ValueError(f"Opportunity table is missing columns: {sorted(missing)}")
    if opportunities.empty:
        raise ValueError("Opportunity table is empty.")
    if opportunities.duplicated(keys).any():
        raise ValueError("Opportunity rows must be unique by seed, channel, and SNR.")

    frames = []
    for modulation in MODULATIONS:
        frame = opportunities[keys].copy()
        frame["modulation"] = modulation
        frame["predicted_per"] = pd.to_numeric(
            opportunities[f"predicted_per_{modulation}"], errors="raise"
        ).to_numpy()
        frame["actual_packet_error"] = pd.to_numeric(
            opportunities[f"actual_packet_error_{modulation}"], errors="raise"
        ).to_numpy()
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    validate_probabilities(result["predicted_per"].to_numpy())
    labels = result["actual_packet_error"].to_numpy()
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Actual packet-error outcomes must be binary.")
    if result.duplicated(keys + ["modulation"]).any():
        raise ValueError("Extracted evaluation rows are not unique.")
    return result


def validate_probabilities(probabilities) -> np.ndarray:
    values = np.asarray(probabilities, dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Predicted probabilities must be finite and non-empty.")
    if ((values < 0.0) | (values > 1.0)).any():
        raise ValueError("Predicted probabilities must be within [0, 1].")
    return values


def _ece(labels: np.ndarray, probabilities: np.ndarray, bins: int = ECE_BINS):
    if bins < 1:
        raise ValueError("bins must be positive.")
    idx = np.minimum((probabilities * bins).astype(int), bins - 1)
    error = 0.0
    records = []
    for bin_index in range(bins):
        mask = idx == bin_index
        count = int(mask.sum())
        if not count:
            continue
        confidence = float(probabilities[mask].mean())
        observed = float(labels[mask].mean())
        error += count / len(labels) * abs(confidence - observed)
        records.append({
            "bin_index": bin_index,
            "bin_lower": bin_index / bins,
            "bin_upper": (bin_index + 1) / bins,
            "count": count,
            "mean_predicted_per": confidence,
            "observed_per": observed,
        })
    return float(error), records


def _new_logistic_regression():
    # sklearn renamed inverse regularization strength from C to alpha in 1.8.
    try:
        return LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=2000)
    except TypeError:  # compatibility with sklearn <= 1.7
        return LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)


def _calibration_intercept_slope(labels, probabilities):
    """Logistic recalibration: logit(observed odds)=intercept+slope*logit(p)."""
    if len(np.unique(labels)) < 2 or len(labels) < 20:
        return float("nan"), float("nan")
    eps = 1e-6
    logits = np.log(np.clip(probabilities, eps, 1 - eps) / np.clip(1 - probabilities, eps, 1 - eps))
    if np.std(logits) < 1e-10:
        return float("nan"), float("nan")
    try:
        model = _new_logistic_regression()
        model.fit(logits.reshape(-1, 1), labels)
        return float(model.intercept_[0]), float(model.coef_[0, 0])
    except (ValueError, FloatingPointError):
        return float("nan"), float("nan")


def calculate_metrics(labels, probabilities, threshold: float = 0.5) -> dict:
    y = np.asarray(labels, dtype=int)
    p = validate_probabilities(probabilities)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or not len(y):
        raise ValueError("Labels and probabilities must be non-empty matching vectors.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary.")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1.")
    pred = (p >= threshold).astype(int)
    both_classes = len(np.unique(y)) == 2
    intercept, slope = _calibration_intercept_slope(y, p)
    ece, _ = _ece(y, p)
    return {
        "n_packets": int(len(y)),
        "error_count": int(y.sum()),
        "error_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)) if both_classes else float("nan"),
        "pr_auc_average_precision": float(average_precision_score(y, p)) if both_classes else float("nan"),
        "brier_score": float(np.mean((p - y) ** 2)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "decision_threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "ece_10_uniform_bins": ece,
    }


def _fit_platt(train_y, train_p, test_p):
    eps = 1e-6
    train_logits = np.log(np.clip(train_p, eps, 1 - eps) / np.clip(1 - train_p, eps, 1 - eps))
    test_logits = np.log(np.clip(test_p, eps, 1 - eps) / np.clip(1 - test_p, eps, 1 - eps))
    model = _new_logistic_regression()
    model.fit(train_logits.reshape(-1, 1), train_y)
    return model.predict_proba(test_logits.reshape(-1, 1))[:, 1], model


def seed_held_out_calibration(dataset: pd.DataFrame):
    """Generate OOF Platt and isotonic probabilities, holding out whole seeds."""
    seeds = sorted(dataset["random_seed"].unique().tolist())
    if len(seeds) < 3:
        raise ValueError("Seed-held-out calibration requires at least three random seeds.")
    calibrated = dataset.copy()
    calibrated["platt_oof_per"] = np.nan
    calibrated["isotonic_oof_per"] = np.nan
    fold_records = []
    for modulation in MODULATIONS:
        mod_mask = calibrated["modulation"] == modulation
        for held_seed in seeds:
            hold = mod_mask & (calibrated["random_seed"] == held_seed)
            train = mod_mask & (calibrated["random_seed"] != held_seed)
            train_y = calibrated.loc[train, "actual_packet_error"].to_numpy(dtype=int)
            train_p = calibrated.loc[train, "predicted_per"].to_numpy(dtype=float)
            test_p = calibrated.loc[hold, "predicted_per"].to_numpy(dtype=float)
            if len(np.unique(train_y)) < 2:
                raise ValueError(f"Calibration training fold lacks both classes: {modulation}, seed {held_seed}")
            platt, _ = _fit_platt(train_y, train_p, test_p)
            isotonic_model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            isotonic_model.fit(train_p, train_y)
            iso = isotonic_model.predict(test_p)
            calibrated.loc[hold, "platt_oof_per"] = platt
            calibrated.loc[hold, "isotonic_oof_per"] = iso
            fold_records.append({
                "modulation": modulation, "held_out_seed": int(held_seed),
                "train_seeds": [int(seed) for seed in seeds if seed != held_seed],
                "train_samples": int(train.sum()), "test_samples": int(hold.sum()),
            })
    if calibrated[["platt_oof_per", "isotonic_oof_per"]].isna().any().any():
        raise RuntimeError("Seed-held-out calibration did not predict every row.")
    return calibrated, fold_records


def _metric_rows(dataset, score_columns, group_snr=False):
    group_columns = ["modulation"] + (["snr_ebn0_db"] if group_snr else [])
    rows = []
    for keys, group in dataset.groupby(group_columns, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        for method, column in score_columns.items():
            metrics = calculate_metrics(group["actual_packet_error"], group[column])
            metrics["n_channel_clusters"] = int(group[["random_seed", "channel_id"]].drop_duplicates().shape[0])
            rows.append({**dict(zip(group_columns, keys)), "method": method, **metrics})
    return pd.DataFrame(rows)


def _cluster_bootstrap_ci(group: pd.DataFrame, score_col: str, replicates: int, seed: int):
    """Percentile intervals by resampling (seed,channel) clusters, keeping SNR rows together."""
    rng = np.random.default_rng(seed)
    clusters = [g for _, g in group.groupby(["random_seed", "channel_id"], sort=False)]
    if len(clusters) < 2:
        return {metric: (float("nan"), float("nan")) for metric in ("roc_auc", "brier_score", "ece_10_uniform_bins")}
    values = {metric: [] for metric in ("roc_auc", "brier_score", "ece_10_uniform_bins")}
    for _ in range(replicates):
        chosen = rng.integers(0, len(clusters), size=len(clusters))
        sample = pd.concat([clusters[index] for index in chosen], ignore_index=True)
        y = sample["actual_packet_error"].to_numpy(dtype=int)
        p = sample[score_col].to_numpy(dtype=float)
        if len(np.unique(y)) == 2:
            values["roc_auc"].append(float(roc_auc_score(y, p)))
        values["brier_score"].append(float(np.mean((p - y) ** 2)))
        values["ece_10_uniform_bins"].append(_ece(y, p)[0])
    return {
        name: tuple(np.quantile(items, [0.025, 0.975]).tolist()) if items else (float("nan"), float("nan"))
        for name, items in values.items()
    }


def _paired_brier_improvement_ci(group, calibrated_column, replicates, seed):
    """Cluster bootstrap of baseline Brier minus calibrated Brier, paired per channel."""
    rng = np.random.default_rng(seed)
    clusters = [g for _, g in group.groupby(["random_seed", "channel_id"], sort=False)]
    differences = []
    for _ in range(replicates):
        chosen = rng.integers(0, len(clusters), size=len(clusters))
        sample = pd.concat([clusters[index] for index in chosen], ignore_index=True)
        y = sample.actual_packet_error.to_numpy(dtype=float)
        baseline = sample.predicted_per.to_numpy(dtype=float)
        calibrated = sample[calibrated_column].to_numpy(dtype=float)
        differences.append(float(np.mean((baseline - y) ** 2) - np.mean((calibrated - y) ** 2)))
    if not differences:
        return float("nan"), float("nan")
    return tuple(np.quantile(differences, [0.025, 0.975]).tolist())


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    return value


def run_diagnostics(
    input_csv: str | Path = DEFAULT_INPUT,
    output_dir: str | Path = OUTPUT_DIR,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
):
    if bootstrap_replicates < 0:
        raise ValueError("bootstrap_replicates cannot be negative.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    opportunity_table = pd.read_csv(input_csv)
    data = extract_evaluation_dataset(opportunity_table)
    oof, folds = seed_held_out_calibration(data)
    methods = {
        "random_forest": "predicted_per",
        "platt_seed_held_out": "platt_oof_per",
        "isotonic_seed_held_out": "isotonic_oof_per",
    }
    overall = _metric_rows(oof, methods)
    by_snr = _metric_rows(oof, methods, group_snr=True)
    snr_ci_rows = []
    for mod_index, modulation in enumerate(MODULATIONS):
        for snr_index, snr in enumerate(sorted(oof.snr_ebn0_db.unique())):
            group = oof[(oof.modulation == modulation) & (oof.snr_ebn0_db == snr)]
            for method_index, (method, column) in enumerate(methods.items()):
                intervals = _cluster_bootstrap_ci(
                    group, column, bootstrap_replicates,
                    22000 + mod_index * 1000 + snr_index * 31 + method_index,
                )
                snr_ci_rows.append({
                    "modulation": modulation, "snr_ebn0_db": float(snr), "method": method,
                    **{f"ci_low_{name}": bounds[0] for name, bounds in intervals.items()},
                    **{f"ci_high_{name}": bounds[1] for name, bounds in intervals.items()},
                })
    by_snr = by_snr.merge(pd.DataFrame(snr_ci_rows), on=["modulation", "snr_ebn0_db", "method"], how="left")
    comparisons = overall.copy()
    comparisons["calibration_improved_brier_vs_rf"] = False
    for modulation in MODULATIONS:
        base = comparisons[(comparisons.modulation == modulation) & (comparisons.method == "random_forest")]["brier_score"].iloc[0]
        for idx in comparisons.index[comparisons.modulation == modulation]:
            method = comparisons.loc[idx, "method"]
            improvement = (base - comparisons.loc[idx, "brier_score"]) / base if base > 0 else 0.0
            comparisons.loc[idx, "relative_brier_improvement_vs_rf"] = improvement
            comparisons.loc[idx, "calibration_improved_brier_vs_rf"] = bool(method != "random_forest" and improvement >= 0.02)

    # Paired cluster bootstrap makes the comparison respect shared channel/SNR observations.
    for mod_index, modulation in enumerate(MODULATIONS):
        group = oof[oof.modulation == modulation]
        for method, column in (("platt_seed_held_out", "platt_oof_per"),
                               ("isotonic_seed_held_out", "isotonic_oof_per")):
            low, high = _paired_brier_improvement_ci(
                group, column, bootstrap_replicates, 14000 + 31 * mod_index
            )
            mask = (comparisons.modulation == modulation) & (comparisons.method == method)
            comparisons.loc[mask, "brier_improvement_ci_low"] = low
            comparisons.loc[mask, "brier_improvement_ci_high"] = high
            base_row = comparisons[(comparisons.modulation == modulation) & (comparisons.method == "random_forest")].iloc[0]
            cal_row = comparisons[mask].iloc[0]
            relative = float(cal_row.relative_brier_improvement_vs_rf)
            comparisons.loc[mask, "calibration_improved_brier_vs_rf"] = bool(
                relative >= 0.02
                and low > 0
                and cal_row.log_loss <= base_row.log_loss * 1.01
            )

    confusion_rows = []
    for modulation in MODULATIONS:
        group = oof[oof.modulation == modulation]
        y = group.actual_packet_error.to_numpy(dtype=int)
        for method, column in methods.items():
            p = group[column].to_numpy(dtype=float)
            for threshold in CONFUSION_THRESHOLDS:
                tn, fp, fn, tp = confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel()
                confusion_rows.append({
                    "modulation": modulation, "method": method,
                    "threshold": threshold, "true_negative": int(tn),
                    "false_positive": int(fp), "false_negative": int(fn),
                    "true_positive": int(tp),
                })
    confusion = pd.DataFrame(confusion_rows)

    reliability_rows = []
    for modulation in MODULATIONS:
        group = oof[oof.modulation == modulation]
        y = group.actual_packet_error.to_numpy(dtype=int)
        for method, column in methods.items():
            _, bins = _ece(y, group[column].to_numpy(dtype=float))
            reliability_rows.extend({"modulation": modulation, "method": method, **row} for row in bins)
    reliability = pd.DataFrame(reliability_rows)

    curve_rows = []
    for modulation in MODULATIONS:
        group = oof[oof.modulation == modulation]
        y = group.actual_packet_error.to_numpy(dtype=int)
        if len(np.unique(y)) < 2:
            continue
        for method, column in methods.items():
            p = group[column].to_numpy(dtype=float)
            fpr, tpr, roc_thresholds = roc_curve(y, p)
            curve_rows.extend({"modulation": modulation, "method": method,
                               "curve": "ROC", "x": float(x), "y": float(yy),
                               "threshold": float(t)}
                              for x, yy, t in zip(fpr, tpr, roc_thresholds))
            precision, recall, pr_thresholds = precision_recall_curve(y, p)
            thresholds = np.r_[pr_thresholds, np.nan]
            curve_rows.extend({"modulation": modulation, "method": method,
                               "curve": "PR", "x": float(x), "y": float(yy),
                               "threshold": float(t) if np.isfinite(t) else None}
                              for x, yy, t in zip(recall, precision, thresholds))
    curves = pd.DataFrame(curve_rows)

    ci_records = []
    for mod_index, modulation in enumerate(MODULATIONS):
        group = oof[oof.modulation == modulation]
        for method, column in methods.items():
            intervals = _cluster_bootstrap_ci(group, column, bootstrap_replicates, 8000 + mod_index * 17)
            for metric, (low, high) in intervals.items():
                ci_records.append({"modulation": modulation, "method": method,
                                   "metric": metric, "ci_low": low, "ci_high": high,
                                   "bootstrap_unit": "(random_seed, channel_id) cluster"})
    cluster_ci = pd.DataFrame(ci_records)
    if len(cluster_ci):
        ci_pivot = cluster_ci.pivot(
            index=["modulation", "method"], columns="metric", values=["ci_low", "ci_high"]
        ).reset_index()
        ci_pivot.columns = [
            "_".join(str(part) for part in col if part) if isinstance(col, tuple) else col
            for col in ci_pivot.columns
        ]
        overall = overall.merge(ci_pivot, on=["modulation", "method"], how="left")

    oof_path = output / "ofdm_per_calibration_oof_predictions.csv"
    metrics_path = output / "ofdm_per_model_metrics.csv"
    snr_path = output / "ofdm_per_model_metrics_by_snr.csv"
    comparison_path = output / "ofdm_per_calibration_comparison.csv"
    reliability_path = output / "ofdm_per_reliability_diagram_data.csv"
    confusion_path = output / "ofdm_per_confusion_matrices.csv"
    ci_path = output / "ofdm_per_cluster_confidence_intervals.csv"
    curves_path = output / "ofdm_per_roc_pr_curve_data.csv"
    oof.to_csv(oof_path, index=False)
    overall.to_csv(metrics_path, index=False)
    by_snr.to_csv(snr_path, index=False)
    comparisons.to_csv(comparison_path, index=False)
    reliability.to_csv(reliability_path, index=False)
    confusion.to_csv(confusion_path, index=False)
    cluster_ci.to_csv(ci_path, index=False)
    curves.to_csv(curves_path, index=False)

    # Diagnostic plots use actual independent observations and seed-held-out calibrated scores.
    for modulation in MODULATIONS:
        group = oof[oof.modulation == modulation]
        y = group.actual_packet_error.to_numpy(dtype=int)
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        for method, column in methods.items():
            p = group[column].to_numpy(dtype=float)
            bins = reliability[reliability.modulation.eq(modulation) & reliability.method.eq(method)]
            axes[0].plot(bins.mean_predicted_per, bins.observed_per, marker="o", label=method)
            if len(np.unique(y)) == 2:
                fpr, tpr, _ = roc_curve(y, p)
                axes[1].plot(fpr, tpr, label=f"{method} (AUC {roc_auc_score(y,p):.3f})")
                precision, recall, _ = precision_recall_curve(y, p)
                axes[2].plot(recall, precision, label=f"{method} (AP {average_precision_score(y,p):.3f})")
        axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
        axes[0].set(title=f"{modulation}: reliability diagram", xlabel="Predicted PER", ylabel="Observed PER")
        axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5)
        axes[1].set(title=f"{modulation}: ROC", xlabel="False positive rate", ylabel="True positive rate")
        axes[2].set(title=f"{modulation}: precision-recall", xlabel="Recall", ylabel="Precision")
        for axis in axes:
            axis.grid(alpha=0.25)
            axis.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(output / f"ofdm_per_diagnostics_{modulation.lower()}.png", dpi=160)
        plt.close(fig)

    # Save calibrator artifact only if seed-held-out Brier improves by at least 2%.
    selected_methods = {}
    for modulation in MODULATIONS:
        rows = comparisons[(comparisons.modulation == modulation) & comparisons.method.isin(["platt_seed_held_out", "isotonic_seed_held_out"])]
        best = rows.sort_values("brier_score").iloc[0]
        if bool(best.calibration_improved_brier_vs_rf):
            selected_methods[modulation] = "platt" if best.method.startswith("platt") else "isotonic"
    artifact_path = None
    if selected_methods:
        import joblib
        calibrators = {}
        for modulation, kind in selected_methods.items():
            group = data[data.modulation == modulation]
            if kind == "platt":
                _, calibrator = _fit_platt(
                    group.actual_packet_error.to_numpy(dtype=int),
                    group.predicted_per.to_numpy(dtype=float),
                    group.predicted_per.to_numpy(dtype=float),
                )
            else:
                calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                calibrator.fit(group.predicted_per, group.actual_packet_error)
            calibrators[modulation] = calibrator
        artifact_path = output / CALIBRATORS_FILE
        joblib.dump({
            "calibrators": calibrators,
            "methods": selected_methods,
            "input": "Experiment 35 predicted_per probabilities",
            "fit_data": "all independent validation opportunities; OOF evidence is separately reported",
            "selection_rule": "retain only if seed-held-out Brier improves at least 2% vs original RF",
        }, artifact_path)

    report = {
        "analysis": "Independent Experiment 35 OFDM packet-error probability diagnostics",
        "input_csv": str(Path(input_csv)),
        "model_artifact": "outputs/experiment35/experiment35_raw_rf_no_offset_bundle.joblib",
        "model_artifact_sha256": hashlib.sha256(
            (ROOT / "outputs/experiment35/experiment35_raw_rf_no_offset_bundle.joblib").read_bytes()
        ).hexdigest(),
        "underlying_opportunity_rows": int(len(opportunity_table)),
        "evaluation_rows": int(len(data)),
        "policy_threshold_decisions_used": 0,
        "unique_seed_count": int(data.random_seed.nunique()),
        "unique_channel_clusters": int(data[["random_seed", "channel_id"]].drop_duplicates().shape[0]),
        "snr_points_db": sorted(float(x) for x in data.snr_ebn0_db.unique()),
        "effective_sample_size_note": "For each modulation n=540 packet observations, clustered into 90 seed/channel units with six repeated SNR observations per channel. Cluster bootstrap resamples the 90 channel units and retains their full SNR blocks.",
        "ece_method": f"Expected calibration error with {ECE_BINS} fixed-width bins over [0,1]; final bin includes probability 1. Empty bins omitted.",
        "calibration_methodology": "Leave-one-random-seed-out cross-fitting. Each probability evaluated for a seed is calibrated only using the other seeds; Platt uses logistic regression on clipped probability logits and isotonic uses monotone regression.",
        "calibration_retention_rule": "Keep a calibration method only when seed-held-out relative Brier improvement is at least 2%, the paired channel-cluster 95% interval for Brier improvement excludes zero, and log loss is no more than 1% worse than the raw Random Forest.",
        "confidence_intervals": f"Percentile 95% cluster bootstrap intervals, {bootstrap_replicates} replicates, resampling (random_seed, channel_id) and preserving all SNR rows. These intervals reflect channel-cluster variability under this simulator.",
        "threshold_metrics": list(CONFUSION_THRESHOLDS),
        "folds": folds,
        "calibration_comparison": comparisons.to_dict(orient="records"),
        "overall_metrics": overall.to_dict(orient="records"),
        "metrics_by_snr": by_snr.to_dict(orient="records"),
        "confusion_matrices": confusion.to_dict(orient="records"),
        "reliability_diagram_data": reliability.to_dict(orient="records"),
        "calibrator_artifact": str(artifact_path) if artifact_path else None,
        "retained_calibration_methods": selected_methods,
        "ber_prediction_diagnostics": "Not calculated: independent validation artifacts contain actual BER but no genuine predicted BER values from the Experiment 35 regressor.",
        "caveats": [
            "The model predictions and actual outcomes are from a synthetic SISO frequency-selective OFDM simulator.",
            "The validation set contains three independent random seeds; seed-held-out scores therefore have only three folds.",
            "Calibration artifacts, if selected, are fitted on all independent opportunities after cross-fitted selection; reported scores remain the untouched held-out fold predictions.",
            "No policy-threshold-expanded rows were counted as independent model observations.",
        ],
    }
    report_path = output / "ofdm_per_model_diagnostics_report.json"
    report_path.write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False), encoding="utf-8")
    return {
        "dataset": data, "oof_predictions": oof, "metrics": overall,
        "metrics_by_snr": by_snr, "calibration_comparison": comparisons,
        "reliability_data": reliability, "confusion_matrices": confusion,
        "cluster_ci": cluster_ci, "report_path": report_path,
        "calibrator_artifact": artifact_path,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate and calibrate the SONA OFDM PER model.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    args = parser.parse_args()
    results = run_diagnostics(args.input, args.output_dir, args.bootstrap_replicates)
    print("Saved independent OFDM reliability diagnostics:", results["report_path"])
    print(results["metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
