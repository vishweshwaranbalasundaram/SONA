from pathlib import Path
import argparse
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

INPUT_CSV = ROOT / "outputs" / "sona" / "ofdm_policy_decisions.csv"
OUTPUT_DIR = ROOT / "outputs" / "sona"

DEFAULT_THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.30]
MODULATION_PRIORITY = ["16QAM", "QPSK", "BPSK"]
PAYLOAD_BITS = 256


def load_ofdm_policy_results(output_dir=None):
    """Load the saved OFDM policy analysis tables for reporting."""
    directory = Path(output_dir) if output_dir is not None else OUTPUT_DIR

    expected = {
        "policy_summary": "ofdm_policy_summary.csv",
        "policy_by_snr": "ofdm_policy_by_snr.csv",
        "threshold_summary": "ofdm_threshold_sensitivity_summary.csv",
        "threshold_by_snr": "ofdm_threshold_sensitivity_by_snr.csv",
        "threshold_decisions": "ofdm_threshold_sensitivity_decisions.csv",
    }

    missing = [name for name in expected.values() if not (directory / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing OFDM policy result(s) in {directory}: {missing}"
        )

    return {
        key: pd.read_csv(directory / filename)
        for key, filename in expected.items()
    }


def load_independent_validation_results(output_dir=None):
    """Load independent multi-seed OFDM validation reports."""
    directory = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    expected = {
        "adaptive_summary": "ofdm_independent_validation_adaptive_summary.csv",
        "adaptive_by_seed": "ofdm_independent_validation_by_seed.csv",
        "adaptive_by_snr": "ofdm_independent_validation_by_snr.csv",
        "adaptive_by_threshold": "ofdm_independent_validation_by_threshold.csv",
        "fixed_baselines": "ofdm_independent_validation_fixed_baselines.csv",
        "fixed_by_snr": "ofdm_independent_validation_fixed_by_snr.csv",
        "decisions": "ofdm_independent_validation_decisions.csv",
    }
    missing = [filename for filename in expected.values() if not (directory / filename).exists()]
    if missing:
        raise FileNotFoundError(
            f"Independent OFDM validation outputs are missing in {directory}: {missing}"
        )
    return {
        key: pd.read_csv(directory / filename)
        for key, filename in expected.items()
    }


def load_ofdm_model_diagnostics(output_dir=None):
    """Load saved independent PER diagnostics for Streamlit reporting."""
    directory = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    expected = {
        "metrics": "ofdm_per_model_metrics.csv",
        "metrics_by_snr": "ofdm_per_model_metrics_by_snr.csv",
        "calibration_comparison": "ofdm_per_calibration_comparison.csv",
        "reliability_data": "ofdm_per_reliability_diagram_data.csv",
        "confusion_matrices": "ofdm_per_confusion_matrices.csv",
        "curves": "ofdm_per_roc_pr_curve_data.csv",
        "oof_predictions": "ofdm_per_calibration_oof_predictions.csv",
    }
    missing = [filename for filename in expected.values() if not (directory / filename).is_file()]
    report_path = directory / "ofdm_per_model_diagnostics_report.json"
    if not report_path.is_file():
        missing.append(report_path.name)
    if missing:
        raise FileNotFoundError(f"OFDM reliability diagnostics missing in {directory}: {missing}")
    result = {key: pd.read_csv(directory / filename) for key, filename in expected.items()}
    import json
    result["report"] = json.loads(report_path.read_text(encoding="utf-8"))
    return result


def load_controller_v2_results(output_dir=None):
    """Load the fresh paired Controller 2.0 benchmark outputs."""
    directory = Path(output_dir) if output_dir is not None else OUTPUT_DIR / "controller_v2"
    expected = {
        "decisions": "ofdm_controller_v2_decisions.csv",
        "overall": "ofdm_controller_v2_summary.csv",
        "by_snr": "ofdm_controller_v2_by_snr.csv",
        "by_seed": "ofdm_controller_v2_by_seed.csv",
    }
    missing = [filename for filename in expected.values() if not (directory / filename).is_file()]
    report_path = directory / "ofdm_controller_v2_report.json"
    if not report_path.is_file():
        missing.append(report_path.name)
    if missing:
        raise FileNotFoundError(f"Controller 2.0 benchmark outputs missing in {directory}: {missing}")
    import json
    loaded = {key: pd.read_csv(directory / filename) for key, filename in expected.items()}
    loaded["report"] = json.loads(report_path.read_text(encoding="utf-8"))
    return loaded


def load_mobility_results(output_dir=None):
    directory = Path(output_dir) if output_dir is not None else OUTPUT_DIR / "mobility"
    files = {
        "decisions": "ofdm_mobility_decisions.csv",
        "summary": "ofdm_mobility_summary.csv",
        "by_snr": "ofdm_mobility_by_snr.csv",
        "by_seed": "ofdm_mobility_by_seed.csv",
        "prediction_metrics": "ofdm_channel_prediction_metrics.csv",
        "channel_statistics": "ofdm_mobility_channel_statistics.csv",
    }
    missing = [name for name in files.values() if not (directory / name).is_file()]
    report_path = directory / "ofdm_mobility_report.json"
    if not report_path.is_file():
        missing.append(report_path.name)
    if missing:
        raise FileNotFoundError(f"Mobility outputs missing in {directory}: {missing}")
    import json
    result = {key: pd.read_csv(directory / name) for key, name in files.items()}
    result["report"] = json.loads(report_path.read_text(encoding="utf-8"))
    return result


def load_mimo_results(output_dir=None):
    directory = Path(output_dir) if output_dir is not None else ROOT / "outputs" / "sona" / "mimo_2x2"
    files = {
        "packets": "mimo_2x2_packet_results.csv",
        "summary": "mimo_2x2_summary.csv",
        "by_snr": "mimo_2x2_by_snr.csv",
        "by_seed": "mimo_2x2_by_seed.csv",
    }
    missing = [name for name in files.values() if not (directory / name).is_file()]
    report_path = directory / "mimo_2x2_report.json"
    if not report_path.is_file():
        missing.append(report_path.name)
    if missing:
        raise FileNotFoundError(f"MIMO outputs missing in {directory}: {missing}")
    import json
    result = {key: pd.read_csv(directory / name) for key, name in files.items()}
    result["report"] = json.loads(report_path.read_text(encoding="utf-8"))
    return result


def load_beamforming_results(output_dir=None):
    directory = Path(output_dir) if output_dir is not None else ROOT / "outputs" / "sona" / "beamforming"
    files = {
        "packets": "beamforming_packet_results.csv",
        "summary": "beamforming_summary.csv",
        "by_snr": "beamforming_by_snr.csv",
        "by_seed": "beamforming_by_seed.csv",
    }
    missing = [name for name in files.values() if not (directory / name).is_file()]
    report_path = directory / "beamforming_report.json"
    if not report_path.is_file():
        missing.append(report_path.name)
    if missing:
        raise FileNotFoundError(f"Beamforming outputs missing in {directory}: {missing}")
    import json
    result = {key: pd.read_csv(directory / name) for key, name in files.items()}
    result["report"] = json.loads(report_path.read_text(encoding="utf-8"))
    return result


def load_multiuser_results(output_dir=None):
    directory = Path(output_dir) if output_dir is not None else ROOT / "outputs" / "sona" / "multiuser_ofdm"
    files = {
        "decisions": "multiuser_ofdm_resource_decisions.csv",
        "packets": "multiuser_ofdm_packet_results.csv",
        "summary": "multiuser_ofdm_summary.csv",
        "by_snr": "multiuser_ofdm_by_snr.csv",
        "by_seed": "multiuser_ofdm_by_seed.csv",
        "by_user": "multiuser_ofdm_by_user.csv",
    }
    missing = [name for name in files.values() if not (directory / name).is_file()]
    report_path = directory / "multiuser_ofdm_report.json"
    if not report_path.is_file():
        missing.append(report_path.name)
    if missing:
        raise FileNotFoundError(f"Multi-user OFDMA outputs missing in {directory}: {missing}")
    import json
    result = {key: pd.read_csv(directory / name) for key, name in files.items()}
    result["report"] = json.loads(report_path.read_text(encoding="utf-8"))
    return result


def select_modulation(row, threshold):
    """Choose the highest-rate modulation below the predicted PER limit."""
    for modulation in MODULATION_PRIORITY:
        predicted_per = float(row[f"predicted_per_{modulation}"])
        if predicted_per <= threshold:
            return modulation

    return None


def build_decisions(data, thresholds):
    """Build paired decisions using the existing fixed-modulation outcomes."""
    records = []

    for threshold in thresholds:
        for _, row in data.iterrows():
            selected = select_modulation(row, threshold)

            record = {
                "policy_threshold": threshold,
                "channel_id": int(row["channel_id"]),
                "snr_ebn0_db": float(row["snr_ebn0_db"]),
                "selected_modulation": selected or "OUTAGE",
                "outage": int(selected is None),
                "predicted_per_selected": None,
                "actual_per_selected": None,
                "success": 0,
                "attempts": 0,
                "channel_uses": 0,
            }

            if selected is not None:
                record.update({
                    "predicted_per_selected": float(
                        row[f"predicted_per_{selected}"]
                    ),
                    "actual_per_selected": float(
                        row[f"actual_per_{selected}"]
                    ),
                    "success": int(row[f"success_{selected}"]),
                    "attempts": int(row[f"attempts_{selected}"]),
                    "channel_uses": int(row[f"channel_uses_{selected}"]),
                })

            records.append(record)

    return pd.DataFrame(records)


def calculate_metrics(group, payload_bits):
    """Calculate policy metrics for a group of channel opportunities."""
    opportunities = len(group)
    transmitted = group[group["outage"] == 0]

    tx_count = len(transmitted)
    successful = int(transmitted["success"].sum())
    errors = int(transmitted["actual_per_selected"].sum()) if tx_count else 0
    total_channel_uses = int(transmitted["channel_uses"].sum())

    transmission_rate = tx_count / opportunities if opportunities else 0.0
    success_rate = successful / tx_count if tx_count else 0.0
    packet_error_rate = errors / tx_count if tx_count else float("nan")

    delivered_bits = successful * payload_bits

    return {
        "opportunities": opportunities,
        "transmissions": tx_count,
        "transmission_rate": transmission_rate,
        "outage_rate": 1.0 - transmission_rate,
        "packet_error_rate": packet_error_rate,
        "packet_success_rate": success_rate,
        "success_rate_per_opportunity": (
            successful / opportunities if opportunities else 0.0
        ),
        "delivered_bits_per_opportunity": (
            delivered_bits / opportunities if opportunities else 0.0
        ),
        "goodput_bits_per_channel_use": (
            delivered_bits / total_channel_uses
            if total_channel_uses else 0.0
        ),
        "mean_harq_attempts": (
            float(transmitted["attempts"].mean()) if tx_count else 0.0
        ),
        "mean_predicted_per_selected": (
            float(transmitted["predicted_per_selected"].mean())
            if tx_count else float("nan")
        ),
        "selected_BPSK": int(
            (group["selected_modulation"] == "BPSK").sum()
        ),
        "selected_QPSK": int(
            (group["selected_modulation"] == "QPSK").sum()
        ),
        "selected_16QAM": int(
            (group["selected_modulation"] == "16QAM").sum()
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="SONA OFDM policy threshold sensitivity analysis"
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=DEFAULT_THRESHOLDS,
        help="Predicted PER thresholds, between 0 and 1",
    )
    args = parser.parse_args()

    thresholds = sorted(set(args.thresholds))

    if not thresholds or any(t < 0 or t > 1 for t in thresholds):
        raise ValueError("Every threshold must be between 0 and 1.")

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Required evaluation CSV not found: {INPUT_CSV}"
        )

    print("SONA OFDM POLICY SENSITIVITY ANALYSIS")
    print("Input:", INPUT_CSV)

    data = pd.read_csv(INPUT_CSV)

    required_columns = [
        "channel_id",
        "snr_ebn0_db",
        "predicted_per_BPSK",
        "predicted_per_QPSK",
        "predicted_per_16QAM",
        "actual_per_BPSK",
        "actual_per_QPSK",
        "actual_per_16QAM",
        "success_BPSK",
        "success_QPSK",
        "success_16QAM",
        "attempts_BPSK",
        "attempts_QPSK",
        "attempts_16QAM",
        "channel_uses_BPSK",
        "channel_uses_QPSK",
        "channel_uses_16QAM",
    ]

    missing = [column for column in required_columns if column not in data]
    if missing:
        raise ValueError(f"Input CSV is missing columns: {missing}")

    if data.empty:
        raise ValueError("Input CSV contains no evaluation rows.")

    decisions = build_decisions(data, thresholds)

    summary_rows = []
    by_snr_rows = []

    for threshold in thresholds:
        threshold_data = decisions[
            decisions["policy_threshold"] == threshold
        ]

        metrics = calculate_metrics(threshold_data, PAYLOAD_BITS)
        summary_rows.append({
            "policy_threshold": threshold,
            **metrics,
        })

        for snr, snr_group in threshold_data.groupby("snr_ebn0_db"):
            snr_metrics = calculate_metrics(snr_group, PAYLOAD_BITS)
            by_snr_rows.append({
                "policy_threshold": threshold,
                "snr_ebn0_db": float(snr),
                **snr_metrics,
            })

    summary = pd.DataFrame(summary_rows)
    by_snr = pd.DataFrame(by_snr_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    decisions_path = OUTPUT_DIR / "ofdm_threshold_sensitivity_decisions.csv"
    summary_path = OUTPUT_DIR / "ofdm_threshold_sensitivity_summary.csv"
    by_snr_path = OUTPUT_DIR / "ofdm_threshold_sensitivity_by_snr.csv"
    report_path = OUTPUT_DIR / "ofdm_threshold_sensitivity_report.json"

    decisions.to_csv(decisions_path, index=False)
    summary.to_csv(summary_path, index=False)
    by_snr.to_csv(by_snr_path, index=False)

    report = {
        "analysis": "SONA OFDM policy threshold sensitivity",
        "input_file": str(INPUT_CSV),
        "opportunities_per_threshold": int(len(data)),
        "payload_bits_per_successful_packet": PAYLOAD_BITS,
        "selection_priority": MODULATION_PRIORITY,
        "thresholds": thresholds,
        "summary": json.loads(summary.to_json(orient="records")),
        "by_snr": json.loads(by_snr.to_json(orient="records")),
        "method": (
            "For each threshold, select the highest-rate eligible modulation. "
            "Evaluate its outcome using the matching fixed-modulation result "
            "from the same saved channel opportunity."
        ),
        "caveat": (
            "This is a paired analysis of the saved evaluation dataset, "
            "not an independent new simulation or a generalization guarantee."
        ),
    }

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\nTHRESHOLD COMPARISON")
    display_columns = [
        "policy_threshold",
        "transmissions",
        "transmission_rate",
        "outage_rate",
        "packet_error_rate",
        "packet_success_rate",
        "delivered_bits_per_opportunity",
        "goodput_bits_per_channel_use",
        "mean_harq_attempts",
    ]
    print(summary[display_columns].to_string(index=False))

    print("\nMODULATION SELECTIONS")
    selection_columns = [
        "policy_threshold",
        "selected_BPSK",
        "selected_QPSK",
        "selected_16QAM",
    ]
    print(summary[selection_columns].to_string(index=False))

    print("\nSAVED FILES")
    for path in [decisions_path, summary_path, by_snr_path, report_path]:
        print(path)


if __name__ == "__main__":
    main()
