"""
Experiment 37 — Adaptive PER threshold sweep (offline counterfactual replay).

Reads the already-saved Experiment33 test table. It DOES NOT retrain a model
or rerun the radio simulator.

For each PER threshold, it replays the same decision rule:
  - choose the highest-rate modulation whose stored predicted PER <= threshold;
  - otherwise declare outage.

For the replay, the packet outcome is taken from the stored fixed-modulation
baseline simulation for the chosen modulation, on the same channel, SNR and
payload. Those fixed-baseline packets used separate random-noise streams from
the actual adaptive packet simulation. Therefore:
  - threshold-to-threshold comparisons are paired on the same saved scenarios;
  - replay results are estimates, not the exact outcomes of a newly executed
    adaptive controller;
  - the actually executed 10% controller run is reported separately as a
    reference, never silently mixed into the replay sweep.

Run from the NVIDIA_SONA project root:
  .\\.venv\\Scripts\\python.exe .\\experiments\\experiment37_adaptive_threshold_sweep.py

Input:
  outputs/experiment33/experiment33_test_decisions_and_outcomes.csv

Outputs:
  outputs/experiment37/policy_threshold_sweep.csv
  outputs/experiment37/policy_threshold_by_snr.csv
  outputs/experiment37/policy_threshold_by_modulation.csv
  outputs/experiment37/policy_replay_decisions.csv
  outputs/experiment37/actual_experiment33_run_reference.csv
  outputs/experiment37/experiment37_summary.json

Interpretation:
  - PER among transmitted packets is conditional reliability.
  - outage rate is the fraction of opportunities not transmitted.
  - delivered payload bits per decision counts outages as zero bits.
  - active goodput is payload bits / channel uses for transmitted packets only.
  These are different metrics and must not be conflated.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs" / "experiment33" / "experiment33_test_decisions_and_outcomes.csv"
OUTPUT_DIR = ROOT / "outputs" / "experiment37"

MODULATIONS = ("BPSK", "QPSK", "16QAM")
BITS_PER_SYMBOL = {"BPSK": 1, "QPSK": 2, "16QAM": 4}
# Include the current 10% policy and more/less conservative alternatives.
THRESHOLDS = (0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25)

PAYLOAD_BITS = 256
BOOTSTRAP_REPS = 5000
RANDOM_STATE = 3701


def require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(
            f"Input CSV is missing required columns: {missing}\n"
            f"Available columns: {list(frame.columns)}"
        )


def cluster_bootstrap_per(
    data: pd.DataFrame,
    error_column: str,
    transmitted_column: str,
    repetitions: int = BOOTSTRAP_REPS,
    seed: int = RANDOM_STATE,
) -> tuple[float, float, float]:
    """Bootstrap whole channel_id clusters, keeping all SNR rows per channel."""
    selected = data.loc[data[transmitted_column].astype(bool)].copy()
    if selected.empty:
        return np.nan, np.nan, np.nan

    grouped = selected.groupby("channel_id")[error_column].agg(["sum", "count"])
    error_counts = grouped["sum"].to_numpy(dtype=float)
    packet_counts = grouped["count"].to_numpy(dtype=float)
    n_groups = len(grouped)

    rng = np.random.default_rng(seed)
    values = np.empty(repetitions, dtype=float)
    for i in range(repetitions):
        ix = rng.integers(0, n_groups, size=n_groups)
        denom = packet_counts[ix].sum()
        values[i] = error_counts[ix].sum() / denom if denom else np.nan

    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan, np.nan
    return (
        float(np.median(values)),
        float(np.quantile(values, 0.025)),
        float(np.quantile(values, 0.975)),
    )


def select_policy_rows(frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Return one policy replay row per original channel/SNR opportunity."""
    result = frame[["channel_id", "snr_ebn0_db"]].copy()
    selected = []
    chosen_prediction = []

    for row in frame.itertuples(index=False):
        row_dict = row._asdict()
        eligible = [
            modulation
            for modulation in MODULATIONS
            if float(row_dict[f"predicted_per_{modulation}"]) <= threshold
        ]
        choice = (
            max(eligible, key=lambda m: BITS_PER_SYMBOL[m])
            if eligible
            else "OUTAGE"
        )
        selected.append(choice)
        chosen_prediction.append(
            float(row_dict[f"predicted_per_{choice}"])
            if choice != "OUTAGE"
            else np.nan
        )

    result["threshold"] = threshold
    result["selected_modulation"] = selected
    result["predicted_per_selected"] = chosen_prediction
    result["outage"] = (result["selected_modulation"] == "OUTAGE").astype(int)

    # Pull the stored fixed-modulation counterfactual outcome for the selected
    # modulation. This keeps every threshold evaluated on the same scenarios.
    actual_errors = []
    successes = []
    attempts = []
    channel_uses = []
    for source_row, choice in zip(frame.itertuples(index=False), selected):
        values = source_row._asdict()
        if choice == "OUTAGE":
            actual_errors.append(np.nan)
            successes.append(0)
            attempts.append(0)
            channel_uses.append(0)
        else:
            actual_errors.append(int(values[f"actual_per_{choice}"]))
            successes.append(int(values[f"success_{choice}"]))
            attempts.append(int(values[f"attempts_{choice}"]))
            channel_uses.append(int(values[f"channel_uses_{choice}"]))

    result["packet_error"] = actual_errors
    result["success"] = successes
    result["attempts"] = attempts
    result["channel_uses"] = channel_uses
    return result


def summarize_policy(replay: pd.DataFrame) -> dict:
    total = len(replay)
    tx = replay.loc[replay["outage"] == 0]
    n_tx = len(tx)
    n_outage = total - n_tx

    errors = int(tx["packet_error"].sum()) if n_tx else 0
    successes = int(tx["success"].sum()) if n_tx else 0
    uses = int(tx["channel_uses"].sum()) if n_tx else 0

    per = errors / n_tx if n_tx else np.nan
    tx_rate = n_tx / total if total else np.nan
    bits_per_decision = successes * PAYLOAD_BITS / total if total else np.nan
    active_goodput = successes * PAYLOAD_BITS / uses if uses else np.nan

    # The helper expects True to mean "transmitted". In the policy table,
    # outage=1 means the opposite, so create an explicit transmission flag.
    bootstrap_frame = replay.copy()
    bootstrap_frame["_transmitted"] = bootstrap_frame["outage"].eq(0)
    boot_median, boot_low, boot_high = cluster_bootstrap_per(
        bootstrap_frame,
        error_column="packet_error",
        transmitted_column="_transmitted",
        seed=RANDOM_STATE + int(round(float(replay["threshold"].iloc[0]) * 10000)),
    )

    return {
        "threshold": float(replay["threshold"].iloc[0]),
        "decision_opportunities": total,
        "transmissions": n_tx,
        "outages": n_outage,
        "transmission_rate": tx_rate,
        "outage_rate": n_outage / total if total else np.nan,
        "packet_errors": errors,
        "packet_successes": successes,
        "conditional_actual_per": per,
        "mean_predicted_per_selected": (
            float(tx["predicted_per_selected"].mean()) if n_tx else np.nan
        ),
        "prediction_minus_actual_per": (
            float(tx["predicted_per_selected"].mean() - per) if n_tx else np.nan
        ),
        "mean_harq_attempts": (
            float(tx["attempts"].mean()) if n_tx else np.nan
        ),
        "delivered_payload_bits_per_decision": bits_per_decision,
        "active_goodput_bits_per_complex_channel_use": active_goodput,
        "cluster_bootstrap_per_median": boot_median,
        "cluster_bootstrap_per_95pct_low": boot_low,
        "cluster_bootstrap_per_95pct_high": boot_high,
    }


def actual_run_reference(frame: pd.DataFrame) -> dict:
    """Summarize the actually executed Experiment33 adaptive run separately."""
    required = [
        "outage",
        "adaptive_packet_error",
        "adaptive_success",
        "adaptive_attempts",
        "adaptive_channel_uses",
        "selected_modulation",
        "per_target",
    ]
    require_columns(frame, required)

    tx = frame.loc[frame["outage"].astype(int) == 0].copy()
    n = len(frame)
    nt = len(tx)
    errors = int(pd.to_numeric(tx["adaptive_packet_error"], errors="raise").sum()) if nt else 0
    successes = int(tx["adaptive_success"].sum()) if nt else 0
    uses = int(tx["adaptive_channel_uses"].sum()) if nt else 0
    per = errors / nt if nt else np.nan

    # Per-channel cluster bootstrap based on actual selected packet outcomes.
    temp = frame[["channel_id"]].copy()
    temp["outage_bool"] = frame["outage"].astype(int) == 0
    temp["actual_error"] = 0.0
    temp.loc[tx.index, "actual_error"] = pd.to_numeric(
        tx["adaptive_packet_error"], errors="raise"
    ).to_numpy()
    boot_med, boot_lo, boot_hi = cluster_bootstrap_per(
        temp,
        error_column="actual_error",
        transmitted_column="outage_bool",
        seed=RANDOM_STATE + 99,
    )

    return {
        "reference": "actually executed Experiment33 controller run",
        "per_target_from_file": (
            float(pd.to_numeric(frame["per_target"], errors="raise").iloc[0])
        ),
        "decision_opportunities": n,
        "transmissions": nt,
        "outages": n - nt,
        "transmission_rate": nt / n if n else np.nan,
        "outage_rate": (n - nt) / n if n else np.nan,
        "packet_errors": errors,
        "packet_successes": successes,
        "conditional_actual_per": per,
        "mean_harq_attempts": (
            float(tx["adaptive_attempts"].mean()) if nt else np.nan
        ),
        "delivered_payload_bits_per_decision": (
            successes * PAYLOAD_BITS / n if n else np.nan
        ),
        "active_goodput_bits_per_complex_channel_use": (
            successes * PAYLOAD_BITS / uses if uses else np.nan
        ),
        "cluster_bootstrap_per_median": boot_med,
        "cluster_bootstrap_per_95pct_low": boot_lo,
        "cluster_bootstrap_per_95pct_high": boot_hi,
    }


def main() -> None:
    print("=" * 88)
    print("EXPERIMENT 37 — ADAPTIVE PER THRESHOLD SWEEP")
    print("=" * 88)

    if not INPUT.exists():
        raise FileNotFoundError(f"Experiment33 CSV not found: {INPUT}")

    source = pd.read_csv(INPUT)
    base_columns = ["channel_id", "snr_ebn0_db"]
    for modulation in MODULATIONS:
        base_columns.extend(
            [
                f"predicted_per_{modulation}",
                f"actual_per_{modulation}",
                f"success_{modulation}",
                f"attempts_{modulation}",
                f"channel_uses_{modulation}",
            ]
        )
    require_columns(source, base_columns)

    numeric_columns = [
        c for c in base_columns
        if c not in ("channel_id",)
    ]
    for column in numeric_columns:
        source[column] = pd.to_numeric(source[column], errors="raise")
    if source[numeric_columns].isna().any().any():
        raise ValueError("Input contains missing values in required numeric fields.")

    if not set(source["actual_per_BPSK"].unique()).issubset({0, 1}):
        raise ValueError("actual_per_BPSK must contain binary packet error labels.")
    for modulation in MODULATIONS:
        if not set(source[f"actual_per_{modulation}"].unique()).issubset({0, 1}):
            raise ValueError(f"actual_per_{modulation} must contain only 0/1.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Decision opportunities : {len(source):,}")
    print(f"Independent channel IDs: {source['channel_id'].nunique():,}")
    print(f"Thresholds tested      : {list(THRESHOLDS)}")
    print("Replay outcomes        : stored fixed-modulation counterfactual outcomes")
    print("Note                   : actual adaptive run reported separately")

    all_replays = []
    summary_rows = []
    by_snr_rows = []
    by_mod_rows = []

    for threshold in THRESHOLDS:
        replay = select_policy_rows(source, threshold)
        all_replays.append(replay)
        summary_rows.append(summarize_policy(replay))

        for snr, part in replay.groupby("snr_ebn0_db", sort=True):
            tx = part.loc[part["outage"] == 0]
            n_tx = len(tx)
            by_snr_rows.append(
                {
                    "threshold": threshold,
                    "snr_ebn0_db": snr,
                    "decisions": len(part),
                    "transmissions": n_tx,
                    "outage_rate": float(part["outage"].mean()),
                    "actual_per": (
                        float(tx["packet_error"].mean()) if n_tx else np.nan
                    ),
                    "mean_predicted_per": (
                        float(tx["predicted_per_selected"].mean()) if n_tx else np.nan
                    ),
                    "successful_packets": int(tx["success"].sum()),
                    "delivered_bits_per_decision": (
                        int(tx["success"].sum()) * PAYLOAD_BITS / len(part)
                    ),
                }
            )

        for modulation in MODULATIONS:
            tx = replay.loc[replay["selected_modulation"] == modulation]
            by_mod_rows.append(
                {
                    "threshold": threshold,
                    "modulation": modulation,
                    "transmissions": len(tx),
                    "share_of_all_decisions": len(tx) / len(replay),
                    "actual_per": (
                        float(tx["packet_error"].mean()) if len(tx) else np.nan
                    ),
                    "mean_predicted_per": (
                        float(tx["predicted_per_selected"].mean()) if len(tx) else np.nan
                    ),
                    "mean_harq_attempts": (
                        float(tx["attempts"].mean()) if len(tx) else np.nan
                    ),
                }
            )

    summary = pd.DataFrame(summary_rows)
    by_snr = pd.DataFrame(by_snr_rows)
    by_modulation = pd.DataFrame(by_mod_rows)
    replay_decisions = pd.concat(all_replays, ignore_index=True)

    actual_reference = actual_run_reference(source)
    actual_reference_frame = pd.DataFrame([actual_reference])

    summary_path = OUTPUT_DIR / "policy_threshold_sweep.csv"
    snr_path = OUTPUT_DIR / "policy_threshold_by_snr.csv"
    modulation_path = OUTPUT_DIR / "policy_threshold_by_modulation.csv"
    decisions_path = OUTPUT_DIR / "policy_replay_decisions.csv"
    actual_path = OUTPUT_DIR / "actual_experiment33_run_reference.csv"
    json_path = OUTPUT_DIR / "experiment37_summary.json"

    summary.to_csv(summary_path, index=False)
    by_snr.to_csv(snr_path, index=False)
    by_modulation.to_csv(modulation_path, index=False)
    replay_decisions.to_csv(decisions_path, index=False)
    actual_reference_frame.to_csv(actual_path, index=False)

    report = {
        "method": (
            "Offline threshold replay. For each selected modulation, outcome "
            "is taken from its stored fixed-modulation counterfactual simulation."
        ),
        "thresholds": list(THRESHOLDS),
        "decision_opportunities": int(len(source)),
        "channels": int(source["channel_id"].nunique()),
        "actual_experiment33_run": actual_reference,
        "threshold_sweep": summary.to_dict(orient="records"),
        "critical_caveat": (
            "Counterfactual fixed-modulation outcomes use noise streams distinct "
            "from the actual adaptive packet outcome stream. The replay is useful "
            "for comparing policy thresholds on common saved scenarios, but it is "
            "not an exact rerun of the adaptive PHY for each threshold."
        ),
        "metric_definitions": {
            "conditional_actual_per": "Packet errors / transmissions only.",
            "outage_rate": "Outage decisions / all opportunities.",
            "delivered_payload_bits_per_decision": (
                "Successfully delivered payload bits / all decision opportunities; "
                "outages contribute zero bits."
            ),
            "active_goodput_bits_per_complex_channel_use": (
                "Successfully delivered payload bits / channel uses consumed by "
                "transmitted packets only."
            ),
        },
    }
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=True)

    print("\n" + "=" * 88)
    print("THRESHOLD SWEEP SUMMARY")
    print("=" * 88)
    show = [
        "threshold",
        "transmission_rate",
        "outage_rate",
        "conditional_actual_per",
        "mean_predicted_per_selected",
        "delivered_payload_bits_per_decision",
        "active_goodput_bits_per_complex_channel_use",
        "cluster_bootstrap_per_95pct_low",
        "cluster_bootstrap_per_95pct_high",
    ]
    print(summary[show].round(4).to_string(index=False))

    print("\n" + "=" * 88)
    print("ACTUALLY EXECUTED 10% EXPERIMENT33 RUN (SEPARATE REFERENCE)")
    print("=" * 88)
    print(actual_reference_frame.round(5).to_string(index=False))

    print("\n" + "=" * 88)
    print("REPLAY PERFORMANCE BY SNR")
    print("=" * 88)
    print(
        by_snr[
            [
                "threshold",
                "snr_ebn0_db",
                "transmissions",
                "outage_rate",
                "actual_per",
                "mean_predicted_per",
                "delivered_bits_per_decision",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\nSaved outputs:")
    for path in [
        summary_path,
        snr_path,
        modulation_path,
        decisions_path,
        actual_path,
        json_path,
    ]:
        print(f"  {path.relative_to(ROOT)}")

    print("\nEXPERIMENT 37 COMPLETE — no models or original Experiment33 outputs changed.")
    print(
        "Do not select a new threshold from aggregate PER alone. Review the "
        "SNR-specific reliability and the transmission/outage trade-off."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nEXPERIMENT 37 FAILED: {type(exc).__name__}: {exc}")
        raise
