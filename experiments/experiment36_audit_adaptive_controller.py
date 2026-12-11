"""
Experiment 36 — Audit the actual Experiment33 adaptive-controller run.

This script DOES NOT rerun the radio simulation or change any models.
It reads:
  outputs/experiment33/experiment33_test_decisions_and_outcomes.csv
  outputs/experiment33/experiment33_strategy_comparison.csv

It reports:
  - selected modulation and outage counts
  - selected-link PER by SNR and by modulation
  - selected-model predicted PER vs observed PER
  - fixed/adaptive delivered payload bits per decision opportunity
  - active-transmission goodput per actual complex channel use
  - a channel-cluster bootstrap interval for overall selected-link PER

Important metric distinction:
  Active goodput excludes outage decisions from both bits and channel-use
  totals. This is spectral efficiency conditional on transmitting.
  Bits per decision includes ALL decision opportunities, including outages
  as zero delivered bits. It measures service delivered per opportunity.
  They answer different questions and should not be conflated.

The bootstrap resamples channel_id clusters, not individual packets. This
partially accounts for the fact that six SNR decisions share each channel.
It is still a simulation-based interval, not an over-the-air confidence
guarantee.
"""

from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "experiment33"
DATA_PATH = OUT / "experiment33_test_decisions_and_outcomes.csv"
SUMMARY_PATH = OUT / "experiment33_strategy_comparison.csv"

PAYLOAD_BITS = 256
TARGET_PER = 0.10
BOOTSTRAP_REPS = 5000
RANDOM_STATE = 3601

MODULATIONS = ["BPSK", "QPSK", "16QAM"]


def require_columns(df: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"{label} is missing columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054):
    """Simple Wilson interval; shown only as a supplementary reference."""
    if trials <= 0:
        return (np.nan, np.nan)
    p = successes / trials
    denom = 1.0 + z * z / trials
    centre = (p + z * z / (2.0 * trials)) / denom
    half = (
        z
        * np.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials))
        / denom
    )
    return max(0.0, centre - half), min(1.0, centre + half)


def cluster_bootstrap_per(
    transmitted: pd.DataFrame,
    repetitions: int = BOOTSTRAP_REPS,
    seed: int = RANDOM_STATE,
):
    """
    Resample channel groups with replacement. For each bootstrap replicate,
    compute total packet errors / total transmitted packets.
    """
    grouped = transmitted.groupby("channel_id")["adaptive_packet_error"].agg(
        ["sum", "count"]
    )
    if grouped.empty:
        return np.nan, np.nan, np.nan

    error_counts = grouped["sum"].to_numpy(dtype=float)
    packet_counts = grouped["count"].to_numpy(dtype=float)
    n_groups = len(grouped)

    rng = np.random.default_rng(seed)
    estimates = np.empty(repetitions, dtype=float)

    for i in range(repetitions):
        selected = rng.integers(0, n_groups, size=n_groups)
        total_packets = packet_counts[selected].sum()
        total_errors = error_counts[selected].sum()
        estimates[i] = total_errors / total_packets if total_packets else np.nan

    estimates = estimates[np.isfinite(estimates)]
    if len(estimates) == 0:
        return np.nan, np.nan, np.nan
    return (
        float(np.median(estimates)),
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    )


def build_selected_prediction_column(df: pd.DataFrame) -> pd.Series:
    result = pd.Series(np.nan, index=df.index, dtype=float)
    for modulation in MODULATIONS:
        mask = df["selected_modulation"].astype(str) == modulation
        column = f"predicted_per_{modulation}"
        if column not in df.columns:
            raise ValueError(f"Missing predicted probability column: {column}")
        result.loc[mask] = pd.to_numeric(df.loc[mask, column], errors="coerce")
    return result


def main() -> None:
    print("=" * 88)
    print("EXPERIMENT 36 — EXPERIMENT33 ADAPTIVE CONTROLLER AUDIT")
    print("=" * 88)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Experiment33 decision file not found: {DATA_PATH}")
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Experiment33 strategy summary not found: {SUMMARY_PATH}")

    df = pd.read_csv(DATA_PATH)
    saved_summary = pd.read_csv(SUMMARY_PATH)

    required = [
        "channel_id",
        "snr_ebn0_db",
        "selected_modulation",
        "outage",
        "adaptive_packet_error",
        "adaptive_success",
        "adaptive_attempts",
        "adaptive_channel_uses",
    ]
    for modulation in MODULATIONS:
        required.extend(
            [
                f"predicted_per_{modulation}",
                f"actual_per_{modulation}",
                f"success_{modulation}",
                f"attempts_{modulation}",
                f"channel_uses_{modulation}",
            ]
        )
    require_columns(df, required, "Experiment33 decision/outcome CSV")

    if df.empty:
        raise ValueError("Experiment33 decision/outcome CSV is empty.")

    df["outage"] = pd.to_numeric(df["outage"], errors="raise").astype(int)
    df["adaptive_success"] = pd.to_numeric(
        df["adaptive_success"], errors="raise"
    ).astype(int)
    df["adaptive_attempts"] = pd.to_numeric(
        df["adaptive_attempts"], errors="raise"
    )
    df["adaptive_channel_uses"] = pd.to_numeric(
        df["adaptive_channel_uses"], errors="raise"
    )

    if not set(df["outage"].unique()).issubset({0, 1}):
        raise ValueError("outage column must contain only 0 and 1.")

    transmitted = df.loc[df["outage"] == 0].copy()
    outages = df.loc[df["outage"] == 1].copy()
    selected_pred = build_selected_prediction_column(df)
    transmitted["selected_predicted_per"] = selected_pred.loc[transmitted.index]

    total_decisions = len(df)
    n_tx = len(transmitted)
    n_outage = len(outages)
    tx_rate = n_tx / total_decisions
    outage_rate = n_outage / total_decisions

    if n_tx:
        errors = int(transmitted["adaptive_packet_error"].sum())
        successes = int(transmitted["adaptive_success"].sum())
        observed_per = errors / n_tx
        conditional_success_rate = successes / n_tx
        mean_attempts = float(transmitted["adaptive_attempts"].mean())
        mean_predicted_per_selected = float(
            transmitted["selected_predicted_per"].mean()
        )
        total_adaptive_uses = float(transmitted["adaptive_channel_uses"].sum())
        active_goodput = (
            successes * PAYLOAD_BITS / total_adaptive_uses
            if total_adaptive_uses > 0
            else np.nan
        )
    else:
        errors = successes = 0
        observed_per = conditional_success_rate = mean_attempts = np.nan
        mean_predicted_per_selected = total_adaptive_uses = active_goodput = np.nan

    # Delivery per scheduler decision counts outages as zero payload delivered.
    adaptive_bits_per_decision = successes * PAYLOAD_BITS / total_decisions

    boot_median, boot_low, boot_high = cluster_bootstrap_per(transmitted)
    wilson_low, wilson_high = wilson_interval(errors, n_tx)

    print(f"\nDecision opportunities : {total_decisions:,}")
    print(f"Independent channel IDs: {df['channel_id'].nunique():,}")
    print(f"Transmissions          : {n_tx:,} ({tx_rate:.2%})")
    print(f"Outages                : {n_outage:,} ({outage_rate:.2%})")
    print(f"Selected packet errors : {errors:,}")
    print(f"Selected packet success: {successes:,}")
    print(f"Selected-link actual PER: {observed_per:.4%}")
    print(f"Mean selected predicted PER: {mean_predicted_per_selected:.4%}")
    print(f"Conditional success rate: {conditional_success_rate:.4%}")
    print(f"Mean HARQ attempts (transmitted only): {mean_attempts:.3f}")
    print(f"Delivered payload bits per decision: {adaptive_bits_per_decision:.3f}")
    print(f"Active-transmission goodput: {active_goodput:.6f} bits/complex-use")
    print(f"Channel uses on transmitted packets: {total_adaptive_uses:,.0f}")

    print("\nPER uncertainty (95% intervals):")
    print(
        f"  Simple Wilson packet interval : "
        f"[{wilson_low:.4%}, {wilson_high:.4%}]"
    )
    print(
        f"  Channel-cluster bootstrap     : "
        f"median={boot_median:.4%}, "
        f"[{boot_low:.4%}, {boot_high:.4%}]"
    )
    print("  Treat the cluster-bootstrap interval as the more relevant estimate.")

    # Selected modulation mix and performance.
    print("\n" + "=" * 88)
    print("SELECTED MODULATION PERFORMANCE")
    print("=" * 88)
    selection_rows = []
    for modulation in MODULATIONS:
        part = transmitted.loc[
            transmitted["selected_modulation"].astype(str) == modulation
        ]
        count = len(part)
        if count:
            actual = float(part["adaptive_packet_error"].mean())
            predicted = float(part["selected_predicted_per"].mean())
            succ = float(part["adaptive_success"].mean())
            selection_rows.append(
                {
                    "modulation": modulation,
                    "transmissions": count,
                    "share_of_all_decisions": count / total_decisions,
                    "actual_per": actual,
                    "mean_predicted_per": predicted,
                    "success_rate": succ,
                    "mean_harq_attempts": float(part["adaptive_attempts"].mean()),
                    "payload_bits_per_all_decisions": (
                        float(part["adaptive_success"].sum()) * PAYLOAD_BITS
                        / total_decisions
                    ),
                }
            )
        else:
            selection_rows.append(
                {
                    "modulation": modulation,
                    "transmissions": 0,
                    "share_of_all_decisions": 0.0,
                    "actual_per": np.nan,
                    "mean_predicted_per": np.nan,
                    "success_rate": np.nan,
                    "mean_harq_attempts": np.nan,
                    "payload_bits_per_all_decisions": 0.0,
                }
            )

    selected_by_mod = pd.DataFrame(selection_rows)
    print(selected_by_mod.round(4).to_string(index=False))

    # SNR breakdown including outages and selected link reliability.
    print("\n" + "=" * 88)
    print("PERFORMANCE BY SNR")
    print("=" * 88)
    snr_rows = []
    for snr, part in df.groupby("snr_ebn0_db", sort=True):
        tx_part = part.loc[part["outage"] == 0]
        tx_n = len(tx_part)
        snr_rows.append(
            {
                "snr_ebn0_db": snr,
                "decisions": len(part),
                "transmissions": tx_n,
                "outage_rate": float(part["outage"].mean()),
                "selected_actual_per": (
                    float(tx_part["adaptive_packet_error"].mean())
                    if tx_n else np.nan
                ),
                "selected_predicted_per": (
                    float(build_selected_prediction_column(tx_part).mean())
                    if tx_n else np.nan
                ),
                "successes": int(tx_part["adaptive_success"].sum()),
                "mean_harq_attempts": (
                    float(tx_part["adaptive_attempts"].mean())
                    if tx_n else np.nan
                ),
            }
        )
    by_snr = pd.DataFrame(snr_rows)
    print(by_snr.round(4).to_string(index=False))

    # Selected modulation x SNR matrix.
    print("\n" + "=" * 88)
    print("SELECTED MODULATION BY SNR")
    print("=" * 88)
    matrix = (
        df.pivot_table(
            index="snr_ebn0_db",
            columns="selected_modulation",
            values="channel_id",
            aggfunc="count",
            fill_value=0,
        )
        .reindex(columns=["OUTAGE", "BPSK", "QPSK", "16QAM"], fill_value=0)
    )
    print(matrix.to_string())

    # Fair comparison presentation: retain active goodput as a link metric,
    # and add delivered bits per decision as an availability-aware service metric.
    print("\n" + "=" * 88)
    print("FIXED VS ADAPTIVE — TWO DIFFERENT THROUGHPUT VIEWS")
    print("=" * 88)

    comparison_rows = []
    for modulation in MODULATIONS:
        success_count = int(df[f"success_{modulation}"].sum())
        channel_uses = float(df[f"channel_uses_{modulation}"].sum())
        comparison_rows.append(
            {
                "strategy": f"Fixed {modulation}",
                "transmission_rate": 1.0,
                "outage_rate": 0.0,
                "packet_error_rate": float(df[f"actual_per_{modulation}"].mean()),
                "delivered_bits_per_decision": (
                    success_count * PAYLOAD_BITS / total_decisions
                ),
                "active_goodput_bits_per_complex_use": (
                    success_count * PAYLOAD_BITS / channel_uses
                    if channel_uses else np.nan
                ),
            }
        )

    comparison_rows.append(
        {
            "strategy": "AI adaptive",
            "transmission_rate": tx_rate,
            "outage_rate": outage_rate,
            "packet_error_rate": observed_per,
            "delivered_bits_per_decision": adaptive_bits_per_decision,
            "active_goodput_bits_per_complex_use": active_goodput,
        }
    )

    comparison = pd.DataFrame(comparison_rows)
    print(comparison.round(6).to_string(index=False))

    print(
        "\nInterpretation:"
        "\n- Active goodput is measured only during actual transmissions; it can be"
        "\n  high because the controller skips difficult channel states."
        "\n- Delivered bits per decision counts each outage as zero delivered bits."
        "\n- Neither metric alone captures a complete scheduler/latency/fairness policy."
        "\n- The current simulation does not specify a fixed time-frequency slot"
        "\n  duration for every decision, so do not invent a universal slot-normalized"
        "\n  bits/s/Hz comparison from these outputs."
    )

    # Save audit tables.
    report_dir = OUT / "experiment36_audit"
    report_dir.mkdir(parents=True, exist_ok=True)

    selected_by_mod.to_csv(report_dir / "selected_modulation_metrics.csv", index=False)
    by_snr.to_csv(report_dir / "adaptive_metrics_by_snr.csv", index=False)
    matrix.to_csv(report_dir / "selected_modulation_counts_by_snr.csv")
    comparison.to_csv(report_dir / "fairer_strategy_comparison.csv", index=False)

    summary = {
        "decision_opportunities": total_decisions,
        "channels": int(df["channel_id"].nunique()),
        "transmissions": n_tx,
        "outages": n_outage,
        "transmission_rate": tx_rate,
        "outage_rate": outage_rate,
        "selected_packet_errors": errors,
        "selected_packet_successes": successes,
        "conditional_actual_per": observed_per,
        "mean_predicted_per_of_selected_modulations": mean_predicted_per_selected,
        "cluster_bootstrap_per_median": boot_median,
        "cluster_bootstrap_per_95pct_interval": [boot_low, boot_high],
        "delivered_payload_bits_per_decision": adaptive_bits_per_decision,
        "active_goodput_bits_per_complex_channel_use": active_goodput,
        "note": (
            "Active goodput excludes outage decisions, while delivered bits per "
            "decision includes all decision opportunities. Compare these as distinct "
            "metrics; the former is conditional link efficiency, the latter includes "
            "availability but is not normalized by a fixed slot duration."
        ),
    }
    with (report_dir / "experiment36_audit_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=True)

    print("\nSaved audit outputs:")
    for name in [
        "selected_modulation_metrics.csv",
        "adaptive_metrics_by_snr.csv",
        "selected_modulation_counts_by_snr.csv",
        "fairer_strategy_comparison.csv",
        "experiment36_audit_summary.json",
    ]:
        print(f"  outputs\\experiment33\\experiment36_audit\\{name}")

    print("\nEXPERIMENT 36 AUDIT COMPLETE — no model or simulation outputs overwritten.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nEXPERIMENT 36 AUDIT FAILED: {type(exc).__name__}: {exc}")
        raise
