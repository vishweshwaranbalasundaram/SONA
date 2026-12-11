"""
SONA OFDM Policy Evaluation

Compares the AI-adaptive controller with fixed-modulation
baselines using identical channel realizations and payloads.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import build_pilot_features
from .reliability_model import OFDMReliabilityModel
from .controller import OFDMRANController


ROOT = Path(__file__).resolve().parents[3]

EXP31_PATH = (
    ROOT / "experiments"
    / "experiment31_multimodulation_ofdm_benchmark.py"
)

DEFAULT_OUTPUT = ROOT / "outputs" / "sona"

DEFAULT_SNRS = [0, 4, 8, 12, 16, 20]

MODULATIONS = ("BPSK", "QPSK", "16QAM")


def load_simulator():
    """Load the existing Experiment 31 simulator without modifying it."""

    if not EXP31_PATH.is_file():
        raise FileNotFoundError(
            f"Experiment 31 not found: {EXP31_PATH}"
        )

    spec = importlib.util.spec_from_file_location(
        "sona_evaluation_exp31",
        EXP31_PATH,
    )

    if spec is None or spec.loader is None:
        raise ImportError("Could not load Experiment 31.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def evaluate(
    channels: int = 30,
    snrs: list[float] | None = None,
    per_target: float = 0.10,
    seed: int = 2033,
    output_dir: str | Path = DEFAULT_OUTPUT,
):
    """Evaluate adaptive and fixed-modulation transmission policies."""

    if channels < 30:
        raise ValueError("Use at least 30 independent channels.")

    if snrs is None:
        snrs = DEFAULT_SNRS

    snrs = [float(value) for value in snrs]

    if not snrs or not np.all(np.isfinite(snrs)):
        raise ValueError("SNR values must be finite and non-empty.")

    simulator = load_simulator()

    model = OFDMReliabilityModel()
    controller = OFDMRANController(target_per=per_target)

    # Separate deterministic random streams.
    channel_rng = np.random.default_rng(seed)
    payload_rng = np.random.default_rng(seed + 1)

    channel_bank = [
        simulator.generate_channel(channel_rng)
        for _ in range(channels)
    ]

    payloads = payload_rng.integers(
        0,
        2,
        size=(channels, simulator.PAYLOAD_BITS),
        dtype=np.uint8,
    )

    rows = []

    total = channels * len(snrs)
    completed = 0

    print("\nSTARTING SONA POLICY EVALUATION")
    print("Independent channels:", channels)
    print("Eb/N0 values:", snrs)
    print("Target predicted PER:", per_target)
    print("CSI mode: LS")

    for channel_id, taps in enumerate(channel_bank):

        for snr_index, snr_db in enumerate(snrs):

            # 1. Observe the channel using pilot sounding.
            pilot_rng = np.random.default_rng(
                seed + 10_000_000
                + channel_id * 100
                + snr_index
            )

            features = build_pilot_features(
                simulator,
                taps,
                snr_db,
                pilot_rng,
            )

            # 2. Predict reliability for all modulation schemes.
            predicted_per = model.predict_per(features)

            # 3. Make the adaptive transmission decision.
            decision = controller.decide(predicted_per)

            # 4. Generate one payload shared by all policies.
            payload = payloads[channel_id]

            # 5. Evaluate every fixed-modulation baseline.
            fixed_outcomes = {}

            for mod_index, modulation in enumerate(MODULATIONS):

                packet_rng = np.random.default_rng(
                    seed + 20_000_000
                    + channel_id * 1000
                    + snr_index * 10
                    + mod_index
                )

                fixed_outcomes[modulation] = (
                    simulator.simulate_packet(
                        payload=payload,
                        channel_taps=taps,
                        snr_db=snr_db,
                        modulation=modulation,
                        csi_mode="LS",
                        rng=packet_rng,
                    )
                )

            # 6. Pair the adaptive outcome with the matching
            # fixed-modulation simulation.
            # This uses the same channel, payload and AWGN realization.
            selected = decision["selected_modulation"]

            adaptive_outcome = (
                fixed_outcomes[selected]
                if selected is not None
                else None
            )

            # 7. Record predictions, decisions and actual outcomes.
            row = {
                "channel_id": channel_id,
                "snr_ebn0_db": snr_db,
                **features,
                "selected_modulation": selected or "OUTAGE",
                "outage": int(selected is None),
                "target_per": per_target,
            }

            for modulation in MODULATIONS:

                outcome = fixed_outcomes[modulation]

                row[f"predicted_per_{modulation}"] = (
                    predicted_per[modulation]
                )

                row[f"actual_per_{modulation}"] = int(
                    outcome["packet_error"]
                )

                row[f"actual_ber_{modulation}"] = (
                    outcome["bit_errors"] / simulator.PAYLOAD_BITS
                )

                row[f"success_{modulation}"] = int(
                    outcome["success"]
                )

                row[f"attempts_{modulation}"] = int(
                    outcome["attempts"]
                )

                row[f"channel_uses_{modulation}"] = int(
                    outcome["channel_uses"]
                )

            if adaptive_outcome is None:

                row.update({
                    "adaptive_packet_error": np.nan,
                    "adaptive_ber": np.nan,
                    "adaptive_success": 0,
                    "adaptive_attempts": 0,
                    "adaptive_channel_uses": 0,
                })

            else:

                row.update({
                    "adaptive_packet_error": int(
                        adaptive_outcome["packet_error"]
                    ),
                    "adaptive_ber": (
                        adaptive_outcome["bit_errors"]
                        / simulator.PAYLOAD_BITS
                    ),
                    "adaptive_success": int(
                        adaptive_outcome["success"]
                    ),
                    "adaptive_attempts": int(
                        adaptive_outcome["attempts"]
                    ),
                    "adaptive_channel_uses": int(
                        adaptive_outcome["channel_uses"]
                    ),
                })

            rows.append(row)

            completed += 1

            if completed % 20 == 0 or completed == total:
                print(
                    f"\rEvaluation: {completed}/{total}",
                    end="",
                    flush=True,
                )

    print()

    decisions_df = pd.DataFrame(rows)

    summary = summarize(
        decisions_df,
        simulator.PAYLOAD_BITS,
    )

    # Save outputs without touching the original experiment results.
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    decisions_path = (
        output_dir / "ofdm_policy_decisions.csv"
    )

    summary_path = (
        output_dir / "ofdm_policy_summary.csv"
    )

    snr_path = (
        output_dir / "ofdm_policy_by_snr.csv"
    )

    decisions_df.to_csv(decisions_path, index=False)
    summary.to_csv(summary_path, index=False)

    snr_summary = summarize_by_snr(
        decisions_df,
        simulator.PAYLOAD_BITS,
    )

    snr_summary.to_csv(snr_path, index=False)

    report = {
        "system": "NVIDIA SONA OFDM Intelligence Pipeline",
        "channels": channels,
        "snr_points_ebn0_db": snrs,
        "target_predicted_per": per_target,
        "seed": seed,
        "receiver": "Experiment 31 LS",
        "model": "Experiment 35 raw Random Forest",
        "limitations": [
            "Synthetic SISO frequency-selective Rayleigh/AWGN simulation.",
            "Random Forest probabilities are not formal reliability guarantees.",
            "Adaptive PER is conditional on transmission; outage is reported separately.",
            "Fixed and adaptive policies use independent packet-noise streams.",
            "This evaluation does not establish real-world or 3GPP performance.",
        ],
        "summary": summary.to_dict(orient="records"),
    }

    report_path = output_dir / "ofdm_policy_report.json"
    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nPOLICY COMPARISON")
    print(summary.to_string(index=False))

    print("\nMODULATION SELECTION COUNTS")
    print(
        decisions_df["selected_modulation"]
        .value_counts()
        .to_string()
    )

    print("\nRESULTS BY SNR")
    print(snr_summary.to_string(index=False))

    print("\nSAVED FILES")
    print(decisions_path)
    print(summary_path)
    print(snr_path)
    print(report_path)

    return decisions_df, summary, snr_summary


def summarize(df: pd.DataFrame, payload_bits: int) -> pd.DataFrame:

    rows = []

    # Fixed modulation baselines.
    for modulation in MODULATIONS:

        success = df[f"success_{modulation}"].to_numpy(dtype=float)
        errors = df[f"actual_per_{modulation}"].to_numpy(dtype=float)
        uses = df[f"channel_uses_{modulation}"].to_numpy(dtype=float)

        total_uses = float(uses.sum())
        total_success = float(success.sum())

        rows.append({
            "strategy": f"Fixed {modulation}",
            "transmission_rate": 1.0,
            "outage_rate": 0.0,
            "packet_error_rate": float(errors.mean()),
            "packet_success_rate": float(success.mean()),
            "delivered_bits_per_opportunity": float(
                success.mean() * payload_bits
            ),
            "goodput_bits_per_channel_use": (
                total_success * payload_bits / total_uses
                if total_uses else 0.0
            ),
            "mean_harq_attempts": float(
                df[f"attempts_{modulation}"].mean()
            ),
        })

    # AI adaptive policy.
    transmitted = df[df["outage"] == 0]

    total_uses = float(
        transmitted["adaptive_channel_uses"].sum()
    )

    total_success = float(
        df["adaptive_success"].sum()
    )

    rows.append({
        "strategy": "AI adaptive",
        "transmission_rate": float(
            1.0 - df["outage"].mean()
        ),
        "outage_rate": float(df["outage"].mean()),
        "packet_error_rate": (
            float(transmitted["adaptive_packet_error"].mean())
            if len(transmitted) else np.nan
        ),
        "packet_success_rate": (
            float(transmitted["adaptive_success"].mean())
            if len(transmitted) else np.nan
        ),
        "delivered_bits_per_opportunity": float(
            total_success * payload_bits / len(df)
        ),
        "goodput_bits_per_channel_use": (
            total_success * payload_bits / total_uses
            if total_uses else 0.0
        ),
        "mean_harq_attempts": (
            float(transmitted["adaptive_attempts"].mean())
            if len(transmitted) else 0.0
        ),
    })

    return pd.DataFrame(rows)


def summarize_by_snr(
    df: pd.DataFrame,
    payload_bits: int,
) -> pd.DataFrame:

    rows = []

    for snr_db, group in df.groupby("snr_ebn0_db", sort=True):

        transmitted = group[group["outage"] == 0]

        row = {
            "snr_ebn0_db": float(snr_db),
            "decisions": len(group),
            "transmission_rate": float(1.0 - group["outage"].mean()),
            "outage_rate": float(group["outage"].mean()),
            "adaptive_per_when_transmitted": (
                float(transmitted["adaptive_packet_error"].mean())
                if len(transmitted) else np.nan
            ),
            "adaptive_success_rate_per_opportunity": float(
                group["adaptive_success"].mean()
            ),
            "adaptive_delivered_bits_per_opportunity": float(
                group["adaptive_success"].mean() * payload_bits
            ),
        }

        for modulation in MODULATIONS:
            row[f"fixed_{modulation}_per"] = float(
                group[f"actual_per_{modulation}"].mean()
            )

        rows.append(row)

    return pd.DataFrame(rows)


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate NVIDIA SONA OFDM transmission policies."
    )

    parser.add_argument(
        "--channels",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--snrs",
        type=float,
        nargs="+",
        default=DEFAULT_SNRS,
    )

    parser.add_argument(
        "--per-target",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2033,
    )

    args = parser.parse_args()

    if not 0 < args.per_target < 1:
        parser.error("--per-target must be between 0 and 1.")

    evaluate(
        channels=args.channels,
        snrs=args.snrs,
        per_target=args.per_target,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
