"""Independent multi-seed OFDM policy validation."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import build_pilot_features
from .reliability_model import OFDMReliabilityModel


ROOT = Path(__file__).resolve().parents[3]
EXP31_PATH = ROOT / "experiments" / "experiment31_multimodulation_ofdm_benchmark.py"
OUTPUT_DIR = ROOT / "outputs" / "sona"
MODULATIONS = ("BPSK", "QPSK", "16QAM")
BITS_PER_SYMBOL = {"BPSK": 1, "QPSK": 2, "16QAM": 4}
DEFAULT_THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.30)
DEFAULT_SNRS = (0.0, 4.0, 8.0, 12.0, 16.0, 20.0)
PAYLOAD_BITS = 256


def load_simulator():
    path = EXP31_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Experiment 31 backend not found: {path}")
    spec = importlib.util.spec_from_file_location("sona_validation_exp31", path)
    if spec is None or spec.loader is None:
        raise ImportError("Could not load Experiment 31 backend.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054):
    if trials <= 0:
        return (float("nan"), float("nan"))
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    half = z * np.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denominator
    return (max(0.0, center - half), min(1.0, center + half))


def select_modulation(predicted_per: dict[str, float], threshold: float) -> str | None:
    eligible = [
        modulation for modulation in MODULATIONS
        if float(predicted_per[modulation]) <= threshold
    ]
    if not eligible:
        return None
    return max(eligible, key=lambda modulation: BITS_PER_SYMBOL[modulation])


def summarize_policy_decisions(
    decisions: pd.DataFrame,
    payload_bits: int = PAYLOAD_BITS,
) -> pd.DataFrame:
    rows = []
    for key, group in decisions.groupby(["random_seed", "policy_threshold"], sort=True):
        seed, threshold = key
        transmitted = group[group["outage"] == 0]
        n = len(group)
        tx = len(transmitted)
        success = int(transmitted["success"].sum()) if tx else 0
        errors = int(transmitted["actual_packet_error"].sum()) if tx else 0
        uses = int(transmitted["channel_uses"].sum()) if tx else 0
        per = errors / tx if tx else float("nan")
        low, high = wilson_interval(errors, tx)
        success_low, success_high = wilson_interval(success, tx)
        outage_low, outage_high = wilson_interval(n - tx, n)

        rows.append({
            "random_seed": int(seed),
            "policy_threshold": float(threshold),
            "opportunities": n,
            "transmissions": tx,
            "transmission_rate": tx / n if n else 0.0,
            "outage_rate": 1.0 - tx / n if n else 1.0,
            "outage_ci_low": outage_low,
            "outage_ci_high": outage_high,
            "packet_error_count": errors,
            "packet_success_count": success,
            "packet_error_rate": per,
            "packet_success_rate": success / tx if tx else 0.0,
            "success_rate_per_opportunity": success / n if n else 0.0,
            "delivered_bits": success * payload_bits,
            "delivered_bits_per_opportunity": success * payload_bits / n if n else 0.0,
            "goodput_bits_per_channel_use": success * payload_bits / uses if uses else 0.0,
            "mean_harq_attempts": float(transmitted["attempts"].mean()) if tx else 0.0,
            "per_ci_low": low,
            "per_ci_high": high,
            "success_ci_low": success_low,
            "success_ci_high": success_high,
        })
    return pd.DataFrame(rows)


def summarize_fixed_baselines(
    opportunities: pd.DataFrame,
    payload_bits: int = PAYLOAD_BITS,
) -> pd.DataFrame:
    rows = []
    for (seed, snr), group in opportunities.groupby(["random_seed", "snr_ebn0_db"], sort=True):
        for modulation in MODULATIONS:
            success = int(group[f"success_{modulation}"].sum())
            errors = int(group[f"actual_packet_error_{modulation}"].sum())
            uses = int(group[f"channel_uses_{modulation}"].sum())
            n = len(group)
            low, high = wilson_interval(errors, n)
            success_low, success_high = wilson_interval(success, n)
            outage_low, outage_high = wilson_interval(0, n)
            rows.append({
                "random_seed": int(seed),
                "snr_ebn0_db": float(snr),
                "strategy": f"Fixed {modulation}",
                "opportunities": n,
                "transmissions": n,
                "transmission_rate": 1.0,
                "outage_rate": 0.0,
                "outage_ci_low": outage_low,
                "outage_ci_high": outage_high,
                "packet_error_count": errors,
                "packet_error_rate": errors / n,
                "packet_success_count": success,
                "packet_success_rate": success / n,
                "success_rate_per_opportunity": success / n,
                "delivered_bits": success * payload_bits,
                "delivered_bits_per_opportunity": success * payload_bits / n,
                "goodput_bits_per_channel_use": success * payload_bits / uses if uses else 0.0,
                "mean_harq_attempts": float(group[f"attempts_{modulation}"].mean()),
                "per_ci_low": low,
                "per_ci_high": high,
                "success_ci_low": success_low,
                "success_ci_high": success_high,
            })
    return pd.DataFrame(rows)


def _adaptive_metrics(group: pd.DataFrame, payload_bits: int = PAYLOAD_BITS) -> dict:
    transmitted = group[group["outage"] == 0]
    n, tx = len(group), len(transmitted)
    errors = int(transmitted["actual_packet_error"].sum()) if tx else 0
    successes = int(transmitted["success"].sum()) if tx else 0
    low, high = wilson_interval(errors, tx)
    success_low, success_high = wilson_interval(successes, tx)
    outage_low, outage_high = wilson_interval(n - tx, n)
    uses = int(transmitted["channel_uses"].sum()) if tx else 0
    return {
        "opportunities": n, "transmissions": tx,
        "transmission_rate": tx / n if n else 0.0,
        "outage_rate": 1 - tx / n if n else 1.0,
        "outage_ci_low": outage_low, "outage_ci_high": outage_high,
        "packet_error_count": errors,
        "packet_error_rate": errors / tx if tx else float("nan"),
        "per_ci_low": low, "per_ci_high": high,
        "packet_success_count": successes,
        "packet_success_rate": successes / tx if tx else 0.0,
        "success_ci_low": success_low, "success_ci_high": success_high,
        "success_rate_per_opportunity": successes / n if n else 0.0,
        "delivered_bits": successes * payload_bits,
        "delivered_bits_per_opportunity": successes * payload_bits / n if n else 0.0,
        "goodput_bits_per_channel_use": successes * payload_bits / uses if uses else 0.0,
        "mean_harq_attempts": float(transmitted["attempts"].mean()) if tx else 0.0,
    }


def run_validation(
    seeds: list[int],
    channels: int = 30,
    snrs: list[float] | None = None,
    thresholds: list[float] | None = None,
    csi_mode: str = "LS",
    output_dir: str | Path = OUTPUT_DIR,
):
    if channels < 1:
        raise ValueError("channels must be at least 1.")
    if not seeds:
        raise ValueError("At least one random seed is required.")
    seeds = [int(seed) for seed in seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Random seeds must be unique.")
    if any(seed < 0 for seed in seeds):
        raise ValueError("Random seeds must be non-negative.")
    if snrs is None:
        snrs = list(DEFAULT_SNRS)
    if thresholds is None:
        thresholds = list(DEFAULT_THRESHOLDS)
    snrs = [float(snr) for snr in snrs]
    thresholds = sorted(set(float(threshold) for threshold in thresholds))

    if not snrs or not np.all(np.isfinite(snrs)):
        raise ValueError("SNR values must be finite and non-empty.")
    if any(threshold <= 0 or threshold >= 1 for threshold in thresholds):
        raise ValueError("PER thresholds must be strictly between 0 and 1.")

    simulator = load_simulator()
    model = OFDMReliabilityModel()
    opportunity_rows = []
    decision_rows = []

    print("SONA INDEPENDENT MULTI-SEED OFDM POLICY VALIDATION")
    print("Seeds:", seeds)
    print("Channels per seed:", channels)
    print("SNR values:", snrs)
    print("PER thresholds:", thresholds)

    for seed_index, seed in enumerate(seeds):
        seed = int(seed)
        channel_rng = np.random.default_rng(seed)
        payload_rng = np.random.default_rng(seed + 1000003)
        channel_bank = [simulator.generate_channel(channel_rng) for _ in range(channels)]
        payloads = payload_rng.integers(
            0, 2, size=(channels, simulator.PAYLOAD_BITS), dtype=np.uint8
        )

        for channel_id, taps in enumerate(channel_bank):
            for snr_index, snr_db in enumerate(snrs):
                pilot_rng = np.random.default_rng(
                    seed + 2000003 + channel_id * 1009 + snr_index * 17
                )
                features = build_pilot_features(
                    simulator, taps, snr_db, pilot_rng
                )
                predicted_per = model.predict_per(features)

                opportunity = {
                    "random_seed": seed,
                    "channel_id": channel_id,
                    "snr_ebn0_db": snr_db,
                    **features,
                }

                fixed_payload = payloads[channel_id]
                fixed_outcomes = {}
                for mod_index, modulation in enumerate(MODULATIONS):
                    packet_rng = np.random.default_rng(
                        seed + 3000003
                        + channel_id * 10007
                        + snr_index * 101
                    )
                    outcome = simulator.simulate_packet(
                        payload=fixed_payload,
                        channel_taps=taps,
                        snr_db=snr_db,
                        modulation=modulation,
                        csi_mode=csi_mode,
                        rng=packet_rng,
                    )
                    fixed_outcomes[modulation] = outcome
                    opportunity[f"predicted_per_{modulation}"] = predicted_per[modulation]
                    opportunity[f"actual_packet_error_{modulation}"] = int(outcome["packet_error"])
                    opportunity[f"actual_ber_{modulation}"] = outcome["bit_errors"] / simulator.PAYLOAD_BITS
                    opportunity[f"success_{modulation}"] = int(outcome["success"])
                    opportunity[f"bit_errors_{modulation}"] = int(outcome["bit_errors"])
                    opportunity[f"crc_ok_{modulation}"] = int(outcome["crc_ok"])
                    opportunity[f"attempts_{modulation}"] = int(outcome["attempts"])
                    opportunity[f"channel_uses_{modulation}"] = int(outcome["channel_uses"])

                opportunity_rows.append(opportunity)

                for threshold in thresholds:
                    selected = select_modulation(predicted_per, threshold)
                    if selected is None:
                        outcome = None
                        row = {
                            "success": 0,
                            "actual_packet_error": 0,
                            "actual_ber": 0.0,
                            "actual_bit_errors": 0,
                            "crc_ok": 0,
                            "attempts": 0,
                            "channel_uses": 0,
                        }
                    else:
                        outcome = fixed_outcomes[selected]
                        row = {
                            "success": int(outcome["success"]),
                            "actual_packet_error": int(outcome["packet_error"]),
                            "actual_ber": outcome["bit_errors"] / simulator.PAYLOAD_BITS,
                            "actual_bit_errors": int(outcome["bit_errors"]),
                            "crc_ok": int(outcome["crc_ok"]),
                            "attempts": int(outcome["attempts"]),
                            "channel_uses": int(outcome["channel_uses"]),
                        }

                    decision_rows.append({
                        "random_seed": seed,
                        "channel_id": channel_id,
                        "snr_ebn0_db": snr_db,
                        "policy_threshold": threshold,
                        "selected_modulation": selected or "OUTAGE",
                        "outage": int(selected is None),
                        "predicted_per_selected": (
                            predicted_per[selected] if selected is not None else None
                        ),
                        **{f"predicted_per_{modulation}": predicted_per[modulation] for modulation in MODULATIONS},
                        **row,
                    })

        print(f"Completed seed {seed_index + 1}/{len(seeds)}: seed={seed}")

    opportunity_df = pd.DataFrame(opportunity_rows)
    decision_df = pd.DataFrame(decision_rows)

    adaptive_summary = summarize_policy_decisions(decision_df)
    fixed_summary = summarize_fixed_baselines(opportunity_df)
    fixed_by_snr_rows = []
    for (snr, strategy), group in fixed_summary.groupby(["snr_ebn0_db", "strategy"], sort=True):
        n = int(group["opportunities"].sum())
        errors = int(group["packet_error_count"].sum())
        successes = int(group["packet_success_count"].sum())
        low, high = wilson_interval(errors, n)
        success_low, success_high = wilson_interval(successes, n)
        outage_low, outage_high = wilson_interval(0, n)
        modulation = strategy.removeprefix("Fixed ")
        snr_opportunities = opportunity_df[opportunity_df["snr_ebn0_db"] == float(snr)]
        uses = int(snr_opportunities[f"channel_uses_{modulation}"].sum())
        fixed_by_snr_rows.append({
            "snr_ebn0_db": float(snr), "strategy": strategy,
            "opportunities": n, "transmissions": n, "transmission_rate": 1.0,
            "outage_rate": 0.0, "outage_ci_low": outage_low,
            "outage_ci_high": outage_high, "packet_error_count": errors,
            "packet_error_rate": errors / n if n else float("nan"),
            "per_ci_low": low, "per_ci_high": high,
            "packet_success_count": successes,
            "packet_success_rate": successes / n if n else 0.0,
            "success_ci_low": success_low, "success_ci_high": success_high,
            "delivered_bits": successes * PAYLOAD_BITS,
            "delivered_bits_per_opportunity": successes * PAYLOAD_BITS / n if n else 0.0,
            "goodput_bits_per_channel_use": successes * PAYLOAD_BITS / uses if uses else 0.0,
            "mean_harq_attempts": float(
                snr_opportunities[f"attempts_{modulation}"].mean()
            ),
        })
    fixed_by_snr = pd.DataFrame(fixed_by_snr_rows)

    adaptive_by_seed = adaptive_summary.copy()
    adaptive_by_threshold_rows = []
    for threshold, group in decision_df.groupby("policy_threshold", sort=True):
        adaptive_by_threshold_rows.append({
            "policy_threshold": float(threshold), **_adaptive_metrics(group)
        })
    adaptive_by_threshold = pd.DataFrame(adaptive_by_threshold_rows)
    adaptive_by_snr_rows = []
    for (threshold, snr), group in decision_df.groupby(
        ["policy_threshold", "snr_ebn0_db"], sort=True
    ):
        adaptive_by_snr_rows.append({
            "policy_threshold": float(threshold),
            "snr_ebn0_db": float(snr),
            **_adaptive_metrics(group),
        })
    adaptive_by_snr = pd.DataFrame(adaptive_by_snr_rows)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "decisions": output_dir / "ofdm_independent_validation_decisions.csv",
        "opportunities": output_dir / "ofdm_independent_validation_opportunities.csv",
        "adaptive_summary": output_dir / "ofdm_independent_validation_adaptive_summary.csv",
        "adaptive_by_seed": output_dir / "ofdm_independent_validation_by_seed.csv",
        "adaptive_by_snr": output_dir / "ofdm_independent_validation_by_snr.csv",
        "adaptive_by_threshold": output_dir / "ofdm_independent_validation_by_threshold.csv",
        "fixed_by_seed_snr": output_dir / "ofdm_independent_validation_fixed_baselines.csv",
        "fixed_by_snr": output_dir / "ofdm_independent_validation_fixed_by_snr.csv",
    }
    decision_df.to_csv(paths["decisions"], index=False)
    opportunity_df.to_csv(paths["opportunities"], index=False)
    adaptive_summary.to_csv(paths["adaptive_summary"], index=False)
    adaptive_by_seed.to_csv(paths["adaptive_by_seed"], index=False)
    adaptive_by_snr.to_csv(paths["adaptive_by_snr"], index=False)
    adaptive_by_threshold.to_csv(paths["adaptive_by_threshold"], index=False)
    fixed_summary.to_csv(paths["fixed_by_seed_snr"], index=False)
    fixed_by_snr.to_csv(paths["fixed_by_snr"], index=False)

    report = {
        "system": "SONA independent multi-seed OFDM policy validation",
        "seeds": seeds,
        "channels_per_seed": channels,
        "snr_points_ebn0_db": snrs,
        "thresholds": thresholds,
        "csi_mode": csi_mode,
        "payload_bits": PAYLOAD_BITS,
        "modulations": list(MODULATIONS),
        "adaptive_summary": adaptive_summary.to_dict(orient="records"),
        "adaptive_by_threshold": adaptive_by_threshold.to_dict(orient="records"),
        "adaptive_by_snr": adaptive_by_snr.to_dict(orient="records"),
        "fixed_by_seed_snr": fixed_summary.to_dict(orient="records"),
        "fixed_by_snr": fixed_by_snr.to_dict(orient="records"),
        "confidence_interval": "Wilson 95% intervals for binary PER and packet success rate. Trials are packet outcomes; channel-level clustering is not modeled.",
        "caveat": [
            "Synthetic Experiment 31 frequency-selective Rayleigh/AWGN simulation.",
            "Each adaptive threshold uses the paired stored fixed-modulation outcome for that same fresh channel, SNR, payload, and common-seed AWGN stream.",
            "Independent seed streams generate channels, payloads, pilot noise, and packet noise. No evaluation-dataset rows are loaded.",
            "Random Forest probabilities are not formal guarantees.",
            "Results are research simulation evidence, not real-world or 3GPP-certified performance.",
        ],
    }
    report_path = output_dir / "ofdm_independent_validation_report.json"
    def json_safe(value):
        if isinstance(value, dict):
            return {key: json_safe(item) for key, item in value.items()}
        if isinstance(value, list):
            return [json_safe(item) for item in value]
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            return None
        if isinstance(value, np.integer):
            return int(value)
        return value
    report_path.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False), encoding="utf-8")

    print("\nSAVED INDEPENDENT VALIDATION REPORTS")
    for path in [*paths.values(), report_path]:
        try:
            print(path.relative_to(ROOT))
        except ValueError:
            print(path)
    return decision_df, opportunity_df, adaptive_summary, adaptive_by_snr, fixed_summary


def main():
    parser = argparse.ArgumentParser(
        description="Run independent multi-seed SONA OFDM policy validation."
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[4401, 4402, 4403])
    parser.add_argument("--channels", type=int, default=30)
    parser.add_argument("--snrs", type=float, nargs="+", default=list(DEFAULT_SNRS))
    parser.add_argument("--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS))
    parser.add_argument("--csi-mode", choices=["LS", "Perfect CSI"], default="LS")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    run_validation(
        seeds=args.seeds,
        channels=args.channels,
        snrs=args.snrs,
        thresholds=args.thresholds,
        csi_mode=args.csi_mode,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
