"""Fresh paired simulation benchmark for explainable OFDM RAN policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .controller import MODULATION_BITS, OFDMRANControllerV2, POLICY_NAMES
from .features import build_pilot_features
from .independent_validation import DEFAULT_SNRS, load_simulator
from .reliability_model import OFDMReliabilityModel

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "outputs" / "sona" / "controller_v2"
MODULATIONS = ("BPSK", "QPSK", "16QAM")
PAYLOAD_BITS = 256
DEFAULT_SEEDS = (5501, 5502, 5503)


def _summarize(group: pd.DataFrame) -> dict:
    n = len(group)
    tx = group[group.transmitted == 1]
    tx_count = len(tx)
    errors = int(tx.actual_packet_error.sum()) if tx_count else 0
    successes = int(tx.actual_success.sum()) if tx_count else 0
    uses = int(tx.channel_uses.sum()) if tx_count else 0
    delivered_bits = successes * PAYLOAD_BITS
    out = {
        "opportunities": n,
        "transmissions": tx_count,
        "transmission_availability": tx_count / n if n else 0.0,
        "outage_count": n - tx_count,
        "outage_rate": (n - tx_count) / n if n else 0.0,
        "packet_error_count": errors,
        "packet_error_rate": errors / tx_count if tx_count else float("nan"),
        "packet_success_count": successes,
        "packet_success_rate": successes / tx_count if tx_count else 0.0,
        "success_per_opportunity": successes / n if n else 0.0,
        "delivered_bits": delivered_bits,
        "delivered_bits_per_opportunity": delivered_bits / n if n else 0.0,
        "goodput_bits_per_channel_use": delivered_bits / uses if uses else 0.0,
        "mean_harq_attempts": float(tx.harq_attempts.mean()) if tx_count else 0.0,
        "mean_extra_harq_rounds": float((tx.harq_attempts - 1).mean()) if tx_count else 0.0,
        "mean_channel_uses_per_transmission": float(tx.channel_uses.mean()) if tx_count else 0.0,
    }
    for modulation in MODULATIONS:
        out[f"selected_{modulation}_count"] = int((group.selected_modulation == modulation).sum())
    out["selected_OUTAGE_count"] = int((group.selected_modulation == "OUTAGE").sum())
    transmitted_by_mod = tx.selected_modulation.value_counts()
    for modulation in MODULATIONS:
        out[f"transmitted_{modulation}_count"] = int(transmitted_by_mod.get(modulation, 0))
    return out


def _cluster_intervals(group: pd.DataFrame, replicates: int, seed: int) -> dict:
    """Cluster bootstrap over channels, retaining all paired SNR conditions."""
    if replicates <= 0:
        return {}
    clusters = [frame for _, frame in group.groupby(["random_seed", "channel_id"], sort=False)]
    if len(clusters) < 2:
        return {}
    rng = np.random.default_rng(seed)
    measures = {key: [] for key in (
        "packet_error_rate", "packet_success_rate", "outage_rate",
        "transmission_availability", "delivered_bits_per_opportunity",
        "goodput_bits_per_channel_use",
    )}
    for _ in range(replicates):
        take = rng.integers(0, len(clusters), size=len(clusters))
        sample = pd.concat([clusters[i] for i in take], ignore_index=True)
        metrics = _summarize(sample)
        for key in measures:
            value = metrics[key]
            if np.isfinite(value):
                measures[key].append(value)
    result = {}
    for key, values in measures.items():
        if values:
            result[f"{key}_ci_low"], result[f"{key}_ci_high"] = np.quantile(values, [.025, .975]).tolist()
        else:
            result[f"{key}_ci_low"] = result[f"{key}_ci_high"] = float("nan")
    return result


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


def run_controller_benchmark(
    seeds=DEFAULT_SEEDS,
    channels: int = 20,
    snrs=None,
    target_per: float = 0.10,
    csi_mode: str = "LS",
    throughput_weight: float = 1.0,
    reliability_weight: float = 1.0,
    failure_cost_efficiency: float = 4.0,
    bootstrap_replicates: int = 300,
    output_dir: str | Path = OUTPUT_DIR,
):
    seeds = [int(seed) for seed in seeds]
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Provide unique nonnegative seeds.")
    if channels < 1:
        raise ValueError("channels must be at least 1.")
    if snrs is None:
        snrs = list(DEFAULT_SNRS)
    snrs = [float(snr) for snr in snrs]
    if not snrs or not np.isfinite(snrs).all():
        raise ValueError("SNR values must be finite and nonempty.")
    if csi_mode not in ("LS", "Perfect CSI"):
        raise ValueError("csi_mode must be LS or Perfect CSI.")
    if bootstrap_replicates < 0:
        raise ValueError("bootstrap_replicates cannot be negative.")

    backend = load_simulator()
    model = OFDMReliabilityModel()
    controllers = {
        policy: OFDMRANControllerV2(
            target_per=target_per, policy=policy,
            throughput_weight=throughput_weight,
            reliability_weight=reliability_weight,
            failure_cost_efficiency=failure_cost_efficiency,
        )
        for policy in POLICY_NAMES
    }
    records = []
    for seed in seeds:
        channel_rng = np.random.default_rng(seed)
        payload_rng = np.random.default_rng(seed + 4000001)
        channels_bank = [backend.generate_channel(channel_rng) for _ in range(channels)]
        payloads = payload_rng.integers(0, 2, size=(channels, backend.PAYLOAD_BITS), dtype=np.uint8)
        for channel_id, taps in enumerate(channels_bank):
            for snr_index, snr_db in enumerate(snrs):
                feature_rng = np.random.default_rng(seed + 5000003 + channel_id * 1009 + snr_index * 17)
                features = build_pilot_features(backend, taps, snr_db, feature_rng)
                predictions = model.predict_per(features)
                outcomes = {}
                for mod_index, modulation in enumerate(MODULATIONS):
                    # Same payload/channel/SNR and the same AWGN RNG stream seed across
                    # modulations; waveform lengths differ, so this is paired common-random-number simulation.
                    packet_rng = np.random.default_rng(
                        seed + 6000007 + channel_id * 10007 + snr_index * 101
                    )
                    outcomes[modulation] = backend.simulate_packet(
                        payload=payloads[channel_id], channel_taps=taps,
                        snr_db=snr_db, modulation=modulation,
                        csi_mode=csi_mode, rng=packet_rng,
                    )
                policy_decisions = {
                    policy: controller.decide(predictions)
                    for policy, controller in controllers.items()
                }
                for policy, decision in policy_decisions.items():
                    modulation = decision["selected_modulation"]
                    outcome = outcomes.get(modulation) if modulation else None
                    row = {
                        "random_seed": seed, "channel_id": channel_id,
                        "snr_ebn0_db": snr_db, "policy": policy,
                        **features,
                        **{f"predicted_per_{m}": predictions[m] for m in MODULATIONS},
                        "selected_modulation": modulation or "OUTAGE",
                        "target_per": target_per,
                        "reliability_constraint": decision["reliability_constraint"],
                        "selected_predicted_per": decision["selected_predicted_per"],
                        "predicted_utility_spectral_efficiency": decision["predicted_utility_spectral_efficiency"],
                        "decision_reason": decision["decision_reason"],
                        "outage_reason": decision["outage_reason"],
                        "transmitted": int(outcome is not None),
                        "actual_packet_error": int(outcome["packet_error"]) if outcome else np.nan,
                        "actual_success": int(outcome["success"]) if outcome else np.nan,
                        "actual_bit_errors": int(outcome["bit_errors"]) if outcome else np.nan,
                        "crc_ok": int(outcome["crc_ok"]) if outcome else np.nan,
                        "harq_attempts": int(outcome["attempts"]) if outcome else 0,
                        "channel_uses": int(outcome["channel_uses"]) if outcome else 0,
                        "harq_max_attempts": backend.MAX_HARQ_ATTEMPTS,
                        "per_prediction_includes_harq": True,
                    }
                    records.append(row)
                for modulation, outcome in outcomes.items():
                    policy = f"fixed_{modulation}"
                    records.append({
                        "random_seed": seed, "channel_id": channel_id,
                        "snr_ebn0_db": snr_db, "policy": policy,
                        **features,
                        **{f"predicted_per_{m}": predictions[m] for m in MODULATIONS},
                        "selected_modulation": modulation,
                        "target_per": target_per,
                        "reliability_constraint": "fixed baseline; no AI eligibility gate",
                        "selected_predicted_per": predictions[modulation],
                        "predicted_utility_spectral_efficiency": np.nan,
                        "decision_reason": f"Fixed {modulation} baseline; no adaptive selection.",
                        "outage_reason": None, "transmitted": 1,
                        "actual_packet_error": int(outcome["packet_error"]),
                        "actual_success": int(outcome["success"]),
                        "actual_bit_errors": int(outcome["bit_errors"]),
                        "crc_ok": int(outcome["crc_ok"]),
                        "harq_attempts": int(outcome["attempts"]),
                        "channel_uses": int(outcome["channel_uses"]),
                        "harq_max_attempts": backend.MAX_HARQ_ATTEMPTS,
                        "per_prediction_includes_harq": True,
                    })
        print(f"Completed controller benchmark seed={seed}")

    decisions = pd.DataFrame(records)
    # Row-level expected utility is a policy decision score, not measured link goodput.
    grouping_dimensions = [(), ("snr_ebn0_db",), ("random_seed",)]
    summary_frames = []
    for dimensions in grouping_dimensions:
        group_cols = ["policy", *dimensions]
        rows = []
        for key, group in decisions.groupby(group_cols, sort=True):
            key = key if isinstance(key, tuple) else (key,)
            row = dict(zip(group_cols, key))
            row.update(_summarize(group))
            row.update(_cluster_intervals(group, bootstrap_replicates, 9901 + len(rows) + len(summary_frames) * 1000))
            rows.append(row)
        summary_frames.append(pd.DataFrame(rows))
    overall, by_snr, by_seed = summary_frames

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "decisions": output / "ofdm_controller_v2_decisions.csv",
        "overall": output / "ofdm_controller_v2_summary.csv",
        "by_snr": output / "ofdm_controller_v2_by_snr.csv",
        "by_seed": output / "ofdm_controller_v2_by_seed.csv",
    }
    decisions.to_csv(paths["decisions"], index=False)
    overall.to_csv(paths["overall"], index=False)
    by_snr.to_csv(paths["by_snr"], index=False)
    by_seed.to_csv(paths["by_seed"], index=False)
    report = {
        "analysis": "SONA intelligent OFDM RAN controller 2.0 paired independent benchmark",
        "seeds": seeds, "channels_per_seed": channels,
        "snr_points_ebn0_db": snrs, "target_per": target_per,
        "csi_mode": csi_mode,
        "policy_names": list(POLICY_NAMES) + [f"fixed_{m}" for m in MODULATIONS],
        "paired_conditions": "All policies use identical channel, pilot features, payload, and stored per-modulation packet outcomes for each seed/channel/SNR condition. No outcomes are used by the policy decision.",
        "per_definition": "Experiment 35 predicts packet error after up to three Experiment 31 Chase-combined HARQ attempts. Do not apply an additional predicted HARQ success multiplier.",
        "harq_control_limit": "The model has no predicted attempt-count distribution. HARQ attempts, channel uses, and goodput are measured outcomes only; throughput-aware utility cannot predict HARQ channel-use cost.",
        "throughput_utility": "Modulation bits/symbol times (1 - predicted post-HARQ PER), a spectral-efficiency proxy per opportunity; not measured bits/channel-use goodput.",
        "risk_utility": "throughput_weight times expected spectral-efficiency proxy minus reliability_weight times failure_cost_efficiency times predicted post-HARQ PER. Failure cost and weights are configurable and shown per decision.",
        "confidence_intervals": f"Percentile 95% cluster bootstrap, {bootstrap_replicates} resamples of (random_seed, channel_id), retaining all paired SNR observations.",
        "report_overall": overall.to_dict(orient="records"),
        "report_by_snr": by_snr.to_dict(orient="records"),
        "report_by_seed": by_seed.to_dict(orient="records"),
        "files": {name: str(path) for name, path in paths.items()},
    }
    report_path = output / "ofdm_controller_v2_report.json"
    report_path.write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False), encoding="utf-8")
    paths["report"] = report_path
    return {"decisions": decisions, "overall": overall, "by_snr": by_snr,
            "by_seed": by_seed, "paths": paths}


def main():
    parser = argparse.ArgumentParser(description="Fresh paired Controller 2.0 policy benchmark.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--channels", type=int, default=20)
    parser.add_argument("--snrs", type=float, nargs="+", default=list(DEFAULT_SNRS))
    parser.add_argument("--target-per", type=float, default=0.10)
    parser.add_argument("--csi-mode", choices=["LS", "Perfect CSI"], default="LS")
    parser.add_argument("--throughput-weight", type=float, default=1.0)
    parser.add_argument("--reliability-weight", type=float, default=1.0)
    parser.add_argument("--failure-cost-efficiency", type=float, default=4.0)
    parser.add_argument("--bootstrap-replicates", type=int, default=300)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    result = run_controller_benchmark(
        seeds=args.seeds, channels=args.channels, snrs=args.snrs,
        target_per=args.target_per, csi_mode=args.csi_mode,
        throughput_weight=args.throughput_weight,
        reliability_weight=args.reliability_weight,
        failure_cost_efficiency=args.failure_cost_efficiency,
        bootstrap_replicates=args.bootstrap_replicates,
        output_dir=args.output_dir,
    )
    print("Saved controller benchmark:", result["paths"]["report"])
    print(result["overall"].to_string(index=False))


if __name__ == "__main__":
    main()
