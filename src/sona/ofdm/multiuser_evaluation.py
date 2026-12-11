"""Fresh paired multi-user OFDMA scheduler benchmark and reproducible reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .multiuser import (
    POLICIES, MultiUserOFDMConfig, generate_user_channels,
    observe_slot, run_slot_policies,
)

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "outputs" / "sona" / "multiuser_ofdm"
DEFAULT_SEEDS = (9101, 9102, 9103)
DEFAULT_SNRS = (0., 4., 8., 12., 16., 20.)


def _metrics(group, config):
    opportunities = len(group)
    attempts = int(group.transmission_available.sum())
    failures = int(group.packet_error.sum())
    successes = int(group.packet_success.sum())
    outages = int(group.outage.sum())
    delivered = int(group.delivered_bits.sum())
    slots = opportunities / config.users
    channel_uses = slots * config.slot_channel_uses
    user_delivered = group.groupby("user_id").delivered_bits.sum().reindex(range(config.users), fill_value=0).to_numpy(dtype=float)
    jain = float(user_delivered.sum() ** 2 / (config.users * np.sum(user_delivered ** 2))) if np.sum(user_delivered ** 2) else 0.
    return {
        "user_packet_opportunities": opportunities,
        "transmitted_user_packets": attempts,
        "successful_user_packets": successes,
        "failed_user_packets": failures,
        "outage_user_packets": outages,
        "packet_error_rate": failures / attempts if attempts else float("nan"),
        "packet_success_rate": successes / attempts if attempts else float("nan"),
        "opportunity_success_rate": successes / opportunities if opportunities else float("nan"),
        "availability_rate": attempts / opportunities if opportunities else 0.,
        "outage_rate": outages / opportunities if opportunities else 0.,
        "delivered_bits": delivered,
        "delivered_bits_per_user_opportunity": delivered / opportunities if opportunities else 0.,
        "goodput_bits_per_channel_use": delivered / channel_uses if channel_uses else 0.,
        "mean_allocated_subcarriers": float(group.allocated_subcarriers.mean()) if opportunities else 0.,
        "jain_fairness_index": jain,
        "channel_uses": channel_uses,
        "users": config.users,
    }


def _cluster_ci(group, config, reps, seed):
    if reps <= 0 or group.random_seed.nunique() < 2:
        return {}
    clusters = [frame for _, frame in group.groupby("random_seed", sort=False)]
    rng = np.random.default_rng(seed)
    names = ("packet_error_rate", "packet_success_rate", "opportunity_success_rate",
             "availability_rate", "outage_rate", "goodput_bits_per_channel_use",
             "delivered_bits_per_user_opportunity", "jain_fairness_index")
    values = {name: [] for name in names}
    for _ in range(reps):
        indices = rng.integers(0, len(clusters), len(clusters))
        sample = pd.concat([clusters[i] for i in indices], ignore_index=True)
        row = _metrics(sample, config)
        for name in names:
            values[name].append(row[name])
    result = {}
    for name, observations in values.items():
        result[f"{name}_ci_low"], result[f"{name}_ci_high"] = np.quantile(observations, [.025, .975]).tolist()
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


def run_multiuser_evaluation(
    seeds=DEFAULT_SEEDS, slots: int = 40, users: int = 4,
    snrs=DEFAULT_SNRS, nfft: int = 64, n_data_symbols: int = 4,
    bootstrap_replicates: int = 300, output_dir: str | Path = OUTPUT_DIR,
):
    """Compare schedulers on newly generated shared per-user radio conditions."""
    seeds = [int(seed) for seed in seeds]
    snrs = [float(snr) for snr in snrs]
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Provide unique nonnegative random seeds.")
    if slots < 1 or not snrs or not np.isfinite(snrs).all():
        raise ValueError("slots must be positive and SNR values finite/nonempty.")
    if bootstrap_replicates < 0:
        raise ValueError("bootstrap_replicates must be nonnegative.")
    config = MultiUserOFDMConfig(users=users, nfft=nfft, n_data_symbols=n_data_symbols)
    config.validate()

    packet_records, decision_records = [], []
    for seed_index, seed in enumerate(seeds):
        for snr_index, snr_db in enumerate(snrs):
            average_rates = {policy: np.ones(config.users, dtype=float) for policy in POLICIES}
            for slot in range(slots):
                rng = np.random.default_rng(seed + 100003 + snr_index * 10000019 + slot * 1009)
                taps = generate_user_channels(rng, config)
                observation = observe_slot(taps, snr_db, rng, config)
                decision_rows, outcome_rows, average_rates = run_slot_policies(
                    observation, POLICIES, slot, average_rates, config
                )
                for row in decision_rows:
                    decision_records.append({
                        "random_seed": seed, "snr_db_esn0": snr_db,
                        "slot_index": slot, "slot_channel_uses": config.slot_channel_uses,
                        **row,
                    })
                for row in outcome_rows:
                    packet_records.append({
                        "random_seed": seed, "snr_db_esn0": snr_db,
                        "slot_index": slot, "slot_channel_uses": config.slot_channel_uses,
                        **row,
                    })
        print(f"Completed multi-user OFDMA seed {seed_index + 1}/{len(seeds)} ({seed})")

    packets = pd.DataFrame(packet_records)
    decisions = pd.DataFrame(decision_records)
    summary_rows, snr_rows, seed_rows, user_rows = [], [], [], []
    for policy, group in packets.groupby("policy", sort=True):
        summary_rows.append({"policy": policy, **_metrics(group, config),
                             **_cluster_ci(group, config, bootstrap_replicates, 9201)})
    summary = pd.DataFrame(summary_rows)
    for (policy, snr), group in packets.groupby(["policy", "snr_db_esn0"], sort=True):
        snr_rows.append({"policy": policy, "snr_db_esn0": snr, **_metrics(group, config),
                         **_cluster_ci(group, config, bootstrap_replicates, 9301 + int(snr * 10))})
    by_snr = pd.DataFrame(snr_rows)
    for (policy, seed), group in packets.groupby(["policy", "random_seed"], sort=True):
        seed_rows.append({"policy": policy, "random_seed": seed, **_metrics(group, config)})
    by_seed = pd.DataFrame(seed_rows)
    for (policy, user), group in packets.groupby(["policy", "user_id"], sort=True):
        opportunities = len(group)
        delivered = int(group.delivered_bits.sum())
        user_rows.append({
            "policy": policy, "user_id": user,
            "user_packet_opportunities": opportunities,
            "availability_rate": float(group.transmission_available.mean()),
            "outage_rate": float(group.outage.mean()),
            "packet_error_rate": float(group.loc[group.transmission_available == 1, "packet_error"].mean())
            if group.transmission_available.any() else float("nan"),
            "delivered_bits": delivered,
            "delivered_bits_per_opportunity": delivered / opportunities if opportunities else 0.,
        })
    by_user = pd.DataFrame(user_rows)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "decisions": output / "multiuser_ofdm_resource_decisions.csv",
        "packets": output / "multiuser_ofdm_packet_results.csv",
        "summary": output / "multiuser_ofdm_summary.csv",
        "by_snr": output / "multiuser_ofdm_by_snr.csv",
        "by_seed": output / "multiuser_ofdm_by_seed.csv",
        "by_user": output / "multiuser_ofdm_by_user.csv",
    }
    decisions.to_csv(paths["decisions"], index=False)
    packets.to_csv(paths["packets"], index=False)
    summary.to_csv(paths["summary"], index=False)
    by_snr.to_csv(paths["by_snr"], index=False)
    by_seed.to_csv(paths["by_seed"], index=False)
    by_user.to_csv(paths["by_user"], index=False)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    chart_metrics = (("packet_error_rate", "Transmitted packet PER"),
                     ("outage_rate", "User opportunity outage"),
                     ("goodput_bits_per_channel_use", "Cell goodput"),
                     ("jain_fairness_index", "Jain user-throughput fairness"))
    for axis, (metric, title) in zip(axes.flat, chart_metrics):
        for policy, group in by_snr.groupby("policy"):
            axis.plot(group.snr_db_esn0, group[metric], marker="o", label=policy)
        axis.set(title=title, xlabel="Es/N0 (dB)", ylabel=metric.replace("_", " "))
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    fig.tight_layout()
    plot_path = output / "multiuser_ofdm_scheduler_comparison.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    report = {
        "analysis": "Independent paired multi-user OFDMA scheduling evaluation",
        "seeds": seeds, "slots_per_seed_per_snr": slots, "users": config.users,
        "snr_points_db_esn0": snrs, "nfft": config.nfft,
        "cyclic_prefix": config.cyclic_prefix, "data_symbols_per_slot": config.n_data_symbols,
        "channel_model": "Per-slot independent user-specific frequency-selective Rayleigh channels generated from normalized circular complex Gaussian taps. One SISO downlink channel per scheduled user.",
        "pilot_and_receiver": "Each user estimates its own per-subcarrier channel from one known unit-power full-band OFDM pilot symbol. Data uses uncoded Gray QPSK and pilot-based one-tap zero-forcing equalization with explicitly simulated complex AWGN.",
        "policies": {
            "ROUND_ROBIN": "Assign subcarriers cyclically across users, rotating the starting user each slot.",
            "MAX_RATE": "Select the user with highest estimated expected correct QPSK bits per resource element, 2(1-Pb), with Pb=0.5 erfc(sqrt(estimated Es/N0 / 2)); this is predicted utility, not measured goodput.",
            "PROPORTIONAL_FAIR": "Select the user maximizing predicted expected correct bits per resource element divided by that user's exponentially averaged predicted service per system-wide data resource element. The EWMA is updated from pilot-CSI predicted service on allocated resources, not binary packet ACKs; using whole-packet ACKs for this uncoded variable-size packet model makes one bit error collapse a user's average-throughput state. Actual packet outcomes remain measured independently.",
        },
        "pairing": "For every seed, SNR and slot, channel taps, pilot noise, payload bits and data noise are generated once. All three policies are evaluated on these same realizations. Decisions record each candidate user's CSI and predicted utility; packet records contain measured decoded bits, packet outcome, availability and outage.",
        "packet_definition": "One user packet per slot contains QPSK bits on the subcarriers allocated to that user across all data symbols. A transmission is available if the user receives at least one subcarrier; any erroneous payload bit makes that packet fail. A user allocated zero subcarriers is an outage opportunity.",
        "goodput_definition": "Successfully decoded payload bits summed over users divided by cell slot time-frequency uses including one pilot symbol and cyclic prefix. Each cell resource is counted once, even though all users have a packet opportunity per slot.",
        "confidence_intervals": f"Percentile 95% cluster bootstrap with {bootstrap_replicates} resamples of independent random-seed trajectories, preserving each trajectory's slots and proportional-fair state.",
        "limitations": ["Single-cell one-transmit-antenna OFDMA research model; no inter-cell interference, coding, CRC, HARQ, MIMO or standardized NR control channels.", "Channel-aware scheduling uses noisy pilot CSI; the analytical QPSK utility assumes AWGN after scalar equalization and is benchmarked against simulated packet outcomes."],
        "files": {**{key: str(value) for key, value in paths.items()}, "plot": str(plot_path)},
    }
    report_path = output / "multiuser_ofdm_report.json"
    report_path.write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False), encoding="utf-8")
    paths["report"] = report_path
    paths["plot"] = plot_path
    return {"decisions": decisions, "packets": packets, "summary": summary,
            "by_snr": by_snr, "by_seed": by_seed, "by_user": by_user, "paths": paths}


def main():
    parser = argparse.ArgumentParser(description="Independent multi-user OFDMA scheduling experiment")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--slots", type=int, default=40)
    parser.add_argument("--users", type=int, default=4)
    parser.add_argument("--snrs", type=float, nargs="+", default=list(DEFAULT_SNRS))
    parser.add_argument("--nfft", type=int, default=64)
    parser.add_argument("--data-symbols", type=int, default=4)
    parser.add_argument("--bootstrap-replicates", type=int, default=300)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    result = run_multiuser_evaluation(args.seeds, args.slots, args.users, args.snrs,
                                     args.nfft, args.data_symbols, args.bootstrap_replicates,
                                     args.output_dir)
    print("Saved multi-user OFDMA report:", result["paths"]["report"])
    print(result["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
