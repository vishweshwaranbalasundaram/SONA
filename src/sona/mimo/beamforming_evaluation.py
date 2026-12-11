"""Independent paired evaluation of pilot-estimated SVD beamforming."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sionna

from .beamforming import simulate_svd_beamforming_packet
from .ofdm import MIMOOFDMConfig, generate_mimo_channel, simulate_mimo_packet, simulate_siso_packet

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "outputs" / "sona" / "beamforming"
DEFAULT_SEEDS = (8801, 8802, 8803)
DEFAULT_SNRS = (0., 4., 8., 12., 16., 20.)
METHODS = ("SISO_MMSE", "MIMO_2x2_ZF", "MIMO_2x2_MMSE", "SVD_BEAMFORMING")


def _metrics(group):
    packets = len(group)
    failures = int(group.packet_error.sum())
    uses = int(group.channel_uses.sum())
    delivered = int(group.delivered_bits.sum())
    return {
        "packets": packets,
        "packet_error_count": failures,
        "packet_error_rate": failures / packets if packets else float("nan"),
        "packet_success_rate": 1. - failures / packets if packets else float("nan"),
        "ber": float(group.ber.mean()) if packets else float("nan"),
        "channel_mse": float(group.channel_mse.mean()) if packets else float("nan"),
        "channel_nmse": float(group.channel_nmse.mean()) if packets else float("nan"),
        "delivered_bits": delivered,
        "goodput_bits_per_channel_use": delivered / uses if uses else 0.,
        "runtime_seconds_per_packet": float(group.runtime_seconds.mean()) if packets else 0.,
        "mean_payload_bits": float(group.payload_bits.mean()) if packets else 0.,
        "mean_channel_uses": float(group.channel_uses.mean()) if packets else 0.,
    }


def _cluster_ci(group, reps, seed):
    if reps <= 0:
        return {}
    clusters = [frame for _, frame in group.groupby(["random_seed", "channel_id"], sort=False)]
    if len(clusters) < 2:
        return {}
    rng = np.random.default_rng(seed)
    names = ("packet_error_rate", "packet_success_rate", "ber", "channel_mse",
             "channel_nmse", "goodput_bits_per_channel_use")
    values = {name: [] for name in names}
    for _ in range(reps):
        sample = pd.concat([clusters[i] for i in rng.integers(0, len(clusters), len(clusters))], ignore_index=True)
        row = _metrics(sample)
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


def run_beamforming_evaluation(
    seeds=DEFAULT_SEEDS, channels: int = 20, snrs=DEFAULT_SNRS,
    n_data_symbols: int = 4, bootstrap_replicates: int = 300,
    output_dir: str | Path = OUTPUT_DIR,
):
    """Run fresh channel/payload trials and compare four receiver strategies.

    All methods see each generated channel realization, SNR and common payload
    bits. Single-stream methods use the first stream of the common two-stream
    payload. Distinct methods have method-specific receiver-noise streams; the
    channel and payload are paired exactly.
    """
    seeds = [int(seed) for seed in seeds]
    snrs = [float(snr) for snr in snrs]
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Provide unique nonnegative seeds.")
    if channels < 1 or not snrs or not np.isfinite(snrs).all():
        raise ValueError("channels must be positive and SNR values finite/nonempty.")
    if bootstrap_replicates < 0:
        raise ValueError("bootstrap_replicates must be nonnegative.")
    config = MIMOOFDMConfig(n_data_symbols=n_data_symbols)
    config.validate()
    records = []
    for seed_index, seed in enumerate(seeds):
        for channel_id in range(channels):
            taps = generate_mimo_channel(np.random.default_rng(seed + 100003 + channel_id * 991), config)
            payload = np.random.default_rng(seed + 200003 + channel_id * 997).integers(
                0, 2, (config.n_data_symbols, config.nfft, config.n_tx, 2), dtype=np.uint8
            )
            for snr_index, snr_db in enumerate(snrs):
                condition_seed = seed + 300007 + channel_id * 1009 + snr_index * 101
                mimo = simulate_mimo_packet(taps, snr_db, np.random.default_rng(condition_seed), config, payload)
                siso = simulate_siso_packet(taps, snr_db, np.random.default_rng(condition_seed + 1), config, payload)
                beam = simulate_svd_beamforming_packet(
                    taps, snr_db, np.random.default_rng(condition_seed + 2), config, payload[:, :, 0, :]
                )
                current = {
                    "SISO_MMSE": siso,
                    "MIMO_2x2_ZF": mimo["ZF"],
                    "MIMO_2x2_MMSE": mimo["MMSE"],
                    "SVD_BEAMFORMING": beam,
                }
                for method, result in current.items():
                    records.append({
                        "random_seed": seed, "channel_id": channel_id,
                        "snr_db_esn0": snr_db, "method": method,
                        "n_tx": 1 if method == "SISO_MMSE" else 2,
                        "n_rx": 1 if method == "SISO_MMSE" else 2,
                        "spatial_streams": 1 if method in ("SISO_MMSE", "SVD_BEAMFORMING") else 2,
                        "packet_error": int(result["packet_error"]),
                        "ber": float(result["ber"]),
                        "channel_mse": float(result["channel_mse"]),
                        "channel_nmse": float(result["channel_nmse"]),
                        "payload_bits": int(result["payload_bits"]),
                        "delivered_bits": int(result["delivered_bits"]),
                        "channel_uses": int(result["channel_uses"]),
                        "goodput_bits_per_channel_use": float(result["goodput_bits_per_channel_use"]),
                        "runtime_seconds": float(result["runtime_seconds"]),
                        "pilot_ofdm_symbols": int(result["pilot_ofdm_symbols"]),
                        "data_ofdm_symbols": int(result["data_ofdm_symbols"]),
                    })
        print(f"Completed beamforming evaluation seed {seed_index + 1}/{len(seeds)} ({seed})")

    frame = pd.DataFrame(records)
    summary_rows, snr_rows, seed_rows = [], [], []
    for method, group in frame.groupby("method", sort=True):
        summary_rows.append({"method": method, **_metrics(group), **_cluster_ci(group, bootstrap_replicates, 8901)})
    summary = pd.DataFrame(summary_rows)
    for (method, snr), group in frame.groupby(["method", "snr_db_esn0"], sort=True):
        snr_rows.append({"method": method, "snr_db_esn0": snr, **_metrics(group),
                         **_cluster_ci(group, bootstrap_replicates, 9001 + int(snr * 10))})
    by_snr = pd.DataFrame(snr_rows)
    for (method, seed), group in frame.groupby(["method", "random_seed"], sort=True):
        seed_rows.append({"method": method, "random_seed": seed, **_metrics(group)})
    by_seed = pd.DataFrame(seed_rows)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "packets": output / "beamforming_packet_results.csv",
        "summary": output / "beamforming_summary.csv",
        "by_snr": output / "beamforming_by_snr.csv",
        "by_seed": output / "beamforming_by_seed.csv",
    }
    frame.to_csv(paths["packets"], index=False)
    summary.to_csv(paths["summary"], index=False)
    by_snr.to_csv(paths["by_snr"], index=False)
    by_seed.to_csv(paths["by_seed"], index=False)
    for metric, title, filename in (("ber", "BER vs Es/N0", "beamforming_ber_vs_snr.png"),
                                   ("packet_error_rate", "Packet error rate vs Es/N0", "beamforming_per_vs_snr.png"),
                                   ("goodput_bits_per_channel_use", "Goodput vs Es/N0", "beamforming_goodput_vs_snr.png")):
        fig, ax = plt.subplots(figsize=(8, 5))
        for method, group in by_snr.groupby("method"):
            ax.plot(group.snr_db_esn0, group[metric], marker="o", label=method)
        ax.set(title=title, xlabel="Es/N0 (dB)", ylabel=metric.replace("_", " "))
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)
    report = {
        "analysis": "Independent paired SISO, 2x2 spatial multiplexing and pilot-estimated SVD beamforming evaluation",
        "seeds": seeds, "channel_realizations_per_seed": channels,
        "snr_points_db_esn0": snrs, "nfft": config.nfft,
        "snr_convention": "Es/N0 per normalized QPSK stream; all single-stream methods use unit total transmit data power and spatial multiplexing divides each stream by sqrt(Nt).",
        "cyclic_prefix": config.cyclic_prefix,
        "channel_model": "Independent frequency-selective circular complex Gaussian MIMO tap matrices; identical channel realizations and SNR/payload conditions are paired across methods.",
        "pilot_estimation": "Orthogonal full-band pilots, one OFDM symbol per transmit antenna, least-squares H[k,r,t] estimate. The beamformer and combiner are computed from that noisy estimate.",
        "beamforming": "For every subcarrier, compute the dominant left and right singular vectors U[:,0], V[:,0] of estimated H; transmit one QPSK stream using V[:,0], combine using U[:,0]^H, and equalize by the estimated scalar channel. This is rank-one maximum-gain spatial beamforming based on pilot CSI.",
        "comparison": "SISO uses the same MIMO channel's (rx0,tx0) link and first payload stream; MIMO ZF/MMSE use both spatial streams; beamforming uses that same first stream. Independent method-specific receiver noise streams are generated from deterministic seeds.",
        "packet_definition": "Uncoded packet failure if any QPSK payload bit is incorrect. No CRC, coding, HARQ, mobility or Experiment 35 PER prediction is included.",
        "goodput_definition": "Successfully decoded payload bits divided by OFDM time samples for pilot and data symbols including CP. Spatial streams share the same resource-time denominator; the one-stream beamforming payload therefore carries half the bits of the two-stream MIMO mode.",
        "confidence_intervals": f"Percentile 95% cluster bootstrap with {bootstrap_replicates} resamples of (seed, channel_id), preserving all SNR points per channel.",
        "sionna_version": str(getattr(sionna, "__version__", "unknown")),
        "files": {key: str(path) for key, path in paths.items()},
    }
    report_path = output / "beamforming_report.json"
    report_path.write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False), encoding="utf-8")
    paths["report"] = report_path
    return {"packets": frame, "summary": summary, "by_snr": by_snr, "by_seed": by_seed, "paths": paths}


def main():
    parser = argparse.ArgumentParser(description="Independent SVD beamforming OFDM evaluation")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--channels", type=int, default=20)
    parser.add_argument("--snrs", type=float, nargs="+", default=list(DEFAULT_SNRS))
    parser.add_argument("--data-symbols", type=int, default=4)
    parser.add_argument("--bootstrap-replicates", type=int, default=300)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    result = run_beamforming_evaluation(args.seeds, args.channels, args.snrs, args.data_symbols,
                                       args.bootstrap_replicates, args.output_dir)
    print("Saved beamforming report:", result["paths"]["report"])
    print(result["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
