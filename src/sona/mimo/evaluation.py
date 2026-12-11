"""Independent paired SISO/2x2 MIMO-OFDM evaluation and reports."""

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

from .ofdm import MIMOOFDMConfig, generate_mimo_channel, simulate_mimo_packet, simulate_siso_packet

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "outputs" / "sona" / "mimo_2x2"
DEFAULT_SEEDS = (8701, 8702, 8703)
DEFAULT_SNRS = (0., 4., 8., 12., 16., 20.)
METHODS = ("SISO_MMSE", "MIMO_2x2_ZF", "MIMO_2x2_MMSE")


def _metrics(group):
    errors = int(group.packet_error.sum())
    packets = len(group)
    successes = packets - errors
    uses = int(group.channel_uses.sum())
    delivered = int(group.delivered_bits.sum())
    return {
        "packets": packets,
        "packet_error_count": errors,
        "packet_error_rate": errors / packets if packets else float("nan"),
        "packet_success_rate": successes / packets if packets else 0.0,
        "ber": float(group.ber.mean()) if packets else float("nan"),
        "channel_mse": float(group.channel_mse.mean()) if packets else float("nan"),
        "channel_nmse": float(group.channel_nmse.mean()) if packets else float("nan"),
        "delivered_bits": delivered,
        "goodput_bits_per_channel_use": delivered / uses if uses else 0.0,
        "runtime_seconds_per_packet": float(group.runtime_seconds.mean()) if packets else 0.0,
        "mean_payload_bits": float(group.payload_bits.mean()) if packets else 0.0,
        "mean_channel_uses": float(group.channel_uses.mean()) if packets else 0.0,
    }


def _cluster_ci(group, reps, seed):
    if reps <= 0:
        return {}
    clusters = [frame for _, frame in group.groupby(["random_seed", "channel_id"], sort=False)]
    if len(clusters) < 2:
        return {}
    rng = np.random.default_rng(seed)
    names = ("packet_error_rate", "packet_success_rate", "ber", "channel_mse", "channel_nmse", "goodput_bits_per_channel_use")
    values = {name: [] for name in names}
    for _ in range(reps):
        indices = rng.integers(0, len(clusters), len(clusters))
        sample = pd.concat([clusters[i] for i in indices], ignore_index=True)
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


def run_mimo_evaluation(
    seeds=DEFAULT_SEEDS, channels: int = 20, snrs=DEFAULT_SNRS,
    n_data_symbols: int = 4, bootstrap_replicates: int = 300,
    output_dir: str | Path = OUTPUT_DIR,
):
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
            channel_rng = np.random.default_rng(seed + 100003 + channel_id * 991)
            taps = generate_mimo_channel(channel_rng, config)
            payload_rng = np.random.default_rng(seed + 200003 + channel_id * 997)
            payload = payload_rng.integers(
                0, 2, (config.n_data_symbols, config.nfft, config.n_tx, 2), dtype=np.uint8
            )
            for snr_index, snr_db in enumerate(snrs):
                random_seed = seed + 300007 + channel_id * 1009 + snr_index * 101
                mimo = simulate_mimo_packet(
                    taps, snr_db, np.random.default_rng(random_seed), config, payload
                )
                siso = simulate_siso_packet(
                    taps, snr_db, np.random.default_rng(random_seed), config, payload
                )
                current = {"SISO_MMSE": siso, "MIMO_2x2_ZF": mimo["ZF"], "MIMO_2x2_MMSE": mimo["MMSE"]}
                for method, result in current.items():
                    records.append({
                        "random_seed": seed, "channel_id": channel_id,
                        "snr_db_esn0": snr_db, "method": method,
                        "n_tx": 1 if method == "SISO_MMSE" else 2,
                        "n_rx": 1 if method == "SISO_MMSE" else 2,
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
        print(f"Completed MIMO evaluation seed {seed_index + 1}/{len(seeds)} ({seed})")

    frame = pd.DataFrame(records)
    summary_rows, snr_rows, seed_rows = [], [], []
    for method, group in frame.groupby("method", sort=True):
        summary_rows.append({"method": method, **_metrics(group), **_cluster_ci(group, bootstrap_replicates, 8701)})
    summary = pd.DataFrame(summary_rows)
    for (method, snr), group in frame.groupby(["method", "snr_db_esn0"], sort=True):
        snr_rows.append({"method": method, "snr_db_esn0": snr, **_metrics(group),
                         **_cluster_ci(group, bootstrap_replicates, 8801 + int(snr * 10))})
    by_snr = pd.DataFrame(snr_rows)
    for (method, seed), group in frame.groupby(["method", "random_seed"], sort=True):
        seed_rows.append({"method": method, "random_seed": seed, **_metrics(group)})
    by_seed = pd.DataFrame(seed_rows)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "packets": output / "mimo_2x2_packet_results.csv",
        "summary": output / "mimo_2x2_summary.csv",
        "by_snr": output / "mimo_2x2_by_snr.csv",
        "by_seed": output / "mimo_2x2_by_seed.csv",
    }
    frame.to_csv(paths["packets"], index=False)
    summary.to_csv(paths["summary"], index=False)
    by_snr.to_csv(paths["by_snr"], index=False)
    by_seed.to_csv(paths["by_seed"], index=False)
    for metric, title, filename in (("ber", "BER vs Es/N0", "mimo_ber_vs_snr.png"),
                                   ("goodput_bits_per_channel_use", "Goodput vs Es/N0", "mimo_goodput_vs_snr.png"),
                                   ("channel_nmse", "Channel estimation NMSE vs Es/N0", "mimo_channel_nmse_vs_snr.png")):
        fig, ax = plt.subplots(figsize=(8, 5))
        for method, group in by_snr.groupby("method"):
            ax.plot(group.snr_db_esn0, group[metric], marker="o", label=method)
        ax.set(title=title, xlabel="Es/N0 (dB)", ylabel=metric.replace("_", " "))
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)
    report = {
        "analysis": "Independent paired SISO versus 2x2 MIMO-OFDM research evaluation",
        "seeds": seeds, "channel_realizations_per_seed": channels,
        "snr_points_db_esn0": snrs, "nfft": config.nfft,
        "snr_convention": "Es/N0 per normalized QPSK stream before 1/sqrt(Nt) total-power normalization; total transmit data power is held constant across antenna count.",
        "cyclic_prefix": config.cyclic_prefix,
        "channel_tap_powers": list(np.asarray(config.tap_powers) / np.sum(config.tap_powers)),
        "methods": list(METHODS), "spatial_modulation": "QPSK uncoded spatial multiplexing",
        "channel_model": "Independent frequency-selective circular complex Gaussian MIMO tap matrices. Each transmit stream is scaled by 1/sqrt(Nt) to maintain unit aggregate transmit data power. CP covers channel memory.",
        "pilot_estimation": "Orthogonal full-band pilots, one OFDM symbol per transmit antenna, least-squares H[k,r,t] estimate; pilot overhead is included in resource-use goodput denominator.",
        "matrix_model": "For each subcarrier k: H[k] shape [Nr,Nt], x[k] shape [Nt], y[k]=H[k]x[k]+n[k] shape [Nr].",
        "detectors": {"ZF": "x_hat=(H^H H)^-1 H^H y using Sionna zf_equalizer.",
                      "MMSE": "Sionna lmmse_equalizer forms G=H^H(H H^H+N0 I)^-1 and returns diag(GH)^-1 G y; diagonal normalization preserves hard decisions and provides per-stream effective-noise scaling."},
        "siso_pairing": "SISO uses the (rx0,tx0) channel submatrix and the first spatial stream payload bits from the same generated MIMO channel and packet conditions.",
        "packet_definition": "Uncoded packet failure if any QPSK payload bit is wrong. No HARQ or CRC is included in this initial MIMO subsystem.",
        "goodput_definition": "Successfully delivered uncoded payload bits divided by OFDM time samples for pilot and data symbols including CP; concurrent spatial streams share the same resource-use time denominator.",
        "confidence_intervals": f"Percentile 95% cluster bootstrap with {bootstrap_replicates} resamples of (seed, channel_id), preserving all SNR results per channel.",
        "computational_cost": "Per-packet receiver detector wall-clock seconds are recorded; environment-dependent and includes Sionna/Torch call overhead.",
        "sionna_version": str(getattr(sionna, "__version__", "unknown")),
        "limitations": ["Simplified research MIMO-OFDM link, not standards-compliant NR.", "No coding, CRC, HARQ, mobility, precoding, or spatial scheduling in this initial MIMO link.", "Pilot LS estimation is included; perfect CSI is not used.", "Experiment 35 PER model is not reused or claimed valid for MIMO."],
        "files": {key: str(path) for key, path in paths.items()},
    }
    report_path = output / "mimo_2x2_report.json"
    report_path.write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False), encoding="utf-8")
    paths["report"] = report_path
    return {"packets": frame, "summary": summary, "by_snr": by_snr,
            "by_seed": by_seed, "paths": paths}


def main():
    parser = argparse.ArgumentParser(description="Independent SISO/2x2 MIMO-OFDM simulation")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--channels", type=int, default=20)
    parser.add_argument("--snrs", type=float, nargs="+", default=list(DEFAULT_SNRS))
    parser.add_argument("--data-symbols", type=int, default=4)
    parser.add_argument("--bootstrap-replicates", type=int, default=300)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    result = run_mimo_evaluation(args.seeds, args.channels, args.snrs,
                                 args.data_symbols, args.bootstrap_replicates,
                                 args.output_dir)
    print("Saved MIMO report:", result["paths"]["report"])
    print(result["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
