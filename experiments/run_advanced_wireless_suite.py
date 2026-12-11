"""Run selected advanced wireless studies into a shared SONA output root."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "sona" / "advanced_suite"


def run_suite(
    stages=("mobility", "mimo", "beamforming", "multiuser"),
    seeds=(7601, 7602, 7603), snrs=(0., 4., 8., 12., 16., 20.),
    channels=20, mobility_channels=4, mobility_steps=6,
    normalized_dopplers=(0., .01, .05, .1), multiuser_slots=40,
    users=4, nfft=64, n_data_symbols=4, bootstrap_replicates=300,
    output_root=DEFAULT_OUTPUT_ROOT,
):
    """Execute real simulation stages and write a manifest of their reports."""
    allowed = {"mobility", "mimo", "beamforming", "multiuser"}
    stages = tuple(stages)
    if not stages or len(set(stages)) != len(stages) or not set(stages) <= allowed:
        raise ValueError(f"stages must be unique values selected from {sorted(allowed)}.")
    output_root = Path(output_root)
    reports = {}
    for stage in stages:
        if stage == "mobility":
            from sona.ofdm.mobility_validation import run_mobility_validation

            result = run_mobility_validation(
                seeds=seeds, channels=mobility_channels, steps=mobility_steps,
                normalized_dopplers=normalized_dopplers, snrs=snrs,
                bootstrap_replicates=bootstrap_replicates,
                output_dir=output_root / "mobility",
            )
        elif stage == "mimo":
            from sona.mimo.evaluation import run_mimo_evaluation

            result = run_mimo_evaluation(
                seeds=seeds, channels=channels, snrs=snrs,
                n_data_symbols=n_data_symbols, bootstrap_replicates=bootstrap_replicates,
                output_dir=output_root / "mimo_2x2",
            )
        elif stage == "beamforming":
            from sona.mimo.beamforming_evaluation import run_beamforming_evaluation

            result = run_beamforming_evaluation(
                seeds=seeds, channels=channels, snrs=snrs,
                n_data_symbols=n_data_symbols, bootstrap_replicates=bootstrap_replicates,
                output_dir=output_root / "beamforming",
            )
        else:
            from sona.ofdm.multiuser_evaluation import run_multiuser_evaluation

            result = run_multiuser_evaluation(
                seeds=seeds, slots=multiuser_slots, users=users, snrs=snrs,
                nfft=nfft, n_data_symbols=n_data_symbols, bootstrap_replicates=bootstrap_replicates,
                output_dir=output_root / "multiuser_ofdm",
            )
        reports[stage] = str(result["paths"]["report"])
        print(f"Completed {stage}: {result['paths']['report']}")

    manifest = {
        "analysis": "Advanced SONA wireless simulation suite",
        "stages": list(stages), "seeds": [int(seed) for seed in seeds],
        "snr_points_db": [float(snr) for snr in snrs],
        "configuration": {
            "channels_per_seed": channels, "mobility_channels_per_seed": mobility_channels,
            "mobility_steps_per_channel": mobility_steps,
            "normalized_dopplers": [float(value) for value in normalized_dopplers],
            "multiuser_slots_per_seed_snr": multiuser_slots, "users": users, "nfft": nfft,
            "data_symbols": n_data_symbols, "bootstrap_replicates": bootstrap_replicates,
        },
        "reports": reports,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "advanced_wireless_suite_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def main():
    parser = argparse.ArgumentParser(description="Run selected SONA mobility, MIMO, beamforming and multi-user simulations.")
    parser.add_argument("--stages", nargs="+", choices=("mobility", "mimo", "beamforming", "multiuser"),
                        default=("mobility", "mimo", "beamforming", "multiuser"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[7601, 7602, 7603])
    parser.add_argument("--snrs", type=float, nargs="+", default=[0., 4., 8., 12., 16., 20.])
    parser.add_argument("--channels", type=int, default=20)
    parser.add_argument("--mobility-channels", type=int, default=4)
    parser.add_argument("--mobility-steps", type=int, default=6)
    parser.add_argument("--normalized-dopplers", type=float, nargs="+", default=[0., .01, .05, .1])
    parser.add_argument("--multiuser-slots", type=int, default=40)
    parser.add_argument("--users", type=int, default=4)
    parser.add_argument("--nfft", type=int, default=64)
    parser.add_argument("--data-symbols", type=int, default=4)
    parser.add_argument("--bootstrap-replicates", type=int, default=300)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    path = run_suite(
        stages=args.stages, seeds=args.seeds, snrs=args.snrs, channels=args.channels,
        mobility_channels=args.mobility_channels, mobility_steps=args.mobility_steps,
        normalized_dopplers=args.normalized_dopplers, multiuser_slots=args.multiuser_slots,
        users=args.users, nfft=args.nfft, n_data_symbols=args.data_symbols,
        bootstrap_replicates=args.bootstrap_replicates, output_root=args.output_root,
    )
    print(f"Advanced suite manifest: {path}")


if __name__ == "__main__":
    main()
