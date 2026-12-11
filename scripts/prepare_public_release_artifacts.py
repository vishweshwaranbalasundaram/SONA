"""Build a small, path-sanitized snapshot from completed SONA study reports.

This utility copies selected aggregate columns and published result figures into
``outputs/sona/public_release/``. It does not modify or delete source reports.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "sona" / "public_release"

COMMON_LINK_METRICS = [
    "packets",
    "packet_error_count",
    "packet_error_rate",
    "packet_success_rate",
    "ber",
    "delivered_bits",
    "goodput_bits_per_channel_use",
    "packet_error_rate_ci_low",
    "packet_error_rate_ci_high",
    "packet_success_rate_ci_low",
    "packet_success_rate_ci_high",
    "goodput_bits_per_channel_use_ci_low",
    "goodput_bits_per_channel_use_ci_high",
]

LINK_TABLES = {
    "mimo_2x2_summary.csv": (
        "outputs/sona/mimo_2x2/mimo_2x2_summary.csv",
        ["method", *COMMON_LINK_METRICS],
    ),
    "mimo_2x2_by_snr.csv": (
        "outputs/sona/mimo_2x2/mimo_2x2_by_snr.csv",
        ["method", "snr_db", *COMMON_LINK_METRICS],
    ),
    "mimo_2x2_by_seed.csv": (
        "outputs/sona/mimo_2x2/mimo_2x2_by_seed.csv",
        ["method", "seed", "snr_db", *COMMON_LINK_METRICS],
    ),
    "beamforming_summary.csv": (
        "outputs/sona/beamforming/beamforming_summary.csv",
        ["method", *COMMON_LINK_METRICS],
    ),
    "beamforming_by_snr.csv": (
        "outputs/sona/beamforming/beamforming_by_snr.csv",
        ["method", "snr_db", *COMMON_LINK_METRICS],
    ),
    "beamforming_by_seed.csv": (
        "outputs/sona/beamforming/beamforming_by_seed.csv",
        ["method", "seed", "snr_db", *COMMON_LINK_METRICS],
    ),
}

MULTIUSER_METRICS = [
    "user_packet_opportunities",
    "transmitted_user_packets",
    "successful_user_packets",
    "failed_user_packets",
    "outage_user_packets",
    "packet_error_rate",
    "packet_success_rate",
    "availability_rate",
    "outage_rate",
    "delivered_bits",
    "delivered_bits_per_user_opportunity",
    "goodput_bits_per_channel_use",
    "jain_fairness_index",
    "packet_error_rate_ci_low",
    "packet_error_rate_ci_high",
    "packet_success_rate_ci_low",
    "packet_success_rate_ci_high",
    "outage_rate_ci_low",
    "outage_rate_ci_high",
    "goodput_bits_per_channel_use_ci_low",
    "goodput_bits_per_channel_use_ci_high",
]

for suffix, dimension in (("summary", []), ("by_snr", ["snr_db"]), ("by_seed", ["seed", "snr_db"])):
    LINK_TABLES[f"multiuser_ofdm_{suffix}.csv"] = (
        f"outputs/sona/multiuser_ofdm/multiuser_ofdm_{suffix}.csv",
        ["policy", *dimension, *MULTIUSER_METRICS],
    )

VALIDATION_METRICS = [
    "opportunities",
    "transmissions",
    "transmission_rate",
    "outage_rate",
    "outage_ci_low",
    "outage_ci_high",
    "packet_error_count",
    "packet_error_rate",
    "per_ci_low",
    "per_ci_high",
    "packet_success_count",
    "packet_success_rate",
    "success_ci_low",
    "success_ci_high",
    "success_rate_per_opportunity",
    "delivered_bits",
    "delivered_bits_per_opportunity",
    "goodput_bits_per_channel_use",
    "mean_harq_attempts",
]

LINK_TABLES.update(
    {
        "ofdm_policy_by_threshold.csv": (
            "outputs/sona/ofdm_independent_validation_by_threshold.csv",
            ["policy_threshold", *VALIDATION_METRICS],
        ),
        "ofdm_policy_by_snr.csv": (
            "outputs/sona/ofdm_independent_validation_by_snr.csv",
            ["policy_threshold", "snr_ebn0_db", *VALIDATION_METRICS],
        ),
        "ofdm_policy_by_seed.csv": (
            "outputs/sona/ofdm_independent_validation_by_seed.csv",
            ["random_seed", "policy_threshold", *VALIDATION_METRICS],
        ),
        "ofdm_fixed_baselines_by_snr.csv": (
            "outputs/sona/ofdm_independent_validation_fixed_by_snr.csv",
            ["snr_ebn0_db", "strategy", *VALIDATION_METRICS],
        ),
        "ofdm_fixed_baselines_by_seed_snr.csv": (
            "outputs/sona/ofdm_independent_validation_fixed_baselines.csv",
            ["random_seed", "snr_ebn0_db", "strategy", *VALIDATION_METRICS],
        ),
    }
)

CONTROLLER_METRICS = [
    "opportunities",
    "transmissions",
    "transmission_availability",
    "outage_count",
    "outage_rate",
    "packet_error_count",
    "packet_error_rate",
    "packet_success_count",
    "packet_success_rate",
    "success_per_opportunity",
    "delivered_bits",
    "delivered_bits_per_opportunity",
    "goodput_bits_per_channel_use",
    "mean_harq_attempts",
    "mean_extra_harq_rounds",
    "selected_BPSK_count",
    "selected_QPSK_count",
    "selected_16QAM_count",
    "selected_OUTAGE_count",
    "packet_error_rate_ci_low",
    "packet_error_rate_ci_high",
    "packet_success_rate_ci_low",
    "packet_success_rate_ci_high",
    "outage_rate_ci_low",
    "outage_rate_ci_high",
    "goodput_bits_per_channel_use_ci_low",
    "goodput_bits_per_channel_use_ci_high",
]

for suffix, dimension in (("summary", []), ("by_snr", ["snr_ebn0_db"]), ("by_seed", ["random_seed"])):
    LINK_TABLES[f"controller_v2_{suffix}.csv"] = (
        f"outputs/sona/controller_v2/ofdm_controller_v2_{suffix}.csv",
        ["policy", *dimension, *CONTROLLER_METRICS],
    )

MOBILITY_METRICS = [
    "opportunities",
    "transmissions",
    "transmission_availability",
    "outage_rate",
    "packet_error_rate",
    "packet_success_rate",
    "delivered_bits_per_opportunity",
    "goodput_bits_per_channel_use",
    "mean_harq_attempts",
    "selected_BPSK",
    "selected_QPSK",
    "selected_16QAM",
    "selected_OUTAGE",
    "packet_error_rate_ci_low",
    "packet_error_rate_ci_high",
    "packet_success_rate_ci_low",
    "packet_success_rate_ci_high",
    "outage_rate_ci_low",
    "outage_rate_ci_high",
    "goodput_bits_per_channel_use_ci_low",
    "goodput_bits_per_channel_use_ci_high",
]

for suffix, dimension in (("summary", []), ("by_snr", ["snr_db"]), ("by_seed", ["seed", "snr_db"])):
    LINK_TABLES[f"mobility_{suffix}.csv"] = (
        f"outputs/sona/mobility/ofdm_mobility_{suffix}.csv",
        ["mobility_mode", "normalized_doppler", *dimension, *MOBILITY_METRICS],
    )

FIGURES = {
    "beamforming_goodput_vs_snr.png": "outputs/sona/beamforming/beamforming_goodput_vs_snr.png",
    "multiuser_ofdm_scheduler_comparison.png": "outputs/sona/multiuser_ofdm/multiuser_ofdm_scheduler_comparison.png",
    "ofdm_bpsk_reliability_diagnostics.png": "outputs/sona/ofdm_per_diagnostics_bpsk.png",
}

WINDOWS_ABSOLUTE_PATH = re.compile(r"(?:^|\s)[A-Za-z]:[\\/]")


def copy_sanitized_csv(name: str, source_relative: str, requested_fields: list[str]) -> dict[str, object]:
    source = ROOT / source_relative
    if not source.is_file():
        raise FileNotFoundError(f"Required report table is missing: {source_relative}")

    with source.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"Report table has no header: {source_relative}")
        fields = [field for field in requested_fields if field in reader.fieldnames]
        if not fields:
            raise ValueError(f"No selected summary columns exist in {source_relative}")
        rows = [{field: row.get(field, "") for field in fields} for row in reader]

    if any(WINDOWS_ABSOLUTE_PATH.search(value or "") for row in rows for value in row.values()):
        raise ValueError(f"Refusing to publish machine-specific paths from {source_relative}")

    destination = OUTPUT / name
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {
        "file": name,
        "source": source_relative,
        "rows": len(rows),
        "columns": fields,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure_directory = OUTPUT / "figures"
    figure_directory.mkdir(exist_ok=True)

    tables = [
        copy_sanitized_csv(name, source, fields)
        for name, (source, fields) in sorted(LINK_TABLES.items())
    ]
    figures = []
    for name, source_relative in sorted(FIGURES.items()):
        source = ROOT / source_relative
        if not source.is_file():
            raise FileNotFoundError(f"Required result figure is missing: {source_relative}")
        destination = figure_directory / name
        shutil.copyfile(source, destination)
        figures.append({"file": f"figures/{name}", "source": source_relative})

    metadata = {
        "project": "SONA — AI-Native 6G RAN Intelligence System",
        "description": "Selected aggregate outputs copied from completed simulator studies. No results are regenerated by this preparation utility.",
        "generator": "scripts/prepare_public_release_artifacts.py",
        "tables": tables,
        "figures": figures,
        "privacy": "Only an explicit set of aggregate columns is copied; machine-specific paths and packet-level traces are excluded.",
    }
    (OUTPUT / "public_release_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Prepared {len(tables)} aggregate tables and {len(figures)} figures in outputs/sona/public_release/")


if __name__ == "__main__":
    main()
