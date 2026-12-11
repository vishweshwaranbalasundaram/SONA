"""Unified run configuration and report adapters for SONA's distinct PHYs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any
import uuid

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = PROJECT_ROOT / "outputs" / "sona" / "runs"
SUPPORTED_MODES = ("siso", "ofdm", "mobility", "mimo_beamforming", "multiuser_ofdma")


@dataclass(frozen=True)
class SONARunConfig:
    """Mode-specific settings carried in one JSON-serializable configuration."""

    mode: str = "siso"
    seed: int = 2026
    seeds: tuple[int, ...] | None = None
    snr_db: float = 12.0
    snrs: tuple[float, ...] | None = None
    payload_bits: int = 2048
    num_packets: int = 10
    modulation: str = "AI_ADAPTIVE"
    target_ber: float = 0.01
    target_per: float = 0.10
    best_effort_fallback: bool = False
    allow_out_of_domain: bool = False
    csi_mode: str = "LS"
    controller_policy: str = "existing_sona"
    throughput_weight: float = 1.0
    reliability_weight: float = 1.0
    failure_cost_efficiency: float = 4.0
    channels: int = 3
    steps: int = 4
    normalized_dopplers: tuple[float, ...] = (0.0, 0.05)
    slots: int = 8
    users: int = 4
    nfft: int = 64
    n_data_symbols: int = 2
    bootstrap_replicates: int = 100
    model_artifact_path: str | None = None
    output_root: str | None = None

    @property
    def random_seeds(self) -> tuple[int, ...]:
        return tuple(self.seeds) if self.seeds is not None else tuple(
            self.seed + offset for offset in range(3)
        )

    @property
    def snr_values(self) -> tuple[float, ...]:
        return tuple(float(snr) for snr in self.snrs) if self.snrs is not None else (float(self.snr_db),)

    def validate(self) -> None:
        def finite_real(value):
            return (not isinstance(value, bool)
                    and isinstance(value, (int, float, np.number))
                    and bool(np.isfinite(value)))

        if self.mode not in SUPPORTED_MODES:
            raise ValueError(f"mode must be one of {SUPPORTED_MODES}.")
        integer_fields = {
            "seed": self.seed, "num_packets": self.num_packets, "payload_bits": self.payload_bits,
            "channels": self.channels, "steps": self.steps, "slots": self.slots,
            "users": self.users, "nfft": self.nfft, "n_data_symbols": self.n_data_symbols,
            "bootstrap_replicates": self.bootstrap_replicates,
        }
        invalid_integers = [name for name, value in integer_fields.items()
                            if isinstance(value, bool) or not isinstance(value, (int, np.integer))]
        if invalid_integers:
            raise ValueError(f"Integer configuration fields must be integers: {invalid_integers}")
        if self.seed < 0:
            raise ValueError("seed must be a nonnegative integer.")
        try:
            seeds = self.random_seeds
        except (TypeError, ValueError) as exc:
            raise ValueError("seeds must be nonempty, unique, nonnegative integers.") from exc
        if (not seeds or any(isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) for seed in seeds)
                or len(set(seeds)) != len(seeds) or min(seeds) < 0):
            raise ValueError("seeds must be nonempty, unique, nonnegative integers.")
        try:
            snrs = self.snr_values
        except (TypeError, ValueError) as exc:
            raise ValueError("SNR values must be finite numbers.") from exc
        if not snrs or not np.isfinite(snrs).all():
            raise ValueError("SNR values must be finite and nonempty.")
        if self.mode in ("siso", "ofdm") and (self.snrs is not None or self.seeds is not None):
            raise ValueError("siso and ofdm modes accept one snr_db and seed; omit seeds/snrs arrays.")
        if not finite_real(self.snr_db):
            raise ValueError("snr_db must be finite.")
        if self.num_packets < 1 or self.payload_bits < 1 or self.payload_bits % 4:
            raise ValueError("num_packets must be positive and payload_bits positive and divisible by four.")
        if self.modulation not in ("AI_ADAPTIVE", "BPSK", "QPSK", "16QAM"):
            raise ValueError("Unsupported SISO modulation policy.")
        if (not finite_real(self.target_ber) or not finite_real(self.target_per)
                or not 0.0 < self.target_ber < 1.0 or not 0.0 < self.target_per < 1.0):
            raise ValueError("target_ber and target_per must be strictly between zero and one.")
        if self.csi_mode not in ("LS", "Perfect CSI"):
            raise ValueError("csi_mode must be LS or Perfect CSI.")
        if self.controller_policy not in (
            "existing_sona", "reliability_first", "throughput_aware", "risk_aware"
        ):
            raise ValueError("Unsupported OFDM controller policy.")
        if self.channels < 1 or self.steps < 2 or self.slots < 1:
            raise ValueError("channels and slots must be positive; mobility steps must be at least two.")
        try:
            valid_dopplers = bool(self.normalized_dopplers) and bool(np.isfinite(self.normalized_dopplers).all()) and min(self.normalized_dopplers) >= 0
        except (TypeError, ValueError):
            valid_dopplers = False
        if not valid_dopplers:
            raise ValueError("normalized_dopplers must be finite, nonnegative and nonempty.")
        if self.users < 2 or self.nfft < max(16, self.users) or self.n_data_symbols < 1:
            raise ValueError("Require at least two users, nfft >= max(16, users), and positive data symbols.")
        if self.bootstrap_replicates < 0:
            raise ValueError("bootstrap_replicates must be nonnegative.")
        if self.model_artifact_path is not None and self.mode not in ("siso", "ofdm"):
            raise ValueError("model_artifact_path is supported only by the siso and ofdm modes.")
        controller_weights = (self.throughput_weight, self.reliability_weight, self.failure_cost_efficiency)
        if not all(finite_real(weight) for weight in controller_weights):
            raise ValueError("Controller weights must be finite.")
        if min(controller_weights) < 0:
            raise ValueError("Controller weights must be nonnegative.")
        if self.mode == "siso" and not -2.0 <= self.snr_db <= 26.0 and not self.allow_out_of_domain:
            raise ValueError("SISO Es/N0 outside [-2,26] dB requires allow_out_of_domain=true.")

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> "SONARunConfig":
        if not isinstance(values, dict):
            raise ValueError("Run configuration must be a JSON object.")
        allowed = set(cls.__dataclass_fields__)
        extra = sorted(set(values) - allowed)
        if extra:
            raise ValueError(f"Unknown configuration field(s): {extra}")
        tuple_fields = {"seeds", "snrs", "normalized_dopplers"}
        converted = dict(values)
        for field in tuple_fields:
            if converted.get(field) is not None:
                sequence = converted[field]
                if not isinstance(sequence, (list, tuple)):
                    raise ValueError(f"{field} must be a JSON array.")
                converted[field] = tuple(sequence)
        config = cls(**converted)
        config.validate()
        return config

    @classmethod
    def from_json(cls, path: str | Path) -> "SONARunConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_mapping(data)


def _safe(value: Any):
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Path):
        return str(value.resolve())
    if value is None or isinstance(value, (str, int)):
        return value
    return str(value)


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any):
    path.write_text(json.dumps(_safe(value), indent=2, allow_nan=False), encoding="utf-8")


def _write_records(path: Path, records: list[dict]):
    frame = pd.DataFrame(records)
    for column in frame.columns:
        if frame[column].map(lambda value: isinstance(value, (dict, list, tuple))).any():
            frame[column] = frame[column].map(
                lambda value: json.dumps(_safe(value), allow_nan=False)
                if isinstance(value, (dict, list, tuple)) else value
            )
    frame.to_csv(path, index=False)


def _frame_records(frame: pd.DataFrame) -> list[dict]:
    return _safe(frame.to_dict(orient="records"))


def _mode_metadata(mode: str):
    if mode == "siso":
        return {
            "backend": "SONA flat block-Rayleigh/AWGN SISO simulator",
            "channel_assumptions": "One flat block-Rayleigh complex coefficient per packet with complex AWGN and a pilot-based Bayesian posterior.",
            "controller_or_scheduler": "Experiment 25 strict reliability controller or configured fixed modulation.",
            "model_kind": "Experiment 25 BER predictor",
        }
    if mode == "ofdm":
        return {
            "backend": "Experiment 31 packet simulator with Experiment 35 PER predictor",
            "channel_assumptions": "Frequency-selective tapped-delay-line block fading, configured LS or perfect CSI, CRC/Hamming coding and up to three Chase HARQ attempts.",
            "controller_or_scheduler": "Configured OFDM RAN controller policy using predicted post-HARQ PER.",
            "model_kind": "Experiment 35 packet-error predictor",
        }
    if mode == "mobility":
        return {
            "backend": "Independent mobility validation over Experiment 31 and Experiment 35",
            "channel_assumptions": "First-order Gauss-Markov multipath block fading with Jakes-matched one-lag correlation; per-packet block fading.",
            "controller_or_scheduler": "Experiment 35 reliability controller; reactive, persistence, predictor, no-information and oracle diagnostic methods.",
            "model_kind": "Experiment 35 packet-error predictor",
        }
    if mode == "mimo_beamforming":
        return {
            "backend": "Sionna 2.2.1 research MIMO-OFDM link and pilot-estimated SVD beamformer",
            "channel_assumptions": "Frequency-selective circular Gaussian MIMO taps, orthogonal full-band LS pilots, uncoded QPSK and explicit AWGN.",
            "controller_or_scheduler": "SISO MMSE, 2x2 ZF/MMSE and rank-one SVD beamforming receiver comparison.",
            "model_kind": None,
        }
    return {
        "backend": "SONA multi-user OFDMA research link",
        "channel_assumptions": "Independent per-user frequency-selective Rayleigh block channels, one pilot symbol, one-tap LS equalization, uncoded QPSK and explicit AWGN.",
        "controller_or_scheduler": "Round-robin, max-rate and proportional-fair subcarrier allocation.",
        "model_kind": None,
    }


def run_sona(config: SONARunConfig | dict, output_root: str | Path | None = None) -> dict:
    """Run one configured mode and write a non-overwriting, traceable report.

    Each existing simulation backend is invoked through a small adapter. Mode
    outputs stay in separate subdirectories and are never pooled across PHYs.
    """
    if isinstance(config, dict):
        config = SONARunConfig.from_mapping(config)
    if not isinstance(config, SONARunConfig):
        raise TypeError("config must be SONARunConfig or a mapping.")
    config.validate()

    EXP25_MODEL = PROJECT_ROOT / "outputs" / "experiment25_reliability_controller.joblib"
    EXP35_MODEL = (PROJECT_ROOT / "outputs" / "experiment35"
                   / "experiment35_raw_rf_no_offset_bundle.joblib")

    model_path = Path(config.model_artifact_path).expanduser() if config.model_artifact_path else (
        EXP25_MODEL if config.mode == "siso" else EXP35_MODEL if config.mode in ("ofdm", "mobility") else None
    )
    if model_path is not None and not model_path.is_file():
        raise FileNotFoundError(f"Required model artifact not found: {model_path}")
    if config.mode in ("ofdm", "mobility"):
        exp31_path = PROJECT_ROOT / "experiments" / "experiment31_multimodulation_ofdm_benchmark.py"
        if not exp31_path.is_file():
            raise FileNotFoundError(f"Required Experiment 31 backend not found: {exp31_path}")

    seeds = config.random_seeds if config.mode in ("mobility", "mimo_beamforming", "multiuser_ofdma") else (config.seed,)
    actual_snrs = config.snr_values if config.mode in ("mobility", "mimo_beamforming", "multiuser_ofdma") else (float(config.snr_db),)
    metadata = _mode_metadata(config.mode)
    artifact_records = []
    if model_path is not None:
        artifact_records.append({"kind": metadata["model_kind"], "path": str(model_path.resolve()), "sha256": _sha256(model_path)})
    protected = []
    if config.mode in ("ofdm", "mobility"):
        exp31_path = PROJECT_ROOT / "experiments" / "experiment31_multimodulation_ofdm_benchmark.py"
        protected.append({"kind": "Experiment 31 source", "path": str(exp31_path.resolve()), "sha256_before": _sha256(exp31_path)})
    if model_path is not None:
        protected.append({"kind": "model artifact", "path": str(model_path.resolve()), "sha256_before": _sha256(model_path)})

    base = Path(output_root or config.output_root or RUN_ROOT).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = f"{config.mode}_{timestamp}_seed{config.seed}_{uuid.uuid4().hex[:8]}"
    run_dir = base / run_id
    run_dir.mkdir(parents=False, exist_ok=False)
    config_path = run_dir / "configuration.json"
    _write_json(config_path, asdict(config))
    manifest_path = run_dir / "run_manifest.json"
    manifest = {
        "run_id": run_id, "status": "running", "mode": config.mode,
        "created_utc": timestamp, "configuration": _safe(asdict(config)),
        "random_seed": int(config.seed), "random_seeds": list(seeds),
        "snr_points_db": list(actual_snrs), **metadata,
        "model_artifacts": artifact_records, "protected_inputs": protected,
        "outcomes": {}, "output_locations": {"run_directory": str(run_dir), "configuration": str(config_path)},
    }
    _write_json(manifest_path, manifest)

    try:
        if config.mode == "siso":
            from .config import SimulationConfig
            from .system import WirelessIntelligenceSystem

            simulation_config = SimulationConfig(
                snr_db=config.snr_db, channel_seed=config.seed, payload_bits=config.payload_bits,
                num_packets=config.num_packets, modulation=config.modulation,
                target_ber=config.target_ber, best_effort_fallback=config.best_effort_fallback,
                allow_out_of_domain=config.allow_out_of_domain,
            )
            system = WirelessIntelligenceSystem(simulation_config, artifact_path=model_path)
            summary, raw_packets = system.run_batch()
            packets = [{"packet_id": index, "random_seed": config.seed, **row}
                       for index, row in enumerate(raw_packets)]
            packet_path, summary_path = run_dir / "packet_results.csv", run_dir / "summary.json"
            _write_records(packet_path, packets)
            _write_json(summary_path, summary)
            manifest["outcomes"] = summary
            manifest["output_locations"].update({"packets": str(packet_path), "summary": str(summary_path)})

        elif config.mode == "ofdm":
            from .ofdm.pipeline import OFDMIntelligencePipeline

            pipeline = OFDMIntelligencePipeline(
                target_per=config.target_per, seed=config.seed, csi_mode=config.csi_mode,
                controller_policy=config.controller_policy, throughput_weight=config.throughput_weight,
                reliability_weight=config.reliability_weight,
                failure_cost_efficiency=config.failure_cost_efficiency,
                reliability_model_path=model_path,
            )
            packets = [{"packet_id": index, "random_seed": config.seed,
                        **pipeline.run_one(config.snr_db)}
                       for index in range(config.num_packets)]
            tx = [row for row in packets if row["transmitted"]]
            uses = sum(row["channel_uses"] for row in tx)
            successes = sum(row["actual_success"] or 0 for row in tx)
            outcomes = {
                "opportunities": len(packets), "transmissions": len(tx),
                "outages": len(packets) - len(tx), "packet_errors": sum(row["actual_packet_error"] or 0 for row in tx),
                "packet_error_rate": sum(row["actual_packet_error"] or 0 for row in tx) / len(tx) if tx else None,
                "success_rate_among_transmissions": successes / len(tx) if tx else None,
                "outage_rate": (len(packets) - len(tx)) / len(packets) if packets else 0.0,
                "mean_actual_ber": float(np.mean([row["actual_ber"] for row in tx])) if tx else None,
                "delivered_bits": successes * pipeline.backend.PAYLOAD_BITS,
                "goodput_bits_per_channel_use": successes * pipeline.backend.PAYLOAD_BITS / uses if uses else 0.0,
                "mean_harq_attempts": float(np.mean([row["harq_attempts"] for row in tx])) if tx else 0.0,
            }
            packet_path, summary_path = run_dir / "packet_results.csv", run_dir / "summary.json"
            _write_records(packet_path, packets)
            _write_json(summary_path, outcomes)
            manifest["outcomes"] = outcomes
            manifest["output_locations"].update({"packets": str(packet_path), "summary": str(summary_path)})

        elif config.mode == "mobility":
            from .ofdm.mobility_validation import run_mobility_validation

            result = run_mobility_validation(
                seeds=seeds, channels=config.channels, steps=config.steps,
                normalized_dopplers=config.normalized_dopplers, snrs=actual_snrs,
                target_per=config.target_per, bootstrap_replicates=config.bootstrap_replicates,
                output_dir=run_dir / "mobility",
            )
            manifest["outcomes"] = {"overall": _frame_records(result["summary"]),
                                    "by_snr_rows": len(result["by_snr"]), "prediction_metric_rows": len(result["prediction_metrics"])}
            manifest["output_locations"].update({key: str(value) for key, value in result["paths"].items()})

        elif config.mode == "mimo_beamforming":
            from .mimo.evaluation import run_mimo_evaluation
            from .mimo.beamforming_evaluation import run_beamforming_evaluation

            mimo = run_mimo_evaluation(
                seeds=seeds, channels=config.channels, snrs=actual_snrs,
                n_data_symbols=config.n_data_symbols, bootstrap_replicates=config.bootstrap_replicates,
                output_dir=run_dir / "mimo_2x2",
            )
            beamforming = run_beamforming_evaluation(
                seeds=seeds, channels=config.channels, snrs=config.snr_values,
                n_data_symbols=config.n_data_symbols, bootstrap_replicates=config.bootstrap_replicates,
                output_dir=run_dir / "beamforming",
            )
            manifest["outcomes"] = {
                "mimo_2x2": _frame_records(mimo["summary"]),
                "svd_beamforming": _frame_records(beamforming["summary"]),
            }
            manifest["output_locations"].update({
                "mimo_2x2_report": str(mimo["paths"]["report"]),
                "svd_beamforming_report": str(beamforming["paths"]["report"]),
            })

        else:
            from .ofdm.multiuser_evaluation import run_multiuser_evaluation

            result = run_multiuser_evaluation(
                seeds=seeds, slots=config.slots, users=config.users, snrs=actual_snrs,
                nfft=config.nfft, n_data_symbols=config.n_data_symbols,
                bootstrap_replicates=config.bootstrap_replicates,
                output_dir=run_dir / "multiuser_ofdm",
            )
            manifest["outcomes"] = _frame_records(result["summary"])
            manifest["output_locations"].update({key: str(value) for key, value in result["paths"].items()})

        for item in protected:
            item["sha256_after"] = _sha256(Path(item["path"]))
            if item["sha256_before"] != item["sha256_after"]:
                raise RuntimeError(f"Protected input changed during run: {item['path']}")
        manifest["status"] = "complete"
        manifest["output_locations"]["run_manifest"] = str(manifest_path)
        _write_json(manifest_path, manifest)
        return manifest
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["output_locations"]["run_manifest"] = str(manifest_path)
        _write_json(manifest_path, manifest)
        raise
