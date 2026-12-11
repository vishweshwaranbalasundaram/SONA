"""
SONA OFDM Intelligence Pipeline

Connects:
1. Experiment 31 wireless channel and packet simulator
2. SONA pilot feature extraction
3. Experiment 35 AI reliability prediction
4. SONA intelligent RAN controller
5. Actual packet transmission and feedback
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from .features import build_pilot_features
from .reliability_model import OFDMReliabilityModel
from .controller import OFDMRANControllerV2
from .mobility import TimeVaryingRayleighChannel, channel_nmse


PROJECT_ROOT = Path(__file__).resolve().parents[3]

EXPERIMENT31_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "experiment31_multimodulation_ofdm_benchmark.py"
)


class OFDMIntelligencePipeline:

    def __init__(
        self,
        target_per: float = 0.10,
        seed: int = 2026,
        csi_mode: str = "LS",
        controller_policy: str = "existing_sona",
        throughput_weight: float = 1.0,
        reliability_weight: float = 1.0,
        failure_cost_efficiency: float = 4.0,
        mobility_speed_mps: float | None = None,
        carrier_frequency_hz: float = 3.5e9,
        packet_interval_s: float = 1e-3,
        reliability_model_path: str | Path | None = None,
    ):

        if csi_mode not in ("LS", "Perfect CSI"):
            raise ValueError("csi_mode must be LS or Perfect CSI.")

        if not EXPERIMENT31_PATH.is_file():
            raise FileNotFoundError(
                f"Experiment 31 not found: {EXPERIMENT31_PATH}"
            )

        # Load the original Experiment 31 module without modifying it.
        spec = importlib.util.spec_from_file_location(
            "sona_experiment31_backend",
            EXPERIMENT31_PATH,
        )

        if spec is None or spec.loader is None:
            raise ImportError("Could not load Experiment 31.")

        self.backend = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.backend)

        # Load AI model and decision controller.
        self.reliability_model = (
            OFDMReliabilityModel(reliability_model_path)
            if reliability_model_path is not None else OFDMReliabilityModel()
        )

        self.controller = OFDMRANControllerV2(
            target_per=target_per,
            policy=controller_policy,
            throughput_weight=throughput_weight,
            reliability_weight=reliability_weight,
            failure_cost_efficiency=failure_cost_efficiency,
        )

        self.csi_mode = csi_mode

        # Independent random generators for reproducibility.
        self.channel_rng = np.random.default_rng(seed)
        self.feature_rng = np.random.default_rng(seed + 1)
        self.payload_rng = np.random.default_rng(seed + 2)
        self.transmission_rng = np.random.default_rng(seed + 3)
        self.mobility_channel = (
            TimeVaryingRayleighChannel(
                rng=self.channel_rng,
                speed_mps=mobility_speed_mps,
                carrier_frequency_hz=carrier_frequency_hz,
                packet_interval_s=packet_interval_s,
                tap_powers=self.backend.TAP_POWERS,
            )
            if mobility_speed_mps is not None else None
        )
        self._mobility_started = False
        self._pending_channel_prediction = None

        print("SONA OFDM INTELLIGENCE PIPELINE READY")
        print("Backend: Experiment 31")
        print("AI: Experiment 35")
        print("CSI mode:", self.csi_mode)
        print("Target PER:", self.controller.target_per)
        print("Controller policy:", self.controller.policy)

    def run_one(self, snr_db: float) -> dict:
        """
        Execute one complete AI-controlled packet opportunity.

        If the controller declares outage, no packet is transmitted.
        Otherwise, the selected modulation is evaluated by the
        actual Experiment 31 packet simulator.
        """

        snr_db = float(snr_db)

        if not np.isfinite(snr_db):
            raise ValueError("SNR must be finite.")

        # 1. Generate one frequency-selective wireless channel.
        if self.mobility_channel is None:
            channel_taps = self.backend.generate_channel(self.channel_rng)
            mobility = None
        else:
            prediction_nmse = None
            if self._mobility_started:
                predicted_taps = self._pending_channel_prediction
                actual_taps = self.mobility_channel.advance()
                prediction_nmse = channel_nmse(predicted_taps, actual_taps)
            self._mobility_started = True
            channel_taps = self.mobility_channel.channel_taps
            self._pending_channel_prediction = self.mobility_channel.predict_next()
            mobility = {
                **self.mobility_channel.state.__dict__,
                "one_step_prediction_nmse": self.mobility_channel.next_prediction_error_variance(),
                "previous_one_step_prediction_nmse_actual": prediction_nmse,
            }

        # 2. Extract pilot features from this same channel.
        features = build_pilot_features(
            self.backend,
            channel_taps,
            snr_db,
            self.feature_rng,
        )

        # 3. Predict packet-error probability for each modulation.
        predicted_per = self.reliability_model.predict_per(
            features
        )

        # 4. Make the RAN transmission decision.
        decision = self.controller.decide(predicted_per)

        result = {
            "snr_ebn0_db": snr_db,
            "features": features,
            "predicted_per": predicted_per,
            "decision": decision,
            "transmitted": False,
            "actual_packet_error": None,
            "actual_success": None,
            "actual_ber": None,
            "harq_attempts": 0,
            "channel_uses": 0,
            "selected_policy": decision["selected_policy"],
            "selected_modulation": decision["selected_modulation"],
            "decision_reason": decision["decision_reason"],
            "outage_reason": decision["outage_reason"],
            "reliability_constraint": decision["reliability_constraint"],
            "mobility": mobility,
        }

        # An outage means no transmission takes place.
        if decision["outage"]:
            result["status"] = "OUTAGE"
            return result

        # 5. Generate payload and transmit using the selected modulation.
        payload = self.payload_rng.integers(
            0,
            2,
            self.backend.PAYLOAD_BITS,
            dtype=np.uint8,
        )

        modulation = decision["selected_modulation"]

        actual = self.backend.simulate_packet(
            payload,
            channel_taps,
            snr_db,
            modulation,
            self.csi_mode,
            self.transmission_rng,
        )

        # 6. Record actual simulator feedback.
        result.update({
            "status": "TRANSMITTED",
            "transmitted": True,
            "selected_modulation": modulation,
            "actual_packet_error": int(actual["packet_error"]),
            "actual_success": int(actual["success"]),
            "actual_ber": (
                actual["bit_errors"] / self.backend.PAYLOAD_BITS
            ),
            "crc_ok": int(actual["crc_ok"]),
            "actual_bit_errors": int(actual["bit_errors"]),
            "harq_attempts": int(actual["attempts"]),
            "channel_uses": int(actual["channel_uses"]),
        })

        return result
