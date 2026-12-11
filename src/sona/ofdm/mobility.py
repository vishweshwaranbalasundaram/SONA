"""Seeded block-fading mobility model and one-step channel predictor.

The process is a first-order complex Gauss-Markov approximation whose one-step
correlation is matched to the Clarke/Jakes Doppler autocorrelation J0(2*pi*fD*dt).
It evolves once per packet opportunity; each Experiment 31 packet and its HARQ
rounds remain quasi-static, matching that simulator's channel contract.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import j0


SPEED_OF_LIGHT_MPS = 299_792_458.0


@dataclass(frozen=True)
class MobilityState:
    packet_index: int
    elapsed_time_s: float
    doppler_hz: float
    normalized_doppler: float
    correlation: float
    speed_mps: float
    carrier_frequency_hz: float


class TimeVaryingRayleighChannel:
    """Normalized complex taps with a first-lag Jakes-matched AR(1) model.

    ``normalized_doppler = fD * packet_interval``. The process has stationary
    tap power ``tap_powers`` and one-step correlation J0(2*pi*normalized_doppler).
    Subsequent-lag correlation is the AR(1) power of that coefficient, not the
    full Clarke/Jakes J0 curve. This is a block-fading research approximation.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        speed_mps: float,
        carrier_frequency_hz: float,
        packet_interval_s: float,
        tap_powers=(0.8, 0.4, 0.2),
    ):
        for name, value in (("speed_mps", speed_mps),
                            ("carrier_frequency_hz", carrier_frequency_hz),
                            ("packet_interval_s", packet_interval_s)):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if carrier_frequency_hz == 0 or packet_interval_s == 0:
            raise ValueError("carrier_frequency_hz and packet_interval_s must be positive.")
        powers = np.asarray(tap_powers, dtype=float)
        if powers.ndim != 1 or powers.size == 0 or not np.isfinite(powers).all() or (powers < 0).any() or powers.sum() <= 0:
            raise ValueError("tap_powers must be a finite nonnegative vector with positive sum.")
        self.rng = rng
        self.speed_mps = float(speed_mps)
        self.carrier_frequency_hz = float(carrier_frequency_hz)
        self.packet_interval_s = float(packet_interval_s)
        self.tap_powers = powers / powers.sum()
        self.doppler_hz = self.speed_mps * self.carrier_frequency_hz / SPEED_OF_LIGHT_MPS
        self.normalized_doppler = self.doppler_hz * self.packet_interval_s
        self.correlation = float(j0(2.0 * np.pi * self.normalized_doppler))
        self.innovation_scale = float(np.sqrt(max(0.0, 1.0 - self.correlation ** 2)))
        self._tap_state = self._draw_stationary_state()
        self.packet_index = 0

    def _draw_stationary_state(self):
        z = (self.rng.standard_normal(self.tap_powers.size)
             + 1j * self.rng.standard_normal(self.tap_powers.size)) / np.sqrt(2.0)
        return z * np.sqrt(self.tap_powers)

    @property
    def channel_taps(self) -> np.ndarray:
        return self._tap_state.copy()

    @property
    def state(self) -> MobilityState:
        return MobilityState(
            packet_index=self.packet_index,
            elapsed_time_s=self.packet_index * self.packet_interval_s,
            doppler_hz=self.doppler_hz,
            normalized_doppler=self.normalized_doppler,
            correlation=self.correlation,
            speed_mps=self.speed_mps,
            carrier_frequency_hz=self.carrier_frequency_hz,
        )

    def predict_next(self) -> np.ndarray:
        """MMSE one-step estimate under this first-order Gauss-Markov model."""
        return self.correlation * self._tap_state

    def advance(self) -> np.ndarray:
        """Advance one packet interval and return the new channel taps."""
        innovation = self._draw_stationary_state()
        self._tap_state = self.correlation * self._tap_state + self.innovation_scale * innovation
        self.packet_index += 1
        return self.channel_taps

    def next_prediction_error_variance(self) -> float:
        """Sum of per-tap conditional prediction-error variances."""
        return float(self.innovation_scale ** 2 * self.tap_powers.sum())


def channel_nmse(predictions: np.ndarray, actual: np.ndarray) -> float:
    predictions = np.asarray(predictions, dtype=np.complex128)
    actual = np.asarray(actual, dtype=np.complex128)
    if predictions.shape != actual.shape or predictions.size == 0:
        raise ValueError("predictions and actual must have matching non-empty shapes.")
    denominator = float(np.mean(np.abs(actual) ** 2))
    if denominator <= 0:
        raise ValueError("actual channel energy must be positive.")
    return float(np.mean(np.abs(actual - predictions) ** 2) / denominator)
