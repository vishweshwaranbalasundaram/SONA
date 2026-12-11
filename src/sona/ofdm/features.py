"""
SONA OFDM Feature Extraction

Generates the exact 10 pilot-derived features used
to train the Experiment 32 and Experiment 35 models.
"""

from __future__ import annotations

import numpy as np


FEATURES = [
    "snr_ebn0_db",
    "pilot_mean_gain_db",
    "pilot_std_gain_db",
    "pilot_min_gain_db",
    "pilot_max_gain_db",
    "pilot_mean_phase_sin",
    "pilot_mean_phase_cos",
    "pilot_phase_coherence",
    "pilot_frequency_correlation",
    "pilot_gain_range_db",
]


def features_from_channel_estimate(
    simulator,
    frequency_response: np.ndarray,
    snr_db: float,
) -> dict[str, float]:
    """Build model features from an available or predicted complex channel estimate.

    This helper adds no future observations or artificial pilot noise. Callers
    must pass only the estimate available at their decision time.
    """
    snr_db = float(snr_db)
    response = np.asarray(frequency_response, dtype=np.complex128)
    if not np.isfinite(snr_db):
        raise ValueError("SNR must be finite.")
    if response.shape != (simulator.NFFT,) or not np.isfinite(response).all():
        raise ValueError(f"frequency_response must be a finite vector of length {simulator.NFFT}.")
    pilot = response[simulator.PILOT_SC]
    magnitude = np.maximum(np.abs(pilot), 1e-12)
    gain_db = 20.0 * np.log10(magnitude)
    phase = np.angle(pilot)
    unit_phase = np.exp(1j * phase)
    adjacent_correlation = np.mean(unit_phase[1:] * np.conj(unit_phase[:-1]))
    estimated_gain_db = 20.0 * np.log10(np.maximum(np.abs(response), 1e-12))
    feature_values = {
        "snr_ebn0_db": snr_db,
        "pilot_mean_gain_db": float(np.mean(gain_db)),
        "pilot_std_gain_db": float(np.std(gain_db)),
        "pilot_min_gain_db": float(np.min(gain_db)),
        "pilot_max_gain_db": float(np.max(gain_db)),
        "pilot_mean_phase_sin": float(np.mean(np.sin(phase))),
        "pilot_mean_phase_cos": float(np.mean(np.cos(phase))),
        "pilot_phase_coherence": float(np.abs(np.mean(unit_phase))),
        "pilot_frequency_correlation": float(np.abs(adjacent_correlation)),
        "pilot_gain_range_db": float(np.percentile(estimated_gain_db, 90) - np.percentile(estimated_gain_db, 10)),
    }
    if not np.isfinite(list(feature_values.values())).all():
        raise ValueError("Feature extraction produced invalid values.")
    return feature_values


def build_pilot_features(
    simulator,
    channel_taps: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> dict[str, float]:
    """
    Generate pilot features using a simulated OFDM sounding symbol.

    The feature values are calculated from the noisy received
    pilot observations, not directly from the true channel taps.
    """

    snr_db = float(snr_db)

    if not np.isfinite(snr_db):
        raise ValueError("SNR must be finite.")

    channel_taps = np.asarray(channel_taps, dtype=np.complex128)

    if channel_taps.ndim != 1 or channel_taps.size == 0:
        raise ValueError("channel_taps must be a non-empty 1D array.")

    # Experiment 31 uses Eb = 1.
    noise_variance = 10.0 ** (-snr_db / 10.0)

    # Generate a known OFDM pilot symbol.
    grid = np.zeros(simulator.NFFT, dtype=np.complex128)
    grid[simulator.PILOT_SC] = 1.0 + 0j

    useful = np.fft.ifft(grid, norm="ortho")

    # Add cyclic prefix.
    tx = np.concatenate([
        useful[-simulator.CP_LEN:],
        useful,
    ])

    # Simulate the frequency-selective wireless channel.
    convolved = np.convolve(
        tx,
        channel_taps,
        mode="full",
    )[:len(tx)]

    # Add complex AWGN.
    noise = (
        simulator.complex_gaussian(rng, convolved.shape)
        * np.sqrt(noise_variance)
    )

    received = convolved + noise

    # OFDM demodulation.
    rx_useful = received[simulator.CP_LEN:]

    frequency_grid = np.fft.fft(
        rx_useful,
        norm="ortho",
    )[None, :]

    # Estimate the channel from pilots.
    channel_estimate = simulator.estimate_frequency_response_ls(
        frequency_grid,
        scale=1.0,
    )[0]

    pilot_estimates = frequency_grid[0, simulator.PILOT_SC]

    # Pilot gain statistics.
    magnitude = np.maximum(
        np.abs(pilot_estimates),
        1e-12,
    )

    gain_db = 20.0 * np.log10(magnitude)

    # Pilot phase statistics.
    phase = np.angle(pilot_estimates)
    unit_phase = np.exp(1j * phase)

    phase_mean = np.mean(unit_phase)

    adjacent_correlation = np.mean(
        unit_phase[1:] * np.conj(unit_phase[:-1])
    )

    # Interpolated channel magnitude statistics.
    estimated_gain_db = 20.0 * np.log10(
        np.maximum(np.abs(channel_estimate), 1e-12)
    )

    feature_values = {
        "snr_ebn0_db": snr_db,
        "pilot_mean_gain_db": float(np.mean(gain_db)),
        "pilot_std_gain_db": float(np.std(gain_db)),
        "pilot_min_gain_db": float(np.min(gain_db)),
        "pilot_max_gain_db": float(np.max(gain_db)),
        "pilot_mean_phase_sin": float(np.mean(np.sin(phase))),
        "pilot_mean_phase_cos": float(np.mean(np.cos(phase))),
        "pilot_phase_coherence": float(np.abs(phase_mean)),
        "pilot_frequency_correlation": float(
            np.abs(adjacent_correlation)
        ),
        "pilot_gain_range_db": float(
            np.percentile(estimated_gain_db, 90)
            - np.percentile(estimated_gain_db, 10)
        ),
    }

    if not np.all(np.isfinite(list(feature_values.values()))):
        raise ValueError("Feature extraction produced invalid values.")

    return feature_values


def feature_vector(
    feature_values: dict[str, float],
) -> np.ndarray:
    """Convert named features into the exact trained model order."""

    missing = set(FEATURES) - feature_values.keys()

    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")

    return np.asarray(
        [[feature_values[name] for name in FEATURES]],
        dtype=np.float64,
    )
