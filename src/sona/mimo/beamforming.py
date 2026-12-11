"""Pilot-estimated single-stream SVD beamforming for the SONA MIMO-OFDM link."""

from __future__ import annotations

import time

import numpy as np

from .ofdm import (
    MIMOOFDMConfig,
    complex_gaussian,
    estimate_channel_ls,
    qpsk_demodulate,
    qpsk_modulate,
)


def simulate_svd_beamforming_packet(
    taps: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    config: MIMOOFDMConfig,
    payload_bits: np.ndarray | None = None,
):
    """Simulate pilot-based rank-one SVD beamforming and receive combining.

    The first right/left singular vectors of the LS channel estimate provide a
    single spatial stream per subcarrier. Both TX precoder and RX combiner use
    only pilot estimates; no true channel state is exposed to the decision.
    """
    config.validate()
    if config.n_tx < 2 or config.n_rx < 2:
        raise ValueError("SVD beamforming requires at least a 2x2 channel.")
    taps = np.asarray(taps, dtype=np.complex128)
    if taps.shape != (len(config.tap_powers), config.n_rx, config.n_tx):
        raise ValueError("taps shape does not match config and tap powers.")
    true_h = np.fft.fft(taps, n=config.nfft, axis=0)
    estimated_h, channel_mse, channel_nmse, noise_variance = estimate_channel_ls(
        taps, snr_db, rng, config
    )
    if payload_bits is None:
        payload_bits = rng.integers(0, 2, (config.n_data_symbols, config.nfft, 2), dtype=np.uint8)
    else:
        payload_bits = np.asarray(payload_bits, dtype=np.uint8)
        if payload_bits.shape != (config.n_data_symbols, config.nfft, 2):
            raise ValueError("payload_bits shape must be [data_symbols,nfft,2].")
    symbols = qpsk_modulate(payload_bits)
    precoders = np.empty((config.nfft, config.n_tx), dtype=np.complex128)
    combiners = np.empty((config.nfft, config.n_rx), dtype=np.complex128)
    estimated_gain = np.empty(config.nfft, dtype=np.complex128)
    for sc in range(config.nfft):
        left, _, right_h = np.linalg.svd(estimated_h[sc], full_matrices=False)
        precoders[sc] = right_h[0].conj()
        combiners[sc] = left[:, 0]
        estimated_gain[sc] = np.vdot(combiners[sc], estimated_h[sc] @ precoders[sc])

    detector_start = time.perf_counter()
    transmitted = symbols[:, :, None] * precoders[None, :, :]
    received = np.einsum("krt,skt->skr", true_h, transmitted)
    received += complex_gaussian(rng, received.shape) * np.sqrt(noise_variance)
    combined = np.einsum("kr,skr->sk", np.conj(combiners), received)
    equalized = combined / np.where(np.abs(estimated_gain[None, :]) > 1e-12, estimated_gain[None, :], 1e-12)
    recovered = qpsk_demodulate(equalized)
    bit_errors = int(np.count_nonzero(recovered != payload_bits))
    total_bits = int(payload_bits.size)
    success = int(bit_errors == 0)
    uses = (config.n_tx + config.n_data_symbols) * (config.nfft + config.cyclic_prefix)
    return {
        "bit_errors": bit_errors,
        "ber": bit_errors / total_bits,
        "packet_error": int(not success),
        "success": success,
        "payload_bits": total_bits,
        "channel_mse": channel_mse,
        "channel_nmse": channel_nmse,
        "channel_uses": uses,
        "delivered_bits": total_bits * success,
        "goodput_bits_per_channel_use": total_bits * success / uses,
        "runtime_seconds": time.perf_counter() - detector_start,
        "pilot_ofdm_symbols": config.n_tx,
        "data_ofdm_symbols": config.n_data_symbols,
        "transmitted_spatial_streams": 1,
        "beamforming_mode": "pilot-estimated per-subcarrier dominant right singular vector; receive combining by dominant left singular vector",
    }
