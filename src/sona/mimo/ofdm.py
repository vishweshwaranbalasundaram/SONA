"""Small Sionna-backed MIMO-OFDM simulator for SISO/2x2 research comparisons.

Per subcarrier, ``H[k]`` has shape ``(Nr,Nt)``, ``x[k]`` has shape ``(Nt,)``
and ``y[k]`` has shape ``(Nr,)``. Two orthogonal full-band pilot OFDM symbols
sound one transmit antenna at a time, providing a least-squares estimate of
every channel matrix entry without modifying the existing SISO Experiment 31.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import torch
from sionna.phy.mimo import lmmse_equalizer, zf_equalizer


@dataclass(frozen=True)
class MIMOOFDMConfig:
    nfft: int = 64
    cyclic_prefix: int = 8
    n_data_symbols: int = 4
    n_tx: int = 2
    n_rx: int = 2
    tap_powers: tuple[float, ...] = (0.8, 0.4, 0.2)

    def validate(self):
        if self.nfft < 16 or self.cyclic_prefix < 0:
            raise ValueError("nfft must be >=16 and cyclic_prefix nonnegative.")
        if self.n_data_symbols < 1 or self.n_tx < 1 or self.n_rx < self.n_tx:
            raise ValueError("Require positive data symbols/antennas and n_rx >= n_tx for spatial multiplexing.")
        powers = np.asarray(self.tap_powers, dtype=float)
        if not powers.size or not np.isfinite(powers).all() or (powers < 0).any() or powers.sum() <= 0:
            raise ValueError("tap_powers must be finite, nonnegative and have positive sum.")
        if len(powers) - 1 > self.cyclic_prefix:
            raise ValueError("Cyclic prefix must cover the channel memory.")

    @property
    def data_subcarriers(self):
        return np.arange(self.nfft)

    @property
    def total_payload_bits(self):
        return self.n_data_symbols * self.nfft * self.n_tx * 2


def complex_gaussian(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.0)


def generate_mimo_channel(rng: np.random.Generator, config: MIMOOFDMConfig):
    """Return frequency-selective taps with shape [L, Nr, Nt].

    Each tap's per-link variance is its normalized power. Transmit symbols are
    divided by sqrt(Nt), maintaining unit aggregate data power per resource
    element as spatial stream count increases.
    """
    config.validate()
    powers = np.asarray(config.tap_powers, dtype=float)
    powers /= powers.sum()
    taps = complex_gaussian(rng, (len(powers), config.n_rx, config.n_tx))
    return taps * np.sqrt(powers)[:, None, None]


def channel_frequency_response(taps: np.ndarray, nfft: int):
    return np.fft.fft(np.asarray(taps, dtype=np.complex128), n=nfft, axis=0)


def qpsk_modulate(bits: np.ndarray):
    bits = np.asarray(bits, dtype=np.uint8)
    if bits.shape[-1] != 2:
        raise ValueError("QPSK bit groups must have final dimension 2.")
    return ((1 - 2 * bits[..., 0].astype(float))
            + 1j * (1 - 2 * bits[..., 1].astype(float))) / np.sqrt(2.0)


def qpsk_demodulate(symbols: np.ndarray):
    symbols = np.asarray(symbols)
    return np.stack((symbols.real < 0, symbols.imag < 0), axis=-1).astype(np.uint8)


def estimate_channel_ls(taps, snr_db, rng, config: MIMOOFDMConfig):
    """Estimate H[k,r,t] from one noisy orthogonal pilot symbol per TX."""
    if not np.isfinite(snr_db):
        raise ValueError("snr_db must be finite.")
    true_response = channel_frequency_response(taps, config.nfft)
    noise_variance = 10 ** (-float(snr_db) / 10.0)
    estimate = np.empty_like(true_response)
    # Pilot OFDM symbol t activates only TX t. Unitary FFT preserves AWGN variance.
    for tx in range(config.n_tx):
        pilot_noise = complex_gaussian(rng, (config.nfft, config.n_rx)) * np.sqrt(noise_variance)
        received = true_response[:, :, tx] + pilot_noise
        estimate[:, :, tx] = received  # known pilot value is +1 on every subcarrier
    mse = float(np.mean(np.abs(estimate - true_response) ** 2))
    denominator = float(np.mean(np.abs(true_response) ** 2))
    return estimate, mse, mse / denominator if denominator else float("nan"), noise_variance


def _sionna_detect(received, channel, noise_variance, method):
    # Tensor dimensions [OFDM symbol, subcarrier, receive/transmit antenna].
    y = torch.as_tensor(received, dtype=torch.complex64)
    h = torch.as_tensor(channel, dtype=torch.complex64)
    nr = channel.shape[-2]
    noise = torch.eye(nr, dtype=torch.complex64) * float(noise_variance)
    noise = noise.expand(*received.shape[:-1], nr, nr).contiguous()
    if method == "ZF":
        estimate, _ = zf_equalizer(y, h, noise, precision="single")
    elif method == "MMSE":
        estimate, _ = lmmse_equalizer(y, h, noise, precision="single")
    else:
        raise ValueError("method must be ZF or MMSE.")
    return estimate.detach().cpu().numpy()


def simulate_mimo_packet(
    taps: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    config: MIMOOFDMConfig,
    payload_bits: np.ndarray | None = None,
):
    """Simulate pilot estimation, QPSK OFDM data, ZF and MMSE receivers.

    The channel is block-static across this packet. Pilot overhead is Nt OFDM
    symbols; goodput uses (pilot + data) OFDM time samples including CP.
    """
    config.validate()
    taps = np.asarray(taps, dtype=np.complex128)
    if taps.shape != (len(config.tap_powers), config.n_rx, config.n_tx):
        raise ValueError("taps shape does not match config and tap powers.")
    true_h = channel_frequency_response(taps, config.nfft)
    estimated_h, channel_mse, channel_nmse, noise_variance = estimate_channel_ls(
        taps, snr_db, rng, config
    )
    if payload_bits is None:
        payload_bits = rng.integers(0, 2, (config.n_data_symbols, config.nfft, config.n_tx, 2), dtype=np.uint8)
    else:
        payload_bits = np.asarray(payload_bits, dtype=np.uint8)
        if payload_bits.shape != (config.n_data_symbols, config.nfft, config.n_tx, 2):
            raise ValueError("payload_bits must have shape [data_symbols, nfft, n_tx, 2].")
    symbols = qpsk_modulate(payload_bits) / np.sqrt(config.n_tx)
    h_eff_true = true_h / np.sqrt(config.n_tx)
    h_eff_est = estimated_h / np.sqrt(config.n_tx)
    noiseless = np.einsum("krt,skt->skr", h_eff_true, symbols)
    data_noise = complex_gaussian(rng, noiseless.shape) * np.sqrt(noise_variance)
    received = noiseless + data_noise
    results = {}
    for method in ("ZF", "MMSE"):
        detector_start = time.perf_counter()
        estimate = _sionna_detect(received, h_eff_est[None, ...].repeat(config.n_data_symbols, axis=0), noise_variance, method)
        recovered = qpsk_demodulate(estimate)
        errors = int(np.count_nonzero(recovered != payload_bits))
        total_bits = int(payload_bits.size)
        success = int(errors == 0)
        resource_uses = (config.n_tx + config.n_data_symbols) * (config.nfft + config.cyclic_prefix)
        results[method] = {
            "bit_errors": errors,
            "ber": errors / total_bits,
            "packet_error": int(not success),
            "success": success,
            "payload_bits": total_bits,
            "channel_mse": channel_mse,
            "channel_nmse": channel_nmse,
            "channel_uses": resource_uses,
            "delivered_bits": total_bits * success,
            "goodput_bits_per_channel_use": total_bits * success / resource_uses,
            "runtime_seconds": time.perf_counter() - detector_start,
            "pilot_ofdm_symbols": config.n_tx,
            "data_ofdm_symbols": config.n_data_symbols,
        }
    return results


def simulate_siso_packet(taps, snr_db, rng, config, payload_bits=None):
    siso_config = MIMOOFDMConfig(
        nfft=config.nfft, cyclic_prefix=config.cyclic_prefix,
        n_data_symbols=config.n_data_symbols, n_tx=1, n_rx=1,
        tap_powers=config.tap_powers,
    )
    siso_taps = np.asarray(taps)[:, :1, :1]
    if payload_bits is not None:
        payload_bits = np.asarray(payload_bits)[:, :, :1, :]
    result = simulate_mimo_packet(siso_taps, snr_db, rng, siso_config, payload_bits)
    return result["MMSE"]
