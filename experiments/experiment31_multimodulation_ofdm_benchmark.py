"""Experiment 31: Multi-modulation OFDM reliability benchmark.

A self-contained research benchmark extending the validated Experiment 30B
configuration. It uses BPSK/QPSK/16-QAM, CRC-16, Hamming(7,4), 64-point
OFDM, LS or perfect-CSI detection, and Chase-style LLR combining over up to
three retransmissions.

SNR convention: Eb/N0 referenced to the 256 information payload bits.
Each transmitted OFDM packet waveform (including cyclic prefixes) is
normalized to total energy equal to the number of payload bits, so Eb=1.
Complex AWGN has E[|n|^2] = N0 = 10^(-EbN0_dB/10).

This is a simplified SISO frequency-selective Rayleigh simulation, not a
3GPP-compliant or real-world 6G radio implementation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# Experiment configuration (verify against Experiment 30B before
# comparing numerical results directly).
# ---------------------------------------------------------------------
NFFT = 64
CP_LEN = 8
NUM_DATA_SUBCARRIERS = 48
NUM_PILOT_SUBCARRIERS = 16
PAYLOAD_BITS = 256
CRC_BITS = 16
HAMMING_N = 7
HAMMING_K = 4
MAX_HARQ_ATTEMPTS = 3
DEFAULT_SNRS = [0, 4, 8, 12, 16, 20]
MODULATIONS = ["BPSK", "QPSK", "16QAM"]
CSI_MODES = ["LS", "Perfect CSI"]
RANDOM_SEED = 2026

PILOT_SC = np.arange(0, NFFT, 4, dtype=int)
DATA_SC = np.array([i for i in range(NFFT) if i not in set(PILOT_SC)], dtype=int)
TAP_POWERS = np.array([0.8, 0.4, 0.2], dtype=float)
TAP_POWERS /= TAP_POWERS.sum()


def complex_gaussian(rng: np.random.Generator, shape) -> np.ndarray:
    """Circular complex Gaussian with E[|z|^2] = 1."""
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.0)


def crc16_ccitt(bits: np.ndarray) -> int:
    """CRC-16/CCITT-FALSE: poly=0x1021, init=0xFFFF, no reflection/xorout."""
    reg = 0xFFFF
    for bit in np.asarray(bits, dtype=np.uint8).tolist():
        feedback = ((reg >> 15) & 1) ^ int(bit)
        reg = (reg << 1) & 0xFFFF
        if feedback:
            reg ^= 0x1021
    return reg


def append_crc(payload: np.ndarray) -> np.ndarray:
    crc = crc16_ccitt(payload)
    crc_bits = np.array([(crc >> shift) & 1 for shift in range(15, -1, -1)], dtype=np.uint8)
    return np.concatenate([payload.astype(np.uint8), crc_bits])


def check_crc(frame_bits: np.ndarray) -> bool:
    if len(frame_bits) < CRC_BITS:
        return False
    payload = np.asarray(frame_bits[:-CRC_BITS], dtype=np.uint8)
    received_crc = 0
    for bit in frame_bits[-CRC_BITS:]:
        received_crc = (received_crc << 1) | int(bit)
    return crc16_ccitt(payload) == received_crc


def hamming_encode(bits: np.ndarray) -> np.ndarray:
    """Systematic Hamming(7,4), even parity; data at positions 3,5,6,7."""
    bits = np.asarray(bits, dtype=np.uint8)
    if len(bits) % HAMMING_K:
        raise ValueError("Hamming(7,4) input length must be divisible by four")
    d = bits.reshape(-1, 4)
    out = np.empty((len(d), 7), dtype=np.uint8)
    d1, d2, d3, d4 = d.T
    out[:, 0] = d1 ^ d2 ^ d4
    out[:, 1] = d1 ^ d3 ^ d4
    out[:, 2] = d1
    out[:, 3] = d2 ^ d3 ^ d4
    out[:, 4] = d2
    out[:, 5] = d3
    out[:, 6] = d4
    return out.reshape(-1)


def _hamming_codebook() -> Tuple[np.ndarray, np.ndarray]:
    messages = np.array([[(i >> s) & 1 for s in (3, 2, 1, 0)] for i in range(16)], dtype=np.uint8)
    codewords = np.stack([hamming_encode(m) for m in messages])
    return messages, codewords


_HAMMING_MESSAGES, _HAMMING_CODEWORDS = _hamming_codebook()


def hamming_decode_llr(llr: np.ndarray) -> np.ndarray:
    """Soft ML Hamming decoder; positive LLR means bit 0 is more likely."""
    llr = np.asarray(llr, dtype=float)
    if len(llr) % HAMMING_N:
        raise ValueError("Hamming LLR length must be divisible by seven")
    blocks = llr.reshape(-1, HAMMING_N)
    # Score each valid codeword under independent bit LLRs.
    signs = 1.0 - 2.0 * _HAMMING_CODEWORDS.astype(float)
    scores = blocks @ signs.T
    best = np.argmax(scores, axis=1)
    return _HAMMING_MESSAGES[best].reshape(-1).astype(np.uint8)


def make_constellation(modulation: str) -> Tuple[np.ndarray, np.ndarray]:
    if modulation == "BPSK":
        labels = np.array([[0], [1]], dtype=np.uint8)
        points = np.array([1 + 0j, -1 + 0j], dtype=np.complex128)
    elif modulation == "QPSK":
        labels = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.uint8)
        points = np.array([
            (1 + 1j) / np.sqrt(2),
            (1 - 1j) / np.sqrt(2),
            (-1 + 1j) / np.sqrt(2),
            (-1 - 1j) / np.sqrt(2),
        ], dtype=np.complex128)
    elif modulation == "16QAM":
        labels = np.array([[(i >> s) & 1 for s in (3, 2, 1, 0)] for i in range(16)], dtype=np.uint8)
        level_map = {(0, 0): -3, (0, 1): -1, (1, 1): 1, (1, 0): 3}
        points = np.array([
            complex(level_map[tuple(row[:2])], level_map[tuple(row[2:])]) / np.sqrt(10)
            for row in labels
        ], dtype=np.complex128)
    else:
        raise ValueError(f"Unsupported modulation: {modulation}")
    return points, labels


_CONSTELLATIONS = {m: make_constellation(m) for m in MODULATIONS}


def modulate(bits: np.ndarray, modulation: str) -> np.ndarray:
    points, labels = _CONSTELLATIONS[modulation]
    k = labels.shape[1]
    bits = np.asarray(bits, dtype=np.uint8)
    if len(bits) % k:
        raise ValueError(f"{modulation} requires input length divisible by {k}")
    groups = bits.reshape(-1, k)
    label_to_index = {tuple(row.tolist()): i for i, row in enumerate(labels)}
    indices = np.fromiter((label_to_index[tuple(row.tolist())] for row in groups), dtype=int, count=len(groups))
    return points[indices]


def demodulate_hard(symbols: np.ndarray, modulation: str) -> np.ndarray:
    points, labels = _CONSTELLATIONS[modulation]
    # Chunk to keep temporary allocations small.
    pieces = []
    for start in range(0, len(symbols), 4096):
        chunk = symbols[start:start + 4096]
        distances = np.abs(chunk[:, None] - points[None, :]) ** 2
        pieces.append(labels[np.argmin(distances, axis=1)].reshape(-1))
    return np.concatenate(pieces).astype(np.uint8) if pieces else np.array([], dtype=np.uint8)


def make_ofdm_packet(coded_bits: np.ndarray, modulation: str) -> Tuple[np.ndarray, float, int, int]:
    """Create one normalized OFDM waveform; returns waveform, scale, OFDM symbols, data symbols."""
    data_symbols = modulate(coded_bits, modulation)
    num_data_symbols = len(data_symbols)
    num_ofdm_symbols = math.ceil(num_data_symbols / NUM_DATA_SUBCARRIERS)

    grid = np.zeros((num_ofdm_symbols, NFFT), dtype=np.complex128)
    grid[:, PILOT_SC] = 1.0 + 0j
    data_grid = grid[:, DATA_SC].copy()
    data_grid.reshape(-1)[:num_data_symbols] = data_symbols
    grid[:, DATA_SC] = data_grid

    useful = np.fft.ifft(grid, axis=1, norm="ortho")
    with_cp = np.concatenate([useful[:, -CP_LEN:], useful], axis=1)
    waveform = with_cp.reshape(-1)

    # Exact per-packet normalization including cyclic-prefix samples.
    # Total transmitted packet energy = PAYLOAD_BITS, hence Eb=1.
    energy = float(np.sum(np.abs(waveform) ** 2))
    if not np.isfinite(energy) or energy <= 0:
        raise RuntimeError("Invalid OFDM packet energy")
    scale = math.sqrt(PAYLOAD_BITS / energy)
    return waveform * scale, scale, num_ofdm_symbols, num_data_symbols


def generate_channel(rng: np.random.Generator) -> np.ndarray:
    """Three-tap quasi-static Rayleigh channel with normalized average tap powers."""
    return complex_gaussian(rng, (len(TAP_POWERS),)) * np.sqrt(TAP_POWERS)


def estimate_frequency_response_ls(Y: np.ndarray, scale: float) -> np.ndarray:
    """Pilot LS estimates with periodic linear interpolation over subcarriers."""
    pilot_est = Y[:, PILOT_SC] / scale  # known pilot symbol is +1
    all_bins = np.arange(NFFT)
    x_ext = np.concatenate([[PILOT_SC[-1] - NFFT], PILOT_SC, [PILOT_SC[0] + NFFT]])
    h_est = np.empty((Y.shape[0], NFFT), dtype=np.complex128)
    for row in range(Y.shape[0]):
        y_ext_real = np.concatenate([[pilot_est[row, -1].real], pilot_est[row].real, [pilot_est[row, 0].real]])
        y_ext_imag = np.concatenate([[pilot_est[row, -1].imag], pilot_est[row].imag, [pilot_est[row, 0].imag]])
        h_est[row] = np.interp(all_bins, x_ext, y_ext_real) + 1j * np.interp(all_bins, x_ext, y_ext_imag)
    return h_est


def demap_llr(Y_data: np.ndarray, channel_data: np.ndarray, scale: float, noise_variance: float, modulation: str) -> np.ndarray:
    """Max-log LLRs from raw frequency-domain observations; positive favors bit 0."""
    points, labels = _CONSTELLATIONS[modulation]
    # Y_data and channel_data are flattened in OFDM-symbol/subcarrier order.
    means = (scale * channel_data)[:, None] * points[None, :]
    distances = np.abs(Y_data[:, None] - means) ** 2 / max(noise_variance, 1e-15)
    bit_llrs = []
    for bit_index in range(labels.shape[1]):
        d0 = np.min(distances[:, labels[:, bit_index] == 0], axis=1)
        d1 = np.min(distances[:, labels[:, bit_index] == 1], axis=1)
        bit_llrs.append(d1 - d0)
    return np.stack(bit_llrs, axis=1).reshape(-1)


def receive_one_attempt(
    tx_waveform: np.ndarray,
    scale: float,
    num_ofdm_symbols: int,
    num_data_symbols: int,
    channel_taps: np.ndarray,
    noise_variance: float,
    modulation: str,
    csi_mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Transmit one HARQ round and return coded-bit LLRs."""
    convolved = np.convolve(tx_waveform, channel_taps, mode="full")[:len(tx_waveform)]
    noise = complex_gaussian(rng, convolved.shape) * np.sqrt(noise_variance)
    received = convolved + noise

    block_len = NFFT + CP_LEN
    rx_blocks = received.reshape(num_ofdm_symbols, block_len)
    useful = rx_blocks[:, CP_LEN:]
    Y = np.fft.fft(useful, axis=1, norm="ortho")

    true_h = np.fft.fft(channel_taps, n=NFFT)
    if csi_mode == "Perfect CSI":
        h_grid = np.broadcast_to(true_h, (num_ofdm_symbols, NFFT))
    elif csi_mode == "LS":
        h_grid = estimate_frequency_response_ls(Y, scale)
    else:
        raise ValueError(f"Unknown CSI mode: {csi_mode}")

    received_data = Y[:, DATA_SC].reshape(-1)[:num_data_symbols]
    estimated_channel_data = h_grid[:, DATA_SC].reshape(-1)[:num_data_symbols]
    return demap_llr(received_data, estimated_channel_data, scale, noise_variance, modulation)


def decode_frame(combined_llr: np.ndarray) -> Tuple[np.ndarray, bool]:
    coded_bits = (combined_llr < 0).astype(np.uint8)
    decoded = hamming_decode_llr(combined_llr)
    return decoded, check_crc(decoded)


def simulate_packet(
    payload: np.ndarray,
    channel_taps: np.ndarray,
    snr_db: float,
    modulation: str,
    csi_mode: str,
    rng: np.random.Generator,
) -> Dict[str, float]:
    frame = append_crc(payload)
    coded = hamming_encode(frame)
    tx_waveform, scale, n_ofdm, n_data = make_ofdm_packet(coded, modulation)
    gamma = 10.0 ** (snr_db / 10.0)
    noise_variance = 1.0 / gamma  # Eb=1 by packet-energy normalization above.

    combined_llr = np.zeros(len(coded), dtype=float)
    recovered = np.zeros(PAYLOAD_BITS, dtype=np.uint8)
    crc_ok = False
    attempts = 0

    for attempt in range(1, MAX_HARQ_ATTEMPTS + 1):
        attempts = attempt
        round_llr = receive_one_attempt(
            tx_waveform, scale, n_ofdm, n_data, channel_taps,
            noise_variance, modulation, csi_mode, rng,
        )
        combined_llr += round_llr[:len(coded)]
        decoded_frame, crc_ok = decode_frame(combined_llr)
        recovered = decoded_frame[:PAYLOAD_BITS]
        if crc_ok and np.array_equal(recovered, payload):
            break

    bit_errors = int(np.count_nonzero(recovered != payload))
    packet_error = int(bit_errors > 0)
    channel_uses = attempts * len(tx_waveform)  # Includes CP samples.
    success = int(packet_error == 0)
    return {
        "bit_errors": bit_errors,
        "packet_error": packet_error,
        "success": success,
        "crc_ok": int(crc_ok),
        "attempts": attempts,
        "channel_uses": channel_uses,
        "ofdm_symbols_per_attempt": n_ofdm,
        "data_symbols": n_data,
        "scale": scale,
    }


def run_self_tests() -> None:
    assert len(PILOT_SC) == NUM_PILOT_SUBCARRIERS
    assert len(DATA_SC) == NUM_DATA_SUBCARRIERS
    assert crc16_ccitt(np.unpackbits(np.frombuffer(b"123456789", dtype=np.uint8))) == 0x29B1

    rng = np.random.default_rng(123)
    for modulation in MODULATIONS:
        k = _CONSTELLATIONS[modulation][1].shape[1]
        test_bits = rng.integers(0, 2, 400 * k, dtype=np.uint8)
        recovered = demodulate_hard(modulate(test_bits, modulation), modulation)
        assert np.array_equal(test_bits, recovered), f"{modulation} mapping round-trip failed"
        points, _ = _CONSTELLATIONS[modulation]
        assert abs(float(np.mean(np.abs(points) ** 2)) - 1.0) < 1e-12, f"{modulation} constellation is not unit average energy"

    test_bits = rng.integers(0, 2, PAYLOAD_BITS + CRC_BITS, dtype=np.uint8)
    encoded = hamming_encode(test_bits)
    noiseless_llr = (1.0 - 2.0 * encoded.astype(float)) * 50.0
    decoded = hamming_decode_llr(noiseless_llr)
    assert np.array_equal(test_bits, decoded), "Hamming noiseless decode failed"
    assert check_crc(append_crc(test_bits[:PAYLOAD_BITS]))

    # One full noiseless OFDM/receiver round for each modulation.
    payload = rng.integers(0, 2, PAYLOAD_BITS, dtype=np.uint8)
    taps = np.array([1.0 + 0j])
    for modulation in MODULATIONS:
        frame = hamming_encode(append_crc(payload))
        waveform, scale, n_ofdm, n_data = make_ofdm_packet(frame, modulation)
        llr = receive_one_attempt(
            waveform, scale, n_ofdm, n_data, taps, 1e-12,
            modulation, "Perfect CSI", np.random.default_rng(7),
        )
        decoded_frame, crc_ok = decode_frame(llr[:len(frame)])
        assert crc_ok and np.array_equal(decoded_frame[:PAYLOAD_BITS], payload), f"{modulation} noiseless OFDM recovery failed"


def make_channel_and_payload_banks(num_packets: int) -> Tuple[np.ndarray, np.ndarray]:
    channel_rng = np.random.default_rng(RANDOM_SEED)
    payload_rng = np.random.default_rng(RANDOM_SEED + 1)
    channels = np.stack([generate_channel(channel_rng) for _ in range(num_packets)])
    payloads = payload_rng.integers(0, 2, (num_packets, PAYLOAD_BITS), dtype=np.uint8)
    return channels, payloads


def evaluate(num_packets: int, snr_values: list[float], output_dir: Path) -> pd.DataFrame:
    channels, payloads = make_channel_and_payload_banks(num_packets)
    rows = []
    for snr_index, snr_db in enumerate(snr_values):
        for mod_index, modulation in enumerate(MODULATIONS):
            # The same channel and payload banks are reused across modulation and CSI choices.
            for csi_index, csi_mode in enumerate(CSI_MODES):
                rng = np.random.default_rng(RANDOM_SEED + 10000 * snr_index + 100 * mod_index + csi_index)
                total_bit_errors = 0
                total_packets = 0
                packet_errors = 0
                successes = 0
                crc_passes = 0
                attempts_total = 0
                channel_uses_total = 0
                n_ofdm = None
                n_data = None

                for packet_index in range(num_packets):
                    result = simulate_packet(
                        payloads[packet_index], channels[packet_index], snr_db,
                        modulation, csi_mode, rng,
                    )
                    total_bit_errors += result["bit_errors"]
                    packet_errors += result["packet_error"]
                    successes += result["success"]
                    crc_passes += result["crc_ok"]
                    attempts_total += result["attempts"]
                    channel_uses_total += result["channel_uses"]
                    total_packets += 1
                    n_ofdm = result["ofdm_symbols_per_attempt"]
                    n_data = result["data_symbols"]

                ber = total_bit_errors / (total_packets * PAYLOAD_BITS)
                per = packet_errors / total_packets
                outage_rate = 0.0  # This fixed-modulation benchmark does not make outage decisions.
                goodput = (successes * PAYLOAD_BITS / channel_uses_total) if channel_uses_total else 0.0
                rows.append({
                    "snr_ebn0_db": float(snr_db),
                    "modulation": modulation,
                    "csi_mode": csi_mode,
                    "packets": total_packets,
                    "payload_bits_per_packet": PAYLOAD_BITS,
                    "coded_bits": PAYLOAD_BITS + CRC_BITS,
                    "hamming_encoded_bits": len(hamming_encode(append_crc(payloads[0]))),
                    "ofdm_symbols_per_attempt": n_ofdm,
                    "data_symbols_per_packet": n_data,
                    "ber": ber,
                    "per": per,
                    "packet_success_rate": successes / total_packets,
                    "crc_pass_rate": crc_passes / total_packets,
                    "average_harq_attempts": attempts_total / total_packets,
                    "goodput_bits_per_complex_channel_use": goodput,
                    "outage_rate": outage_rate,
                    "mean_channel_uses_per_packet": channel_uses_total / total_packets,
                })
                print(
                    f"Eb/N0={snr_db:>4.1f} dB | {modulation:5s} | {csi_mode:10s} | "
                    f"BER={ber:.4e} | PER={per:.4f} | "
                    f"Attempts={attempts_total / total_packets:.2f} | Goodput={goodput:.4f}"
                )

    dataframe = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output_dir / "experiment31_results.csv", index=False)
    summary = {
        "experiment": "Experiment 31 — Multi-Modulation OFDM Reliability Benchmark",
        "snr_convention": "Eb/N0 dB; each OFDM packet including CP is normalized to total energy equal to 256 payload bits (Eb=1)",
        "channel_model": "3-tap quasi-static Rayleigh, normalized average tap powers [0.8, 0.4, 0.2]",
        "fft_size": NFFT,
        "cyclic_prefix": CP_LEN,
        "data_subcarriers": int(len(DATA_SC)),
        "pilot_subcarriers": int(len(PILOT_SC)),
        "payload_bits": PAYLOAD_BITS,
        "crc": "CRC-16/CCITT-FALSE",
        "channel_code": "Hamming(7,4), soft maximum-likelihood decoding",
        "harq": f"Chase-style LLR combining, maximum {MAX_HARQ_ATTEMPTS} attempts, same quasi-static channel and fresh AWGN each attempt",
        "packets_per_configuration": num_packets,
        "snr_points_db": snr_values,
        "limitations": [
            "This is a simplified SISO frequency-selective Rayleigh/AWGN OFDM simulation.",
            "LS channel estimation uses pilot-based periodic linear interpolation.",
            "The perfect-CSI case is an idealized reference, not a deployable receiver.",
            "HARQ repeats the same coded frame over the same quasi-static channel; it does not create independent fading diversity.",
            "Goodput denominator includes time-domain samples and cyclic-prefix overhead, but excludes processing time and external protocol overhead.",
            "This experiment does not establish 3GPP compliance or real-world 6G performance."
        ]
    }
    (output_dir / "experiment31_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_plots(dataframe, output_dir)
    return dataframe


def save_plots(dataframe: pd.DataFrame, output_dir: Path) -> None:
    metrics = [
        ("ber", "BER", "experiment31_ber_vs_snr.png", True),
        ("per", "Packet Error Rate", "experiment31_per_vs_snr.png", True),
        ("goodput_bits_per_complex_channel_use", "Goodput (payload bits / complex channel use)", "experiment31_goodput_vs_snr.png", False),
    ]
    for column, ylabel, filename, log_scale in metrics:
        fig, ax = plt.subplots(figsize=(10, 6))
        for modulation in MODULATIONS:
            for csi_mode in CSI_MODES:
                subset = dataframe[(dataframe["modulation"] == modulation) & (dataframe["csi_mode"] == csi_mode)].sort_values("snr_ebn0_db")
                label = f"{modulation} — {csi_mode}"
                values = subset[column].to_numpy(dtype=float)
                if log_scale:
                    values = np.maximum(values, 1.0 / (PAYLOAD_BITS * subset["packets"].to_numpy(dtype=float)))
                ax.plot(subset["snr_ebn0_db"], values, marker="o", label=label)
        ax.set_xlabel("Eb/N0 (dB)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Experiment 31: {ylabel} vs Eb/N0")
        ax.grid(True, which="both", alpha=0.3)
        if log_scale:
            ax.set_yscale("log")
        ax.legend(ncol=2)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=180)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 31 multi-modulation OFDM benchmark")
    parser.add_argument("--packets", type=int, default=300, help="Packets per SNR/modulation/CSI configuration (default: 300)")
    parser.add_argument("--snrs", type=float, nargs="+", default=DEFAULT_SNRS, help="Eb/N0 points in dB")
    parser.add_argument("--output", type=Path, default=Path("outputs") / "experiment31", help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.packets < 1:
        raise SystemExit("--packets must be at least 1")
    if not args.snrs:
        raise SystemExit("Provide at least one SNR point")

    print("=" * 88)
    print("EXPERIMENT 31 — MULTI-MODULATION OFDM RELIABILITY BENCHMARK")
    print("=" * 88)
    print(f"Packets/configuration : {args.packets}")
    print(f"SNR points (Eb/N0 dB): {args.snrs}")
    print(f"Modulations           : {MODULATIONS}")
    print(f"CSI modes             : {CSI_MODES}")
    print(f"OFDM                  : NFFT={NFFT}, CP={CP_LEN}, data={len(DATA_SC)}, pilots={len(PILOT_SC)}")
    print(f"Coding                : CRC-16 + Hamming(7,4), HARQ max={MAX_HARQ_ATTEMPTS}")
    print("SNR definition        : Eb/N0, Eb=1 from packet energy normalization")

    print("\nRunning built-in validation tests...")
    run_self_tests()
    print("All built-in validation tests passed.\n")

    results = evaluate(args.packets, args.snrs, args.output)
    print("\n" + "=" * 88)
    print("EXPERIMENT 31 COMPLETED")
    print("=" * 88)
    print(results.to_string(index=False))
    print(f"\nSaved results and plots to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
