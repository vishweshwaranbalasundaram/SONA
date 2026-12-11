"""
======================================================================
NVIDIA_SONA — EXPERIMENT 28
CHANNEL CODING + CRC ERROR DETECTION
======================================================================

Purpose
-------
Compare uncoded BPSK with BPSK protected by a Hamming(7,4) block code,
using a CRC-16/IBM-3740 (often called CRC-16/CCITT-FALSE) to detect
corrupted packets.

The simulation deliberately starts with real AWGN rather than fading.
This isolates the effect of coding and packet error detection before
HARQ is introduced in Experiment 29.

Frame format
------------
256 information bits | 16 CRC bits = 272-bit protected frame.

Uncoded:
    272 BPSK channel symbols.

Hamming(7,4):
    Each group of 4 protected bits becomes 7 coded bits.
    272 / 4 = 68 codewords; 68 * 7 = 476 BPSK channel symbols.

Fair energy convention
----------------------
Eb/N0 is defined per original information bit. Each method's BPSK
amplitude is sqrt(information_bits / transmitted_channel_symbols).
Therefore, each complete packet uses the same total transmit energy
(256 normalized energy units), including CRC and FEC overhead.
Noise variance per real dimension is N0/2 = 1/(2*Eb/N0).

Metrics
-------
- Information-bit BER after decoding.
- True payload packet error rate (at least one payload bit wrong).
- CRC failure rate (receiver detects/rejects the frame).
- CRC detection rate among corrupted payload packets.
- Undetected error rate (payload wrong but CRC passes).
- Correct-delivery goodput, with CRC/FEC overhead included.

Important
---------
Hamming(7,4) corrects one hard-decision bit error per 7-bit codeword.
It is a teaching code, not the LDPC/Polar coding used in 5G NR.
This is an AWGN educational baseline, not a full 5G/6G PHY.

CRC parameters: CRC-16/IBM-3740, poly=0x1021, init=0xFFFF,
RefIn=False, RefOut=False, XorOut=0x0000.
The standard check value for ASCII "123456789" is 0x29B1.
======================================================================
"""

from pathlib import Path
import math
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ======================================================================
# 1. CONFIGURATION
# ======================================================================

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(parents=True, exist_ok=True)

PAYLOAD_BITS = 256
CRC_BITS = 16
FRAME_BITS = PAYLOAD_BITS + CRC_BITS

PACKETS_PER_SNR = 5000
EBN0_DB_VALUES = [-2, 0, 2, 4, 6, 8, 10]

HAMMING_N = 7
HAMMING_K = 4

CRC_POLY = 0x1021
CRC_INIT = 0xFFFF
CRC_XOROUT = 0x0000

SEED = 2801

UNCODED_CHANNEL_BITS = FRAME_BITS
HAMMING_CODEWORDS_PER_PACKET = FRAME_BITS // HAMMING_K
HAMMING_CHANNEL_BITS = HAMMING_CODEWORDS_PER_PACKET * HAMMING_N

if FRAME_BITS % HAMMING_K != 0:
    raise ValueError("Protected frame length must be divisible by 4.")

UNCODED_RATE = PAYLOAD_BITS / UNCODED_CHANNEL_BITS
HAMMING_RATE = PAYLOAD_BITS / HAMMING_CHANNEL_BITS


# ======================================================================
# 2. CRC-16 / IBM-3740 (CRC-16/CCITT-FALSE)
# ======================================================================

def crc16_ibm3740(payload_bits: np.ndarray) -> np.ndarray:
    """Return one CRC-16/IBM-3740 value per row of MSB-first input bits."""
    bits = np.asarray(payload_bits, dtype=np.uint8)
    if bits.ndim != 2:
        raise ValueError("payload_bits must be a 2-D array.")

    crc = np.full(bits.shape[0], CRC_INIT, dtype=np.uint16)

    for column in range(bits.shape[1]):
        input_bit = bits[:, column].astype(np.uint16)
        top_bit = (crc >> 15) & 1
        crc = (crc << 1) & 0xFFFF
        feedback = top_bit ^ input_bit
        crc ^= np.where(feedback != 0, CRC_POLY, 0).astype(np.uint16)

    crc ^= CRC_XOROUT
    return crc


def crc_to_bits(crc_values: np.ndarray) -> np.ndarray:
    """Convert uint16 CRC values to 16 MSB-first bits per frame."""
    shifts = np.arange(15, -1, -1, dtype=np.uint16)
    return ((crc_values[:, None] >> shifts[None, :]) & 1).astype(np.uint8)


def append_crc(payload: np.ndarray) -> np.ndarray:
    crc_values = crc16_ibm3740(payload)
    return np.concatenate(
        [payload.astype(np.uint8), crc_to_bits(crc_values)],
        axis=1
    )


def check_crc(decoded_frame: np.ndarray):
    """Return (crc_valid, decoded_payload) for received protected frames."""
    payload = decoded_frame[:, :PAYLOAD_BITS].astype(np.uint8)
    received_crc = decoded_frame[:, PAYLOAD_BITS:FRAME_BITS].astype(np.uint8)
    calculated_crc = crc_to_bits(crc16_ibm3740(payload))
    crc_valid = np.all(received_crc == calculated_crc, axis=1)
    return crc_valid, payload


def crc_self_test():
    test_bytes = np.frombuffer(b"123456789", dtype=np.uint8)
    test_bits = np.unpackbits(test_bytes).reshape(1, -1)
    value = int(crc16_ibm3740(test_bits)[0])
    if value != 0x29B1:
        raise RuntimeError(
            f"CRC self-test failed: expected 0x29B1, got 0x{value:04X}"
        )
    return value


# ======================================================================
# 3. HAMMING(7,4) ENCODER / SINGLE-ERROR-CORRECTING DECODER
# ======================================================================

def hamming74_encode(frame_bits: np.ndarray) -> np.ndarray:
    """Encode rows of bits; each 4-bit group becomes a 7-bit codeword.

    Codeword positions (1-based):
      [p1, p2, d1, p4, d2, d3, d4]

    Even parity:
      p1 = d1 xor d2 xor d4
      p2 = d1 xor d3 xor d4
      p4 = d2 xor d3 xor d4
    """
    bits = np.asarray(frame_bits, dtype=np.uint8)
    if bits.ndim != 2 or bits.shape[1] % 4 != 0:
        raise ValueError("frame_bits must be 2-D with a bit length divisible by 4.")

    groups = bits.reshape(bits.shape[0], -1, 4)
    d1 = groups[:, :, 0]
    d2 = groups[:, :, 1]
    d3 = groups[:, :, 2]
    d4 = groups[:, :, 3]

    p1 = d1 ^ d2 ^ d4
    p2 = d1 ^ d3 ^ d4
    p4 = d2 ^ d3 ^ d4

    codewords = np.stack(
        [p1, p2, d1, p4, d2, d3, d4],
        axis=-1
    )
    return codewords.reshape(bits.shape[0], -1)


def hamming74_decode(received_bits: np.ndarray) -> np.ndarray:
    """Hard-decision syndrome decoder; corrects one error per codeword."""
    bits = np.asarray(received_bits, dtype=np.uint8)
    if bits.ndim != 2 or bits.shape[1] % 7 != 0:
        raise ValueError("received_bits must be 2-D with a bit length divisible by 7.")

    codewords = bits.reshape(bits.shape[0], -1, 7).copy()

    # Syndrome checks use the parity sets for positions 1, 2 and 4.
    s1 = codewords[:, :, 0] ^ codewords[:, :, 2] ^ codewords[:, :, 4] ^ codewords[:, :, 6]
    s2 = codewords[:, :, 1] ^ codewords[:, :, 2] ^ codewords[:, :, 5] ^ codewords[:, :, 6]
    s4 = codewords[:, :, 3] ^ codewords[:, :, 4] ^ codewords[:, :, 5] ^ codewords[:, :, 6]

    syndrome = s1 + 2 * s2 + 4 * s4

    # A non-zero syndrome identifies the 1-based bit position to flip.
    for position in range(1, 8):
        mask = (syndrome == position)
        codewords[:, :, position - 1] ^= mask.astype(np.uint8)

    # Recover data positions 3, 5, 6 and 7.
    data = codewords[:, :, [2, 4, 5, 6]]
    return data.reshape(bits.shape[0], -1)


def hamming_self_test():
    test = np.array(
        [
            [0, 0, 0, 0],
            [0, 1, 1, 0],
            [1, 0, 1, 1],
            [1, 1, 1, 0]
        ],
        dtype=np.uint8
    )
    encoded = hamming74_encode(test)
    for bit_position in range(7):
        corrupted = encoded.copy()
        corrupted[:, bit_position] ^= 1
        recovered = hamming74_decode(corrupted)
        if not np.array_equal(recovered, test):
            raise RuntimeError(
                f"Hamming single-bit correction self-test failed at position {bit_position + 1}."
            )

    # Also ensure a clean codeword round-trips.
    if not np.array_equal(hamming74_decode(encoded), test):
        raise RuntimeError("Hamming clean round-trip self-test failed.")


# ======================================================================
# 4. BPSK TRANSMISSION AND RECEIVER
# ======================================================================

def bpsk_transmit_receive(
    bits: np.ndarray,
    ebn0_db: float,
    information_rate: float,
    rng: np.random.Generator
) -> np.ndarray:
    """Transmit BPSK over real AWGN using Eb/N0 per payload information bit."""
    gamma_b = 10.0 ** (ebn0_db / 10.0)

    # Each packet's total signal energy equals PAYLOAD_BITS:
    # N_channel_symbols * (PAYLOAD_BITS/N_channel_symbols).
    amplitude = math.sqrt(information_rate)

    # With Eb=1, N0=1/(Eb/N0); real AWGN variance is N0/2.
    noise_std = math.sqrt(1.0 / (2.0 * gamma_b))

    symbols = 1.0 - 2.0 * bits.astype(np.float64)
    transmitted = amplitude * symbols
    received = transmitted + rng.normal(
        loc=0.0,
        scale=noise_std,
        size=transmitted.shape
    )

    # Coherent BPSK hard decision; positive -> bit 0, negative -> bit 1.
    return (received < 0.0).astype(np.uint8)


# ======================================================================
# 5. PACKET METRICS
# ======================================================================

def evaluate_decoded_frames(
    original_payload: np.ndarray,
    decoded_frame: np.ndarray,
    channel_symbols_per_packet: int
):
    crc_valid, decoded_payload = check_crc(decoded_frame)

    bit_errors_per_packet = np.sum(
        decoded_payload != original_payload,
        axis=1
    )
    payload_error = bit_errors_per_packet > 0

    # A packet is correctly delivered only when its payload is truly correct
    # and its CRC passes. CRC-pass-but-corrupted-payload events are counted
    # separately as undetected corruption.
    correct_delivery = (~payload_error) & crc_valid

    corrupted_packets = int(np.sum(payload_error))
    crc_detected_corruptions = int(np.sum(payload_error & (~crc_valid)))
    undetected_corruptions = int(np.sum(payload_error & crc_valid))
    crc_rejections = int(np.sum(~crc_valid))

    total_payload_bits = original_payload.size
    total_channel_uses = original_payload.shape[0] * channel_symbols_per_packet

    bit_errors = int(np.sum(bit_errors_per_packet))
    correct_packets = int(np.sum(correct_delivery))

    return {
        "payload_ber": bit_errors / total_payload_bits,
        "payload_per": corrupted_packets / original_payload.shape[0],
        "crc_failure_rate": crc_rejections / original_payload.shape[0],
        "crc_detection_rate": (
            crc_detected_corruptions / corrupted_packets
            if corrupted_packets > 0 else np.nan
        ),
        "undetected_error_rate": undetected_corruptions / original_payload.shape[0],
        "undetected_fraction_of_corrupt_packets": (
            undetected_corruptions / corrupted_packets
            if corrupted_packets > 0 else np.nan
        ),
        "correct_delivery_rate": correct_packets / original_payload.shape[0],
        "goodput_bpshz": correct_packets * PAYLOAD_BITS / total_channel_uses,
        "bit_errors": bit_errors,
        "payload_bits": total_payload_bits,
        "payload_error_packets": corrupted_packets,
        "crc_rejected_packets": crc_rejections,
        "crc_detected_corruptions": crc_detected_corruptions,
        "undetected_corruptions": undetected_corruptions,
        "correct_packets": correct_packets,
        "total_packets": original_payload.shape[0],
        "channel_uses_per_packet": channel_symbols_per_packet,
    }


# ======================================================================
# 6. ONE SIMULATION POINT
# ======================================================================

def simulate_one_snr(
    ebn0_db: float,
    packet_count: int,
    seed: int
):
    rng = np.random.default_rng(seed)

    # Both systems see the same original payload bits.
    payload = rng.integers(
        0,
        2,
        size=(packet_count, PAYLOAD_BITS),
        dtype=np.uint8
    )

    protected_frame = append_crc(payload)

    # ------------------------------
    # Uncoded BPSK + CRC
    # ------------------------------
    uncoded_rx = bpsk_transmit_receive(
        bits=protected_frame,
        ebn0_db=ebn0_db,
        information_rate=UNCODED_RATE,
        rng=np.random.default_rng(seed + 101)
    )

    uncoded_metrics = evaluate_decoded_frames(
        original_payload=payload,
        decoded_frame=uncoded_rx,
        channel_symbols_per_packet=UNCODED_CHANNEL_BITS
    )

    # ------------------------------
    # Hamming(7,4) BPSK + CRC
    # ------------------------------
    encoded_frame = hamming74_encode(protected_frame)

    coded_rx = bpsk_transmit_receive(
        bits=encoded_frame,
        ebn0_db=ebn0_db,
        information_rate=HAMMING_RATE,
        rng=np.random.default_rng(seed + 202)
    )

    decoded_frame = hamming74_decode(coded_rx)

    hamming_metrics = evaluate_decoded_frames(
        original_payload=payload,
        decoded_frame=decoded_frame,
        channel_symbols_per_packet=HAMMING_CHANNEL_BITS
    )

    # Include code rate and channel-use cost explicitly.
    uncoded_metrics["information_rate_bpshz"] = UNCODED_RATE
    hamming_metrics["information_rate_bpshz"] = HAMMING_RATE

    return uncoded_metrics, hamming_metrics


# ======================================================================
# 7. MAIN EXPERIMENT
# ======================================================================

def main():
    start = time.perf_counter()

    print("\n" + "=" * 78)
    print("EXPERIMENT 28 — CHANNEL CODING + CRC")
    print("=" * 78)
    print(f"Project root: {ROOT}")
    print(f"Output directory: {OUTPUT}")
    print(f"Payload bits/packet: {PAYLOAD_BITS}")
    print(f"CRC bits: {CRC_BITS}")
    print(f"Protected frame bits: {FRAME_BITS}")
    print(f"Packets per Eb/N0 point: {PACKETS_PER_SNR}")
    print(f"Eb/N0 values (dB): {EBN0_DB_VALUES}")
    print("Channel: real AWGN, coherent BPSK, hard decisions")
    print("FEC: Hamming(7,4), rate 4/7, single-error correction")
    print("CRC: CRC-16/IBM-3740 (CRC-16/CCITT-FALSE)")
    print("Energy convention: equal total energy per information bit")
    print("Backend: NumPy on CPU; CUDA is not used.")

    print("\nSELF-TESTS")
    crc_check = crc_self_test()
    hamming_self_test()
    print(f"CRC check vector '123456789': 0x{crc_check:04X} (PASS)")
    print("Hamming clean decode + all 7 single-bit correction positions: PASS")

    print("\nFRAME AND RATE ACCOUNTING")
    print(f"Uncoded: {UNCODED_CHANNEL_BITS} channel uses/packet; information rate={UNCODED_RATE:.6f}")
    print(f"Hamming: {HAMMING_CHANNEL_BITS} channel uses/packet; information rate={HAMMING_RATE:.6f}")
    print(f"Both methods use {PAYLOAD_BITS} normalized energy units per packet.")

    rows = []

    for index, ebn0_db in enumerate(EBN0_DB_VALUES):
        print(f"\nSimulating Eb/N0 = {ebn0_db:>3} dB ...")

        uncoded, hamming = simulate_one_snr(
            ebn0_db=ebn0_db,
            packet_count=PACKETS_PER_SNR,
            seed=SEED + 1000 * index
        )

        for method, metrics in [
            ("Uncoded BPSK + CRC", uncoded),
            ("Hamming(7,4) + BPSK + CRC", hamming)
        ]:
            row = {
                "ebn0_db": ebn0_db,
                "method": method,
            }
            row.update(metrics)
            rows.append(row)

            crc_detection = metrics["crc_detection_rate"]
            crc_detection_text = (
                f"{crc_detection:.4f}"
                if np.isfinite(crc_detection) else "N/A"
            )

            print(
                f"  {method:30s} "
                f"BER={metrics['payload_ber']:.6e} | "
                f"Payload PER={metrics['payload_per']:.4f} | "
                f"CRC reject={metrics['crc_failure_rate']:.4f} | "
                f"CRC detection={crc_detection_text} | "
                f"Goodput={metrics['goodput_bpshz']:.4f}"
            )

    results = pd.DataFrame(rows)
    csv_path = OUTPUT / "experiment28_channel_coding_results.csv"
    results.to_csv(csv_path, index=False)

    # Pivot summary with both methods on one row per Eb/N0.
    summary = results[[
        "ebn0_db", "method", "payload_ber", "payload_per",
        "crc_failure_rate", "crc_detection_rate",
        "undetected_error_rate", "correct_delivery_rate",
        "goodput_bpshz", "information_rate_bpshz"
    ]].copy()
    summary_path = OUTPUT / "experiment28_channel_coding_summary.csv"
    summary.to_csv(summary_path, index=False)

    # ------------------------------
    # Plot 1: BER
    # ------------------------------
    fig, ax = plt.subplots(figsize=(9, 6))
    for method in results["method"].unique():
        subset = results[results["method"] == method]
        y = np.maximum(subset["payload_ber"].to_numpy(), 1e-7)
        ax.semilogy(
            subset["ebn0_db"], y,
            marker="o", linewidth=2, label=method
        )
    ax.set_xlabel("Eb/N0 (dB), per information bit")
    ax.set_ylabel("Payload BER")
    ax.set_title("Experiment 28: Channel Coding — BER")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    ber_plot = OUTPUT / "experiment28_ber_comparison.png"
    fig.savefig(ber_plot, dpi=180)
    plt.close(fig)

    # ------------------------------
    # Plot 2: Payload PER
    # ------------------------------
    fig, ax = plt.subplots(figsize=(9, 6))
    for method in results["method"].unique():
        subset = results[results["method"] == method]
        ax.plot(
            subset["ebn0_db"], subset["payload_per"],
            marker="o", linewidth=2, label=method
        )
    ax.set_xlabel("Eb/N0 (dB), per information bit")
    ax.set_ylabel("Payload packet error rate")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Experiment 28: Channel Coding — Packet Error Rate")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    per_plot = OUTPUT / "experiment28_per_comparison.png"
    fig.savefig(per_plot, dpi=180)
    plt.close(fig)

    # ------------------------------
    # Plot 3: Correct-delivery goodput
    # ------------------------------
    fig, ax = plt.subplots(figsize=(9, 6))
    for method in results["method"].unique():
        subset = results[results["method"] == method]
        ax.plot(
            subset["ebn0_db"], subset["goodput_bpshz"],
            marker="o", linewidth=2, label=method
        )
    ax.set_xlabel("Eb/N0 (dB), per information bit")
    ax.set_ylabel("Correct-delivery goodput (bit/s/Hz)")
    ax.set_title("Experiment 28: Reliability vs Throughput")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    goodput_plot = OUTPUT / "experiment28_goodput_comparison.png"
    fig.savefig(goodput_plot, dpi=180)
    plt.close(fig)

    # ------------------------------
    # Plot 4: CRC detection
    # ------------------------------
    fig, ax = plt.subplots(figsize=(9, 6))
    for method in results["method"].unique():
        subset = results[results["method"] == method]
        y = subset["crc_detection_rate"].to_numpy(dtype=float)
        ax.plot(
            subset["ebn0_db"], y,
            marker="o", linewidth=2, label=method
        )
    ax.set_xlabel("Eb/N0 (dB), per information bit")
    ax.set_ylabel("CRC detection rate among corrupted payloads")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Experiment 28: CRC Error Detection")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    crc_plot = OUTPUT / "experiment28_crc_detection.png"
    fig.savefig(crc_plot, dpi=180)
    plt.close(fig)

    # ------------------------------
    # Print final concise summary
    # ------------------------------
    print("\n" + "=" * 78)
    print("EXPERIMENT 28 — FINAL SUMMARY")
    print("=" * 78)
    print(
        results[[
            "ebn0_db", "method", "payload_ber", "payload_per",
            "crc_failure_rate", "undetected_error_rate", "goodput_bpshz"
        ]].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    print("\nOUTPUT FILES")
    for path in [csv_path, summary_path, ber_plot, per_plot, goodput_plot, crc_plot]:
        print(f" - {path}")

    elapsed = time.perf_counter() - start
    print(f"\nElapsed time: {elapsed:.2f} seconds")
    print("EXPERIMENT 28 COMPLETED")


if __name__ == "__main__":
    main()
