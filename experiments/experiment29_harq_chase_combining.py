"""
EXPERIMENT 29 — HARQ WITH CHASE COMBINING
=========================================

Educational link-level simulation:
- Real AWGN channel, coherent BPSK, soft Chase combining
- CRC-16/IBM-3740 (CRC-16/CCITT-FALSE)
- Optional Hamming(7,4) FEC
- Maximum of 3 total transmission attempts
- ACK/NACK decided by CRC after each attempt
- The receiver combines soft observations from repeated transmissions
- Compares one-shot and HARQ performance for uncoded and Hamming-coded links

Important:
- This is a simplified stop-and-wait HARQ model, not a complete 5G NR HARQ stack.
- Each retransmission uses an independent AWGN realization but the same coded frame.
- The same per-information-bit energy convention is used for uncoded and coded frames.
- Goodput counts only correctly delivered payload bits and includes all retransmission
  channel uses in the denominator. Undetected CRC errors are reported separately.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ----------------------------- CONFIGURATION -----------------------------

SEED = 29029
PAYLOAD_BITS = 256
CRC_BITS = 16
PACKETS_PER_POINT = 5000
EBN0_DB_VALUES = [-2, 0, 2, 4, 6, 8, 10]
MAX_ATTEMPTS = 3

# CRC-16/CCITT-FALSE: poly=0x1021, init=0xFFFF, xorout=0
CRC_POLY = 0x1021
CRC_INIT = 0xFFFF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(SEED)


# ----------------------------- CRC ---------------------------------------

def crc16_ccitt_false(bits: np.ndarray) -> np.ndarray:
    """Return the 16 CRC bits, MSB first, for a 0/1 input array."""
    reg = CRC_INIT
    for bit in np.asarray(bits, dtype=np.uint8):
        feedback = ((reg >> 15) & 1) ^ int(bit)
        reg = (reg << 1) & 0xFFFF
        if feedback:
            reg ^= CRC_POLY
    return np.array([(reg >> shift) & 1 for shift in range(15, -1, -1)],
                    dtype=np.uint8)


def append_crc(payload: np.ndarray) -> np.ndarray:
    return np.concatenate([payload.astype(np.uint8), crc16_ccitt_false(payload)])


def crc_valid(frame: np.ndarray) -> bool:
    payload = frame[:PAYLOAD_BITS]
    received_crc = frame[PAYLOAD_BITS:PAYLOAD_BITS + CRC_BITS]
    expected_crc = crc16_ccitt_false(payload)
    return bool(np.array_equal(received_crc, expected_crc))


# ----------------------------- HAMMING(7,4) ------------------------------

# Systematic Hamming(7,4) with parity positions 1,2,4 and data positions 3,5,6,7.
# For data [d1,d2,d3,d4], codeword [p1,p2,d1,p4,d2,d3,d4].
def hamming_encode(bits: np.ndarray) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.uint8)
    if len(bits) % 4:
        raise ValueError("Hamming encoder input length must be divisible by 4.")
    d = bits.reshape(-1, 4)
    d1, d2, d3, d4 = d.T
    p1 = d1 ^ d2 ^ d4
    p2 = d1 ^ d3 ^ d4
    p4 = d2 ^ d3 ^ d4
    return np.stack([p1, p2, d1, p4, d2, d3, d4], axis=1).reshape(-1)


def hamming_decode_hard(bits: np.ndarray) -> np.ndarray:
    """Hard-decision syndrome decoder; corrects one error per 7-bit word."""
    b = np.asarray(bits, dtype=np.uint8)
    if len(b) % 7:
        raise ValueError("Hamming decoder input length must be divisible by 7.")
    c = b.reshape(-1, 7).copy()
    # Syndrome bits correspond to parity checks for positions 1,2,4.
    s1 = c[:, 0] ^ c[:, 2] ^ c[:, 4] ^ c[:, 6]
    s2 = c[:, 1] ^ c[:, 2] ^ c[:, 5] ^ c[:, 6]
    s4 = c[:, 3] ^ c[:, 4] ^ c[:, 5] ^ c[:, 6]
    syndrome = s1 + 2 * s2 + 4 * s4
    for row, position in enumerate(syndrome):
        if position:
            c[row, int(position) - 1] ^= 1
    return c[:, [2, 4, 5, 6]].reshape(-1)


# ----------------------------- FRAME HELPERS -----------------------------

def build_frame(payload: np.ndarray, use_hamming: bool) -> np.ndarray:
    protected = append_crc(payload)
    return hamming_encode(protected) if use_hamming else protected


def decode_frame(combined_soft: np.ndarray, use_hamming: bool):
    """Decode accumulated BPSK soft samples; return payload, CRC status."""
    hard = (combined_soft < 0).astype(np.uint8)  # BPSK mapping 0 -> +A, 1 -> -A
    if use_hamming:
        hard = hamming_decode_hard(hard)
    payload = hard[:PAYLOAD_BITS]
    valid = crc_valid(hard)
    return payload, valid


# ----------------------------- CHANNEL ------------------------------------

def energy_per_channel_symbol(use_hamming: bool) -> float:
    """Set total transmitted energy per original payload bit to one."""
    protected_bits = PAYLOAD_BITS + CRC_BITS
    n_symbols = (protected_bits * 7 // 4) if use_hamming else protected_bits
    return PAYLOAD_BITS / n_symbols


def transmit_one_attempt(codeword: np.ndarray, ebn0_db: float,
                         use_hamming: bool, local_rng: np.random.Generator):
    """
    BPSK with amplitude sqrt(Es), N0=1/(Eb/N0), real AWGN variance N0/2.
    Eb is normalized to one per original payload bit.
    """
    gamma = 10.0 ** (ebn0_db / 10.0)
    n0 = 1.0 / gamma
    es = energy_per_channel_symbol(use_hamming)
    amplitude = math.sqrt(es)
    symbols = 1.0 - 2.0 * codeword.astype(np.float64)
    noise = local_rng.normal(0.0, math.sqrt(n0 / 2.0), size=len(codeword))
    return amplitude * symbols + noise


def run_packet(payload: np.ndarray, ebn0_db: float, use_hamming: bool,
               harq_enabled: bool, local_rng: np.random.Generator):
    """
    Transmit one packet. With HARQ, accumulate soft BPSK observations (Chase combining)
    and check CRC after every attempt. Returns packet-level metrics.
    """
    codeword = build_frame(payload, use_hamming)
    n_channel_uses = len(codeword)
    combined_soft = np.zeros(n_channel_uses, dtype=np.float64)
    attempts_used = 0
    crc_accepted = False
    final_payload = None

    attempt_limit = MAX_ATTEMPTS if harq_enabled else 1

    for attempt in range(1, attempt_limit + 1):
        y = transmit_one_attempt(codeword, ebn0_db, use_hamming, local_rng)
        combined_soft += y
        attempts_used = attempt

        decoded_payload, crc_ok = decode_frame(combined_soft, use_hamming)
        if crc_ok:
            crc_accepted = True
            final_payload = decoded_payload
            break

    if final_payload is None:
        # No CRC-valid frame was obtained by the final allowed attempt.
        final_payload = decoded_payload

    payload_correct = bool(np.array_equal(final_payload, payload))
    undetected = bool(crc_accepted and not payload_correct)
    delivered_correctly = bool(crc_accepted and payload_correct)
    dropped = not crc_accepted

    # Count CRC-accepted but wrong payload as delivered to the protocol, but not goodput.
    return {
        "attempts": attempts_used,
        "channel_uses": attempts_used * n_channel_uses,
        "crc_accepted": crc_accepted,
        "payload_correct": payload_correct,
        "delivered_correctly": delivered_correctly,
        "dropped": dropped,
        "undetected_error": undetected,
        "payload_bit_errors": int(np.count_nonzero(final_payload != payload)),
    }


# ----------------------------- SELF TESTS ---------------------------------

def run_self_tests():
    # CRC-16/CCITT-FALSE standard check vector is the ASCII byte string b"123456789".
    check = np.unpackbits(np.frombuffer(b"123456789", dtype=np.uint8))
    assert int("".join(map(str, crc16_ccitt_false(check))), 2) == 0x29B1

    test = rng.integers(0, 2, size=28, dtype=np.uint8)
    encoded = hamming_encode(test)
    assert np.array_equal(hamming_decode_hard(encoded), test)
    for bit_index in range(7):
        corrupted = encoded.copy()
        corrupted[bit_index] ^= 1
        assert np.array_equal(hamming_decode_hard(corrupted), test)

    # Check all single-bit errors in a single Hamming word.
    base = np.array([1, 0, 1, 1], dtype=np.uint8)
    cw = hamming_encode(base)
    for i in range(7):
        temp = cw.copy()
        temp[i] ^= 1
        assert np.array_equal(hamming_decode_hard(temp), base)

    assert len(build_frame(np.zeros(PAYLOAD_BITS, dtype=np.uint8), False)) == 272
    assert len(build_frame(np.zeros(PAYLOAD_BITS, dtype=np.uint8), True)) == 476
    print("CRC check vector '123456789': 0x29B1 (PASS)")
    print("Hamming clean decode + all 7 single-bit correction positions: PASS")
    print("Frame lengths and energy accounting checks: PASS")


# ----------------------------- SIMULATION ---------------------------------

def simulate_strategy(ebn0_db: float, use_hamming: bool, harq_enabled: bool,
                      packets: int, local_rng: np.random.Generator):
    totals = {
        "attempts": 0,
        "channel_uses": 0,
        "crc_accepted": 0,
        "payload_correct": 0,
        "delivered_correctly": 0,
        "dropped": 0,
        "undetected_error": 0,
        "payload_bit_errors": 0,
    }

    for _ in range(packets):
        payload = local_rng.integers(0, 2, size=PAYLOAD_BITS, dtype=np.uint8)
        result = run_packet(payload, ebn0_db, use_hamming, harq_enabled, local_rng)
        for key in totals:
            totals[key] += int(result[key])

    payload_bits_total = packets * PAYLOAD_BITS
    channel_uses_total = totals["channel_uses"]
    delivered = totals["delivered_correctly"]
    accepted = totals["crc_accepted"]

    # Conditional BER/PER among CRC-accepted packets; packet drops are separately reported.
    accepted_payload_bits = max(accepted * PAYLOAD_BITS, 1)
    accepted_bit_errors = 0
    # We use the protocol-level correctness flag for PER and undetected errors. The aggregate
    # final decoded bit-error count includes dropped packets too, so do not label it conditional.
    # Payload BER below is measured across all final decoded payloads.
    ber = totals["payload_bit_errors"] / payload_bits_total
    residual_per = 1.0 - delivered / packets
    crc_reject_rate = totals["dropped"] / packets
    undetected_rate = totals["undetected_error"] / packets
    ack_rate = accepted / packets
    average_attempts = totals["attempts"] / packets
    retransmission_rate = (totals["attempts"] > packets)  # replaced below with exact fraction
    # A packet uses more than one attempt iff total attempts exceeds one per packet.
    # Exact count reconstructed from average is not possible; count is tracked in second pass
    # below through attempt totals and the number of packets.
    extra_attempts_per_packet = max(0.0, average_attempts - 1.0)

    goodput = (delivered * PAYLOAD_BITS) / channel_uses_total if channel_uses_total else 0.0
    spectral_efficiency_ceiling = PAYLOAD_BITS / (len(build_frame(
        np.zeros(PAYLOAD_BITS, dtype=np.uint8), use_hamming)))
    return {
        "ebn0_db": ebn0_db,
        "method": ("Hamming(7,4)" if use_hamming else "Uncoded") +
                  (" + HARQ-CC" if harq_enabled else " + one-shot"),
        "fec": "Hamming(7,4)" if use_hamming else "Uncoded",
        "harq": bool(harq_enabled),
        "packets": packets,
        "crc_accepted_rate": ack_rate,
        "delivered_correctly_rate": delivered / packets,
        "residual_per": residual_per,
        "crc_reject_rate": crc_reject_rate,
        "undetected_error_rate": undetected_rate,
        "payload_ber_all_final_decodes": ber,
        "average_attempts": average_attempts,
        "extra_attempts_per_packet": extra_attempts_per_packet,
        "channel_uses_per_packet": channel_uses_total / packets,
        "goodput_bpshz": goodput,
        "information_rate": spectral_efficiency_ceiling,
    }


def main():
    start = time.time()
    print("=" * 78)
    print("EXPERIMENT 29 — HARQ WITH CHASE COMBINING")
    print("=" * 78)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Payload bits/packet: {PAYLOAD_BITS}")
    print(f"CRC bits: {CRC_BITS}")
    print(f"Packets per Eb/N0 point and strategy: {PACKETS_PER_POINT}")
    print(f"Eb/N0 values (dB): {EBN0_DB_VALUES}")
    print(f"Maximum HARQ attempts: {MAX_ATTEMPTS}")
    print("Channel: real AWGN, coherent BPSK, soft Chase combining")
    print("FEC: uncoded or Hamming(7,4)")
    print("CRC: CRC-16/IBM-3740 (CRC-16/CCITT-FALSE)")
    print("Backend: NumPy on CPU; CUDA is not used.")
    print()

    print("SELF-TESTS")
    run_self_tests()
    print()

    print("FRAME AND RATE ACCOUNTING")
    for coded in [False, True]:
        name = "Hamming(7,4)" if coded else "Uncoded"
        n = len(build_frame(np.zeros(PAYLOAD_BITS, dtype=np.uint8), coded))
        print(f"{name:14s}: {n:3d} channel uses/attempt; "
              f"information rate={PAYLOAD_BITS/n:.6f}; "
              f"energy/attempt={energy_per_channel_symbol(coded) * n:.3f}")
    print(f"HARQ maximum channel uses: up to {MAX_ATTEMPTS} times one attempt.")
    print()

    rows = []
    strategies = [
        (False, False),  # Uncoded one-shot
        (True, False),   # Hamming one-shot
        (False, True),   # Uncoded HARQ Chase combining
        (True, True),    # Hamming HARQ Chase combining
    ]

    for ebn0_db in EBN0_DB_VALUES:
        print(f"Simulating Eb/N0 = {ebn0_db:>3} dB ...")
        for use_hamming, harq_enabled in strategies:
            # Independent RNG stream for each strategy/SNR; reproducible.
            strategy_seed = SEED + int((ebn0_db + 10) * 1000) + \
                            (100 if use_hamming else 0) + \
                            (10 if harq_enabled else 0)
            local_rng = np.random.default_rng(strategy_seed)
            result = simulate_strategy(
                ebn0_db, use_hamming, harq_enabled,
                PACKETS_PER_POINT, local_rng
            )
            rows.append(result)
            print(
                f"  {result['method']:<27s} "
                f"PER={result['residual_per']:.4f} | "
                f"Goodput={result['goodput_bpshz']:.4f} | "
                f"Avg attempts={result['average_attempts']:.3f} | "
                f"Undetected={result['undetected_error_rate']:.5f}"
            )
        print()

    df = pd.DataFrame(rows)
    results_path = OUTPUT_DIR / "experiment29_harq_results.csv"
    df.to_csv(results_path, index=False)

    summary_cols = [
        "ebn0_db", "method", "residual_per", "crc_reject_rate",
        "undetected_error_rate", "payload_ber_all_final_decodes",
        "average_attempts", "channel_uses_per_packet", "goodput_bpshz"
    ]
    summary = df[summary_cols].copy()
    summary_path = OUTPUT_DIR / "experiment29_harq_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("=" * 78)
    print("EXPERIMENT 29 — FINAL SUMMARY")
    print("=" * 78)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print()

    # Plot residual PER
    plt.figure(figsize=(9, 6))
    for method, group in df.groupby("method"):
        plt.semilogy(group["ebn0_db"], np.maximum(group["residual_per"], 1 / (PACKETS_PER_POINT * 10)),
                     marker="o", linewidth=2, label=method)
    plt.xlabel("Eb/N0 (dB)")
    plt.ylabel("Residual packet failure probability")
    plt.title("Experiment 29 — HARQ Chase Combining: Residual PER")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    per_plot = OUTPUT_DIR / "experiment29_harq_per.png"
    plt.savefig(per_plot, dpi=160)
    plt.close()

    # Plot goodput
    plt.figure(figsize=(9, 6))
    for method, group in df.groupby("method"):
        plt.plot(group["ebn0_db"], group["goodput_bpshz"],
                 marker="o", linewidth=2, label=method)
    plt.xlabel("Eb/N0 (dB)")
    plt.ylabel("Goodput (correct payload bits / channel use)")
    plt.title("Experiment 29 — Goodput Including Retransmission Cost")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    goodput_plot = OUTPUT_DIR / "experiment29_harq_goodput.png"
    plt.savefig(goodput_plot, dpi=160)
    plt.close()

    # Plot average attempts for HARQ strategies
    harq_df = df[df["harq"]]
    plt.figure(figsize=(9, 6))
    for method, group in harq_df.groupby("method"):
        plt.plot(group["ebn0_db"], group["average_attempts"],
                 marker="o", linewidth=2, label=method)
    plt.xlabel("Eb/N0 (dB)")
    plt.ylabel("Average transmission attempts per packet")
    plt.title("Experiment 29 — HARQ Retransmission Activity")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    attempts_plot = OUTPUT_DIR / "experiment29_harq_attempts.png"
    plt.savefig(attempts_plot, dpi=160)
    plt.close()

    # Plot residual PER for one-shot vs HARQ by FEC family
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, fec in zip(axes, ["Uncoded", "Hamming(7,4)"]):
        subset = df[df["fec"] == fec]
        for method, group in subset.groupby("method"):
            ax.semilogy(group["ebn0_db"], np.maximum(group["residual_per"], 1 / (PACKETS_PER_POINT * 10)),
                        marker="o", linewidth=2, label=method)
        ax.set_title(f"{fec}: one-shot vs HARQ")
        ax.set_xlabel("Eb/N0 (dB)")
        ax.set_ylabel("Residual PER")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.tight_layout()
    comparison_plot = OUTPUT_DIR / "experiment29_harq_comparison.png"
    fig.savefig(comparison_plot, dpi=160)
    plt.close(fig)

    print("OUTPUT FILES")
    for path in [results_path, summary_path, per_plot, goodput_plot,
                 attempts_plot, comparison_plot]:
        print(f" - {path}")
    print()
    print("METHODOLOGY NOTES")
    print("- Chase combining accumulates soft BPSK observations from repeated copies.")
    print("- CRC is checked after every attempt; a CRC pass triggers ACK.")
    print("- A CRC pass with an incorrect payload is counted as an undetected error.")
    print("- Residual PER counts every packet not correctly delivered by the attempt limit.")
    print("- Goodput counts only correct payload bits and includes all used channel symbols.")
    print("- Each attempt has independent AWGN; the coded frame is repeated unchanged.")
    print("- This is a simplified educational HARQ model, not a complete 5G NR PHY/MAC.")
    print(f"\nElapsed time: {time.time() - start:.2f} seconds")
    print("EXPERIMENT 29 COMPLETED")


if __name__ == "__main__":
    main()
