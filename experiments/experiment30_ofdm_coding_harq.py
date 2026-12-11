"""
EXPERIMENT 30B — OFDM RECEIVER VALIDATION AND SNR CALIBRATION

Validation-first version of Experiment 30:
1) noiseless end-to-end tests,
2) perfect-CSI versus LS-pilot channel estimation,
3) uncoded/Hamming and one-shot/HARQ comparisons,
4) explicit Eb/N0 normalization using total transmitted packet energy.

Educational model, not a standards-compliant 5G NR implementation.
"""

from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SEED = 301230
PAYLOAD_BITS = 256
PACKETS_PER_POINT = 1200
EBN0_DB = [0, 4, 8, 12, 16, 20]
MAX_ATTEMPTS = 3
N_FFT = 64
CP = 8
N_TAPS = 3
N_OFDM = 5
PILOTS = np.arange(0, N_FFT, 4)
DATA = np.array([k for k in range(N_FFT) if k not in set(PILOTS.tolist())])
CAPACITY = N_OFDM * len(DATA) * 2
POLY = 0x1021
INIT = 0xFFFF
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

METHODS = [
    ("Uncoded / one-shot / LS", False, False, False),
    ("Hamming / one-shot / LS", True, False, False),
    ("Uncoded / HARQ / LS", False, True, False),
    ("Hamming / HARQ / LS", True, True, False),
    ("Uncoded / HARQ / perfect CSI", False, True, True),
    ("Hamming / HARQ / perfect CSI", True, True, True),
]


def bits_to_bytes(bits):
    return np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()


def crc16(data: bytes) -> int:
    crc = INIT
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = (((crc << 1) ^ POLY) & 0xFFFF) if crc & 0x8000 else ((crc << 1) & 0xFFFF)
    return crc


def add_crc(payload):
    c = crc16(bits_to_bytes(payload))
    cb = np.unpackbits(np.frombuffer(c.to_bytes(2, "big"), dtype=np.uint8))
    return np.concatenate([payload.astype(np.uint8), cb.astype(np.uint8)])


def crc_check(frame):
    payload = frame[:PAYLOAD_BITS]
    received = int.from_bytes(bits_to_bytes(frame[PAYLOAD_BITS:PAYLOAD_BITS + 16]), "big")
    return crc16(bits_to_bytes(payload)) == received, payload


def ham_encode(bits):
    d = np.asarray(bits, dtype=np.uint8).reshape(-1, 4)
    a, b, c, d4 = d.T
    p1, p2, p3 = a ^ b ^ d4, a ^ c ^ d4, b ^ c ^ d4
    return np.stack([a, b, c, d4, p1, p2, p3], axis=1).reshape(-1)


def ham_decode(bits):
    c = np.asarray(bits, dtype=np.uint8).reshape(-1, 7).copy()
    s1 = c[:, 0] ^ c[:, 1] ^ c[:, 3] ^ c[:, 4]
    s2 = c[:, 0] ^ c[:, 2] ^ c[:, 3] ^ c[:, 5]
    s3 = c[:, 1] ^ c[:, 2] ^ c[:, 3] ^ c[:, 6]
    syn = s1 + 2*s2 + 4*s3
    for val, col in {3:0, 5:1, 6:2, 7:3, 1:4, 2:5, 4:6}.items():
        c[syn == val, col] ^= 1
    return c[:, :4].reshape(-1)


def qpsk(bits):
    b = np.asarray(bits, dtype=np.float64).reshape(-1, 2)
    return ((1 - 2*b[:, 0]) + 1j*(1 - 2*b[:, 1])) / np.sqrt(2)


def make_waveform(coded_bits):
    padded = np.zeros(CAPACITY, dtype=np.uint8)
    padded[:len(coded_bits)] = coded_bits
    grid = np.zeros((N_OFDM, N_FFT), dtype=np.complex128)
    grid[:, DATA] = qpsk(padded).reshape(N_OFDM, len(DATA))
    grid[:, PILOTS] = 1 + 0j
    td = np.fft.ifft(grid, axis=1, norm="ortho")
    blocks = np.concatenate([td[:, -CP:], td], axis=1)
    raw = blocks.reshape(-1)
    # Precisely fix energy per packet to payload-bit count.
    scale = np.sqrt(PAYLOAD_BITS / np.sum(np.abs(raw)**2))
    return raw * scale, scale


def rx_llrs(rx, taps, scale, noise_var, perfect_csi):
    blocks = rx.reshape(N_OFDM, N_FFT + CP)
    ygrid = np.empty((N_OFDM, N_FFT), dtype=np.complex128)
    for s in range(N_OFDM):
        ygrid[s] = np.fft.fft(blocks[s, CP:], norm="ortho")

    if perfect_csi:
        h = np.fft.fft(np.pad(taps, (0, N_FFT-N_TAPS))) * scale
        hhat = np.tile(h, (N_OFDM, 1))
    else:
        hhat = np.empty((N_OFDM, N_FFT), dtype=np.complex128)
        for s in range(N_OFDM):
            hp = ygrid[s, PILOTS] / scale  # known pilot amplitude is scale
            # Periodic interpolation: append the first pilot at subcarrier 64
            # so the last three subcarriers interpolate across the FFT boundary.
            xp = np.concatenate([PILOTS, [N_FFT]])
            hp_wrap = np.concatenate([hp, [hp[0]]])
            hhat[s] = scale * (
                np.interp(np.arange(N_FFT), xp, hp_wrap.real)
                + 1j*np.interp(np.arange(N_FFT), xp, hp_wrap.imag)
            )

    yd = ygrid[:, DATA]
    hd = hhat[:, DATA]
    # MMSE equalizer and exact Gaussian LLR for the estimated scalar channel.
    den = np.abs(hd)**2 + noise_var
    z = yd * np.conj(hd) / den
    gain = np.abs(hd)**2 / den
    var_complex = np.maximum(noise_var * np.abs(hd)**2 / den**2, 1e-12)
    llr_i = 2*np.sqrt(2) * gain * z.real / var_complex
    llr_q = 2*np.sqrt(2) * gain * z.imag / var_complex
    return np.stack([llr_i, llr_q], axis=-1).reshape(-1)[:CAPACITY]


def decode(llr, coded_len, fec):
    hard = (llr[:coded_len] < 0).astype(np.uint8)
    bits = ham_decode(hard) if fec else hard
    bits = bits[:PAYLOAD_BITS+16]
    return crc_check(bits)


def transmit_packet(ebn0_db, fec, harq, perfect, rng, noiseless=False):
    payload = rng.integers(0, 2, PAYLOAD_BITS, dtype=np.uint8)
    frame = add_crc(payload)
    coded = ham_encode(frame) if fec else frame
    tx, scale = make_waveform(coded)
    taps = (rng.standard_normal(N_TAPS) + 1j*rng.standard_normal(N_TAPS))/np.sqrt(2*N_TAPS)
    gamma = 10**(ebn0_db/10)
    # E_tx = 256, k_info = 256 => Eb = 1. Therefore N0 = Eb/(Eb/N0).
    noise_var = 0.0 if noiseless else 1.0/gamma
    total_llr = np.zeros(CAPACITY)
    attempts = MAX_ATTEMPTS if harq else 1
    accepted = False
    delivered = False
    final_payload = np.zeros(PAYLOAD_BITS, dtype=np.uint8)
    used = 0

    for _ in range(attempts):
        # Independent AWGN, same quasi-static channel and same repeated OFDM frame.
        tx_blocks = tx.reshape(N_OFDM, N_FFT+CP)
        rx_blocks = np.empty_like(tx_blocks, dtype=np.complex128)
        for s in range(N_OFDM):
            conv = np.convolve(tx_blocks[s], taps)
            rx_blocks[s] = conv[:N_FFT+CP]
        clean = rx_blocks.reshape(-1)
        if noiseless:
            rx = clean
        else:
            noise = np.sqrt(noise_var/2)*(rng.standard_normal(len(clean))+1j*rng.standard_normal(len(clean)))
            rx = clean + noise
        llr = rx_llrs(rx, taps, scale, noise_var, perfect)
        total_llr += llr
        used += 1
        ok, dec = decode(total_llr, len(coded), fec)
        if ok:
            accepted = True
            final_payload = dec
            delivered = bool(np.array_equal(dec, payload))
            break
        if not harq:
            break
    if not accepted:
        _, final_payload = decode(total_llr, len(coded), fec)
    return delivered, accepted, used, int(np.count_nonzero(final_payload != payload))


def test_noiseless():
    rng = np.random.default_rng(999)
    for fec in (False, True):
        for perfect in (False, True):
            delivered, accepted, attempts, errors = transmit_packet(
                20, fec, False, perfect, rng, noiseless=True
            )
            assert delivered and accepted and attempts == 1 and errors == 0, (
                fec, perfect, delivered, accepted, errors
            )


def simulate_one_point(snr, fec, harq, perfect, seed):
    rng = np.random.default_rng(seed)
    good = accepted = undetected = attempts = bit_errors = 0
    for _ in range(PACKETS_PER_POINT):
        # The packet function internally generates its payload; accepted-but-wrong
        # CRC events are counted as not delivered by the delivered flag.
        delivered, crc_ok, n_attempts, errors = transmit_packet(
            snr, fec, harq, perfect, rng
        )
        good += int(delivered)
        accepted += int(crc_ok)
        undetected += int(crc_ok and not delivered)
        attempts += n_attempts
        bit_errors += errors
    avg_attempts = attempts/PACKETS_PER_POINT
    uses = avg_attempts*N_OFDM*(N_FFT+CP)
    goodput = good*PAYLOAD_BITS/(PACKETS_PER_POINT*uses)
    return {
        "residual_per": 1-good/PACKETS_PER_POINT,
        "crc_reject_rate": 1-accepted/PACKETS_PER_POINT,
        "undetected_error_rate": undetected/PACKETS_PER_POINT,
        "payload_ber_final_decode": bit_errors/(PACKETS_PER_POINT*PAYLOAD_BITS),
        "average_attempts": avg_attempts,
        "channel_uses_per_packet": uses,
        "goodput_bpshz": goodput,
        "successful_packets": good,
    }


def make_plots(df):
    for metric, ylabel, filename, log in [
        ("residual_per", "Residual packet error rate", "experiment30b_per.png", True),
        ("goodput_bpshz", "Goodput (payload bits / complex channel use)", "experiment30b_goodput.png", False),
        ("average_attempts", "Average transmissions per packet", "experiment30b_attempts.png", False),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for name, g in df.groupby("method"):
            y = np.maximum(g[metric], 1/PACKETS_PER_POINT) if log else g[metric]
            (ax.semilogy if log else ax.plot)(g.ebn0_db, y, marker="o", label=name)
        ax.set_xlabel("Eb/N0 (dB)")
        ax.set_ylabel(ylabel)
        ax.set_title("Experiment 30B — " + ylabel)
        ax.grid(True, which="both", alpha=.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT/filename, dpi=160)
        plt.close(fig)


def main():
    t0 = time.time()
    print("="*78)
    print("EXPERIMENT 30B — OFDM RECEIVER VALIDATION")
    print("="*78)
    print(f"OFDM: N={N_FFT}, CP={CP}, data tones={len(DATA)}, pilot tones={len(PILOTS)}, symbols={N_OFDM}")
    print(f"Payload={PAYLOAD_BITS} bits; CRC=16; Hamming-coded frame={(PAYLOAD_BITS+16)//4*7} bits")
    print(f"Packets/point/strategy={PACKETS_PER_POINT}; Eb/N0={EBN0_DB}; max attempts={MAX_ATTEMPTS}")
    print("Energy calibration: total transmitted packet energy=256; information bits=256; Eb=1; N0=1/(Eb/N0).")
    print("\nVALIDATION TESTS")
    assert crc16(b"123456789") == 0x29B1
    sample = np.array([1,0,1,1,0,0,1,0], dtype=np.uint8)
    enc = ham_encode(sample)
    assert np.array_equal(ham_decode(enc), sample)
    for i in range(7):
        damaged = enc.copy()
        damaged[i] ^= 1
        assert np.array_equal(ham_decode(damaged), sample)
    print("CRC-16 standard test vector: PASS")
    print("Hamming clean decode + 7 single-error corrections: PASS")
    test_noiseless()
    print("Noiseless end-to-end OFDM decode (LS and perfect CSI; uncoded and coded): PASS")

    print("\nSIMULATION")
    rows = []
    for si, snr in enumerate(EBN0_DB):
        print(f"\nEb/N0 = {snr:>2} dB")
        for mi, (name, fec, harq, perfect) in enumerate(METHODS):
            m = simulate_one_point(snr, fec, harq, perfect, SEED+si*10000+mi*1000)
            rows.append({"ebn0_db":snr, "method":name, **m})
            print(f"  {name:<31} PER={m['residual_per']:.4f} | Goodput={m['goodput_bpshz']:.4f} | "
                  f"Attempts={m['average_attempts']:.3f} | Undetected={m['undetected_error_rate']:.5f}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT/"experiment30b_results.csv", index=False)
    df.to_csv(OUT/"experiment30b_summary.csv", index=False)
    make_plots(df)
    print("\nSUMMARY")
    print(df[["ebn0_db","method","residual_per","goodput_bpshz","average_attempts"]].to_string(index=False))
    print("\nFILES")
    for f in ["experiment30b_results.csv","experiment30b_summary.csv",
              "experiment30b_per.png","experiment30b_goodput.png","experiment30b_attempts.png"]:
        print(OUT/f)
    print("\nNOTES")
    print("- Perfect CSI is an oracle benchmark; LS uses noisy pilot observations and interpolation.")
    print("- HARQ repeats the same OFDM frame over the same quasi-static channel with fresh AWGN.")
    print("- LLRs are summed across attempts; CRC pass alone is not counted as correct unless payload matches.")
    print("- Goodput denominator includes all transmitted OFDM samples, CP and pilot resources.")
    print("- Conformal/standard compliance is not claimed; this is an educational link-level model.")
    print(f"Elapsed: {time.time()-t0:.2f} s")
    print("EXPERIMENT 30B COMPLETED")


if __name__ == "__main__":
    main()
