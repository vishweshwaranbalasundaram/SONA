
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch


# ==========================================================
# EXPERIMENT 14: HIGH-FREQUENCY DOPPLER AND OFDM NUMEROLOGY
# ==========================================================

DEVICE = torch.device(
    f"cuda:{torch.cuda.current_device()}"
    if torch.cuda.is_available()
    else "cpu"
)

CARRIER_FREQUENCIES = [3.5e9, 28e9]
SPEEDS_KMH = [0, 30, 60, 120]
SUBCARRIER_SPACINGS = [15e3, 60e3]

N = 64
CP_LENGTH = 16
NUM_SYMBOLS = 5000
SNR_DB = 30

SPEED_OF_LIGHT = 3e8

torch.manual_seed(42)

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

print("=" * 70)
print("EXPERIMENT 14: HIGH-FREQUENCY DOPPLER AND OFDM NUMEROLOGY")
print("=" * 70)

print(f"Device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(DEVICE)}")

print(f"OFDM subcarriers: {N}")
print(f"Cyclic prefix: {CP_LENGTH}")
print(f"OFDM symbols: {NUM_SYMBOLS}")
print(f"SNR: {SNR_DB} dB")


# ==========================================================
# 1. QPSK FUNCTIONS
# ==========================================================

def qpsk_modulate(bits):
    real = 1.0 - 2.0 * bits[..., 0].float()
    imag = 1.0 - 2.0 * bits[..., 1].float()

    return torch.complex(real, imag) / math.sqrt(2)


def qpsk_demodulate(symbols):
    bit_real = (symbols.real < 0).long()
    bit_imag = (symbols.imag < 0).long()

    return torch.stack([bit_real, bit_imag], dim=-1)


# ==========================================================
# 2. GENERATE THE SAME DATA FOR ALL CONFIGURATIONS
# ==========================================================

bits = torch.randint(
    0,
    2,
    (NUM_SYMBOLS, N, 2),
    device=DEVICE
)

symbols = qpsk_modulate(bits)

time_domain = torch.fft.ifft(
    symbols,
    dim=1,
    norm="ortho"
)

cp = time_domain[:, -CP_LENGTH:]

tx_signal = torch.cat(
    [cp, time_domain],
    dim=1
)

total_bits = bits.numel()

print(f"Transmitted bits per configuration: {total_bits:,}")


# ==========================================================
# 3. RESULTS STORAGE
# ==========================================================

results = {}
doppler_table = {}

snr_linear = 10 ** (SNR_DB / 10)
noise_variance = 1.0 / snr_linear

symbol_length = N + CP_LENGTH

# Reuse the same noise for every configuration.
noise_real = torch.randn(
    NUM_SYMBOLS,
    symbol_length,
    device=DEVICE
)

noise_imag = torch.randn(
    NUM_SYMBOLS,
    symbol_length,
    device=DEVICE
)

noise = torch.complex(noise_real, noise_imag)
noise *= math.sqrt(noise_variance / 2)


# ==========================================================
# 4. RUN ALL CONFIGURATIONS
# ==========================================================

for carrier in CARRIER_FREQUENCIES:

    carrier_ghz = carrier / 1e9

    for spacing in SUBCARRIER_SPACINGS:

        spacing_khz = spacing / 1e3

        sample_rate = N * spacing
        duration_samples = torch.arange(
            symbol_length,
            device=DEVICE,
            dtype=torch.float32
        )

        symbol_indices = torch.arange(
            NUM_SYMBOLS,
            device=DEVICE,
            dtype=torch.float32
        )

        absolute_sample_indices = (
            symbol_indices[:, None] * symbol_length
            + duration_samples[None, :]
        )

        sample_times = absolute_sample_indices / sample_rate

        midpoint_indices = (
            symbol_indices * symbol_length
            + CP_LENGTH
            + N / 2
        )

        midpoint_times = midpoint_indices / sample_rate

        key = (carrier_ghz, spacing_khz)
        results[key] = []
        doppler_table[key] = []

        print("\n" + "=" * 65)
        print(
            f"CARRIER: {carrier_ghz:g} GHz | "
            f"SUBCARRIER SPACING: {spacing_khz:g} kHz"
        )
        print("=" * 65)

        for speed_kmh in SPEEDS_KMH:

            speed_mps = speed_kmh / 3.6

            max_doppler = (
                speed_mps / SPEED_OF_LIGHT
            ) * carrier

            normalized_doppler = max_doppler / spacing

            doppler_table[key].append(
                (speed_kmh, max_doppler, normalized_doppler)
            )

            # Single-path Doppler channel.
            phase = (
                2 * math.pi
                * max_doppler
                * sample_times
            )

            channel = torch.exp(1j * phase)

            # Apply channel and noise.
            received = tx_signal * channel + noise

            # Remove cyclic prefix.
            received = received[:, CP_LENGTH:]

            # FFT receiver.
            received_symbols = torch.fft.fft(
                received,
                dim=1,
                norm="ortho"
            )

            # Ideal common-phase correction at symbol midpoint.
            midpoint_phase = (
                2 * math.pi
                * max_doppler
                * midpoint_times
            )

            correction = torch.exp(
                -1j * midpoint_phase
            )

            corrected = (
                received_symbols
                * correction[:, None]
            )

            estimated_bits = qpsk_demodulate(corrected)

            errors = torch.sum(
                estimated_bits != bits
            ).item()

            ber = errors / total_bits

            results[key].append(ber)

            print(
                f"Speed: {speed_kmh:3d} km/h | "
                f"Doppler: {max_doppler:8.2f} Hz | "
                f"Normalized: {normalized_doppler:.5f} | "
                f"Errors: {errors:7d} | "
                f"BER: {ber:.6e}"
            )


# ==========================================================
# 5. PLOT BER VS SPEED
# ==========================================================

for carrier in CARRIER_FREQUENCIES:

    carrier_ghz = carrier / 1e9

    plt.figure(figsize=(10, 6))

    for spacing in SUBCARRIER_SPACINGS:

        spacing_khz = spacing / 1e3
        key = (carrier_ghz, spacing_khz)

        plt.semilogy(
            SPEEDS_KMH,
            results[key],
            marker="o",
            label=f"{spacing_khz:g} kHz"
        )

    plt.xlabel("Mobile speed (km/h)")
    plt.ylabel("Bit Error Rate (BER)")
    plt.title(
        f"OFDM Doppler Performance at {carrier_ghz:g} GHz"
    )
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend(title="Subcarrier spacing")
    plt.tight_layout()

    filename = output_dir / (
        f"high_frequency_doppler_{carrier_ghz:g}GHz.png"
    )

    plt.savefig(filename, dpi=200)
    plt.close()


# ==========================================================
# 6. PLOT NORMALIZED DOPPLER
# ==========================================================

labels = []
values = []

for carrier in CARRIER_FREQUENCIES:

    carrier_ghz = carrier / 1e9

    for spacing in SUBCARRIER_SPACINGS:

        spacing_khz = spacing / 1e3
        key = (carrier_ghz, spacing_khz)

        for speed, doppler, normalized in doppler_table[key]:

            if speed == 120:
                labels.append(
                    f"{carrier_ghz:g}GHz\n{spacing_khz:g}kHz"
                )
                values.append(normalized)

plt.figure(figsize=(10, 6))

plt.bar(labels, values)

plt.ylabel("Normalized Doppler")
plt.title("Normalized Doppler at 120 km/h")
plt.grid(True, axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()

plt.savefig(
    output_dir / "normalized_doppler_comparison.png",
    dpi=200
)

plt.close()


# ==========================================================
# 7. FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 70)
print("FINAL SUMMARY: BER AT 120 km/h")
print("=" * 70)

for carrier in CARRIER_FREQUENCIES:

    carrier_ghz = carrier / 1e9

    for spacing in SUBCARRIER_SPACINGS:

        spacing_khz = spacing / 1e3
        key = (carrier_ghz, spacing_khz)

        ber = results[key][-1]
        doppler = doppler_table[key][-1][1]
        normalized = doppler_table[key][-1][2]

        print(
            f"{carrier_ghz:g} GHz | "
            f"{spacing_khz:g} kHz | "
            f"Doppler {doppler:.2f} Hz | "
            f"Normalized {normalized:.5f} | "
            f"BER {ber:.6e}"
        )

print("\nEXPERIMENT COMPLETED")
print(f"Graphs saved in: {output_dir.resolve()}")
print("=" * 70)
