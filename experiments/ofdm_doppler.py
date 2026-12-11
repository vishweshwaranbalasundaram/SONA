
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch


# ==========================================================
# EXPERIMENT 13: DOPPLER EFFECT ON OFDM
# ==========================================================

DEVICE = torch.device(
    f"cuda:{torch.cuda.current_device()}"
    if torch.cuda.is_available()
    else "cpu"
)

# OFDM configuration
N = 64
CP_LENGTH = 16
SUBCARRIER_SPACING = 15_000  # 15 kHz
SAMPLE_RATE = N * SUBCARRIER_SPACING

# Carrier and mobility
CARRIER_FREQUENCY = 3.5e9
SPEED_OF_LIGHT = 3e8
SPEEDS_KMH = [0, 30, 60, 120]

# Simulation
SNR_DB = [0, 4, 8, 12, 16, 20, 24]
NUM_SYMBOLS = 5000

SYMBOL_LENGTH = N + CP_LENGTH
SAMPLES_PER_SECOND = SAMPLE_RATE

torch.manual_seed(42)

print("=" * 65)
print("EXPERIMENT 13: DOPPLER EFFECT ON OFDM")
print("=" * 65)
print(f"Device: {DEVICE}")

if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(DEVICE)}")

print(f"OFDM subcarriers: {N}")
print(f"Cyclic prefix: {CP_LENGTH}")
print(f"Subcarrier spacing: {SUBCARRIER_SPACING / 1000:.1f} kHz")
print(f"Sample rate: {SAMPLE_RATE / 1e6:.2f} MHz")
print(f"Carrier frequency: {CARRIER_FREQUENCY / 1e9:.2f} GHz")
print(f"OFDM symbols: {NUM_SYMBOLS}")


# ==========================================================
# 1. QPSK MODULATION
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
# 2. GENERATE TRANSMITTED OFDM DATA
# ==========================================================

bits = torch.randint(
    0,
    2,
    (NUM_SYMBOLS, N, 2),
    device=DEVICE
)

qpsk_symbols = qpsk_modulate(bits)

# Convert frequency-domain symbols into time-domain OFDM.
time_domain = torch.fft.ifft(
    qpsk_symbols,
    dim=1,
    norm="ortho"
)

# Add cyclic prefix.
cp = time_domain[:, -CP_LENGTH:]

tx_signal = torch.cat(
    [cp, time_domain],
    dim=1
)

print("\nTransmitter ready.")
print(f"Transmitted bits: {bits.numel():,}")
print(f"OFDM samples per symbol: {SYMBOL_LENGTH}")


# ==========================================================
# 3. TIME AXIS AND DOPPLER PARAMETERS
# ==========================================================

sample_indices = torch.arange(
    SYMBOL_LENGTH,
    device=DEVICE,
    dtype=torch.float32
)

symbol_indices = torch.arange(
    NUM_SYMBOLS,
    device=DEVICE,
    dtype=torch.float32
)

# Absolute time of every transmitted sample, including CP.
absolute_sample_indices = (
    symbol_indices[:, None] * SYMBOL_LENGTH
    + sample_indices[None, :]
)

sample_times = absolute_sample_indices / SAMPLES_PER_SECOND

# Receiver uses the ideal channel phase at the middle of
# the useful OFDM symbol to remove common phase rotation.
midpoint_sample_indices = (
    symbol_indices * SYMBOL_LENGTH
    + CP_LENGTH
    + N / 2
)

midpoint_times = midpoint_sample_indices / SAMPLES_PER_SECOND


# ==========================================================
# 4. RUN DOPPLER SIMULATION
# ==========================================================

results = {
    speed: []
    for speed in SPEEDS_KMH
}

doppler_values = {}

for speed_kmh in SPEEDS_KMH:

    speed_mps = speed_kmh / 3.6

    max_doppler = (
        speed_mps / SPEED_OF_LIGHT
    ) * CARRIER_FREQUENCY

    doppler_values[speed_kmh] = max_doppler

    print("\n" + "-" * 60)
    print(
        f"SPEED: {speed_kmh} km/h | "
        f"MAX DOPPLER: {max_doppler:.2f} Hz"
    )
    print("-" * 60)

    for snr_db in SNR_DB:

        snr_linear = 10 ** (snr_db / 10)

        # Unit average complex noise power = noise_variance.
        noise_variance = 1.0 / snr_linear

        noise_real = torch.randn(
            NUM_SYMBOLS,
            SYMBOL_LENGTH,
            device=DEVICE
        )

        noise_imag = torch.randn(
            NUM_SYMBOLS,
            SYMBOL_LENGTH,
            device=DEVICE
        )

        noise = torch.complex(
            noise_real,
            noise_imag
        ) * math.sqrt(noise_variance / 2)

        # Time-varying single-path Doppler channel.
        phase = (
            2 * math.pi
            * max_doppler
            * sample_times
        )

        channel = torch.exp(1j * phase)

        # Received signal.
        rx_signal = tx_signal * channel + noise

        # Remove cyclic prefix.
        rx_without_cp = rx_signal[:, CP_LENGTH:]

        # Convert received signal back to frequency domain.
        received_symbols = torch.fft.fft(
            rx_without_cp,
            dim=1,
            norm="ortho"
        )

        # Ideal common phase correction at the symbol midpoint.
        midpoint_phase = (
            2 * math.pi
            * max_doppler
            * midpoint_times
        )

        phase_correction = torch.exp(-1j * midpoint_phase)

        corrected_symbols = (
            received_symbols
            * phase_correction[:, None]
        )

        # Decode QPSK.
        estimated_bits = qpsk_demodulate(corrected_symbols)

        errors = torch.sum(
            estimated_bits != bits
        ).item()

        ber = errors / bits.numel()

        results[speed_kmh].append(ber)

        print(
            f"SNR {snr_db:2d} dB | "
            f"Errors: {errors:7d} | "
            f"BER: {ber:.6e}"
        )


# ==========================================================
# 5. PLOT BER VS SNR
# ==========================================================

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

plt.figure(figsize=(10, 6))

for speed in SPEEDS_KMH:
    plt.semilogy(
        SNR_DB,
        results[speed],
        marker="o",
        label=f"{speed} km/h"
    )

plt.xlabel("SNR (dB)")
plt.ylabel("Bit Error Rate (BER)")
plt.title("OFDM Performance Under Different Doppler Speeds")
plt.grid(True, which="both", linestyle="--", alpha=0.5)
plt.legend(title="Mobile speed")
plt.tight_layout()

plt.savefig(
    output_dir / "ofdm_doppler_ber.png",
    dpi=200
)

plt.close()


# ==========================================================
# 6. PLOT NORMALIZED DOPPLER
# ==========================================================

plt.figure(figsize=(9, 5))

for speed in SPEEDS_KMH:
    normalized_doppler = (
        doppler_values[speed] / SUBCARRIER_SPACING
    )

    plt.bar(
        str(speed),
        normalized_doppler
    )

plt.xlabel("Mobile speed (km/h)")
plt.ylabel("Maximum Doppler / Subcarrier spacing")
plt.title("Normalized Doppler Frequency")
plt.grid(True, axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()

plt.savefig(
    output_dir / "ofdm_normalized_doppler.png",
    dpi=200
)

plt.close()


# ==========================================================
# 7. SUMMARY
# ==========================================================

print("\n" + "=" * 65)
print("DOPPLER SUMMARY")
print("=" * 65)

for speed in SPEEDS_KMH:

    normalized = (
        doppler_values[speed] / SUBCARRIER_SPACING
    )

    print(
        f"{speed:3d} km/h | "
        f"Doppler: {doppler_values[speed]:8.2f} Hz | "
        f"Normalized Doppler: {normalized:.6f}"
    )

print("\nEXPERIMENT COMPLETED")
print(f"Graphs saved in: {output_dir.resolve()}")
print("=" * 65)
