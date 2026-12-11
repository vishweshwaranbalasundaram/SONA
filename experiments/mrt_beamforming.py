
import os
import time
import torch
import matplotlib.pyplot as plt

# ============================================================
# EXPERIMENT 7: MAXIMUM RATIO TRANSMISSION (MRT)
# SISO vs 2-antenna MRT vs 4-antenna MRT
# ============================================================

torch.manual_seed(42)

DEVICE = (
    f"cuda:{torch.cuda.current_device()}"
    if torch.cuda.is_available()
    else "cpu"
)

SNR_DB = [0, 4, 8, 12, 16, 20, 24]

ANTENNA_CONFIGS = [1, 2, 4]

NUM_BLOCKS = 100000
CHUNK_SIZE = 10000

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print(" MAXIMUM RATIO TRANSMISSION (MRT) BEAMFORMING")
print("=" * 70)
print("Device:", DEVICE)
print("Modulation: QPSK")
print("Channel: Rayleigh fading")
print("Transmit power: Fixed total power")
print("Receiver: Perfect effective-channel knowledge")
print("Blocks per configuration:", NUM_BLOCKS)


# ------------------------------------------------------------
# QPSK modulation and demodulation
# ------------------------------------------------------------

def qpsk_modulate(bits):
    bits = bits.reshape(-1, 2).float()

    real = 1.0 - 2.0 * bits[:, 0]
    imag = 1.0 - 2.0 * bits[:, 1]

    return torch.complex(real, imag) / (2.0 ** 0.5)


def qpsk_demodulate(symbols):
    real_bits = (symbols.real < 0).to(torch.int64)
    imag_bits = (symbols.imag < 0).to(torch.int64)

    return torch.stack(
        [real_bits, imag_bits], dim=-1
    ).reshape(-1)


# ------------------------------------------------------------
# Generate Rayleigh channel
# ------------------------------------------------------------

def generate_channel(batch_size, antennas):
    """
    Each channel coefficient is CN(0, 1).

    The total transmitted power remains fixed,
    regardless of the number of antennas.
    """

    real = torch.randn(
        batch_size, antennas, device=DEVICE
    )

    imag = torch.randn(
        batch_size, antennas, device=DEVICE
    )

    return torch.complex(real, imag) / (2.0 ** 0.5)


# ------------------------------------------------------------
# MRT beamforming
# ------------------------------------------------------------

def mrt_beamformer(channel):
    """
    w = conjugate(h) / ||h||

    channel shape: [batch, antennas]
    beamformer shape: [batch, antennas]
    """

    channel_norm = torch.linalg.vector_norm(
        channel, dim=1, keepdim=True
    )

    return channel.conj() / channel_norm


# ------------------------------------------------------------
# Run one beamforming experiment
# ------------------------------------------------------------

def simulate_mrt(antennas, snr_db):

    total_errors = 0
    total_bits = 0
    total_effective_gain = 0.0

    snr_linear = 10.0 ** (snr_db / 10.0)

    # QPSK symbol energy = 1.
    # Complex noise variance = N0 = 1/SNR.
    noise_variance = 1.0 / snr_linear
    noise_std = (noise_variance / 2.0) ** 0.5

    completed = 0

    while completed < NUM_BLOCKS:

        batch_size = min(
            CHUNK_SIZE,
            NUM_BLOCKS - completed
        )

        # One QPSK symbol per channel use.
        tx_bits = torch.randint(
            0, 2,
            (batch_size, 2),
            device=DEVICE
        )

        tx_symbols = qpsk_modulate(tx_bits)

        # Generate channel from all transmit antennas.
        channel = generate_channel(
            batch_size, antennas
        )

        # Calculate MRT weights.
        weights = mrt_beamformer(channel)

        # Effective channel after beamforming:
        # h * w = sum(h_i * w_i)
        effective_channel = torch.sum(
            channel * weights, dim=1
        )

        # Each antenna transmits its weighted portion.
        # Total transmit symbol energy stays equal to 1.
        transmitted_signal = (
            weights * tx_symbols.unsqueeze(1)
        )

        # Combine antenna signals at the receiver.
        received_without_noise = torch.sum(
            channel * transmitted_signal, dim=1
        )

        # Add complex AWGN.
        noise_real = torch.randn(
            batch_size, device=DEVICE
        )

        noise_imag = torch.randn(
            batch_size, device=DEVICE
        )

        noise = torch.complex(
            noise_real, noise_imag
        ) * noise_std

        received_signal = received_without_noise + noise

        # Receiver knows the effective channel.
        estimated_symbols = (
            received_signal / effective_channel
        )

        # Decode QPSK.
        received_bits = qpsk_demodulate(
            estimated_symbols
        )

        total_errors += (
            received_bits != tx_bits.reshape(-1)
        ).sum().item()

        total_bits += tx_bits.numel()

        total_effective_gain += (
            effective_channel.abs().square().sum().item()
        )

        completed += batch_size

    ber = total_errors / total_bits

    average_gain = total_effective_gain / NUM_BLOCKS

    return ber, total_errors, total_bits, average_gain


# ------------------------------------------------------------
# Main experiment
# ------------------------------------------------------------

results = {}

start_time = time.time()

for antennas in ANTENNA_CONFIGS:

    label = (
        "SISO"
        if antennas == 1
        else f"{antennas}-antenna MRT"
    )

    results[antennas] = {
        "BER": [],
        "GAIN": []
    }

    print("\n" + "=" * 65)
    print("CONFIGURATION:", label)
    print("=" * 65)

    for snr in SNR_DB:

        ber, errors, total_bits, gain = simulate_mrt(
            antennas, snr
        )

        results[antennas]["BER"].append(ber)
        results[antennas]["GAIN"].append(gain)

        print(
            f"SNR {snr:2d} dB | "
            f"BER: {ber:.6e} | "
            f"Errors: {errors:7d} | "
            f"Average effective gain: {gain:.4f}"
        )


# ------------------------------------------------------------
# Plot 1: BER comparison
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

for antennas in ANTENNA_CONFIGS:

    label = (
        "SISO"
        if antennas == 1
        else f"{antennas}-antenna MRT"
    )

    plt.semilogy(
        SNR_DB,
        results[antennas]["BER"],
        marker="o",
        label=label
    )

plt.xlabel("SNR (dB)")
plt.ylabel("Bit Error Rate (BER)")
plt.title("SISO vs MRT Beamforming")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/mrt_ber_comparison.png",
    dpi=200
)
plt.close()


# ------------------------------------------------------------
# Plot 2: Effective channel gain
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

for antennas in ANTENNA_CONFIGS:

    label = (
        "SISO"
        if antennas == 1
        else f"{antennas}-antenna MRT"
    )

    plt.plot(
        SNR_DB,
        results[antennas]["GAIN"],
        marker="o",
        label=label
    )

plt.xlabel("SNR (dB)")
plt.ylabel("Average Effective Channel Power Gain")
plt.title("MRT Beamforming Gain")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/mrt_effective_gain.png",
    dpi=200
)
plt.close()


# ------------------------------------------------------------
# Final summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print(" MRT BEAMFORMING EXPERIMENT COMPLETED")
print("=" * 70)

print("\nBER SUMMARY")
print("SNR | SISO | 2-Antenna MRT | 4-Antenna MRT")

for i, snr in enumerate(SNR_DB):

    print(
        f"{snr:2d} dB | "
        f"{results[1]['BER'][i]:.6e} | "
        f"{results[2]['BER'][i]:.6e} | "
        f"{results[4]['BER'][i]:.6e}"
    )

print("\nAverage effective channel power:")
for antennas in ANTENNA_CONFIGS:
    print(
        f"{antennas} antenna(s): "
        f"{results[antennas]['GAIN'][0]:.4f}"
    )

print("\nGraphs saved:")
print("outputs/mrt_ber_comparison.png")
print("outputs/mrt_effective_gain.png")

print(f"\nExecution time: {time.time() - start_time:.2f} seconds")
print("Device:", DEVICE)
