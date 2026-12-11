
import os
import torch
import matplotlib.pyplot as plt

# ============================================================
# 1. CONFIGURATION
# ============================================================

DEVICE = (
    f"cuda:{torch.cuda.current_device()}"
    if torch.cuda.is_available()
    else "cpu"
)

N = 64
NUM_SYMBOLS = 4000
NUM_TAPS = 3
CP_LENGTH = 8

SNR_VALUES = [0, 4, 8, 12, 16, 20, 24]

# One pilot every four subcarriers, plus the final subcarrier.
PILOT_INDICES = torch.tensor(
    list(range(0, N, 4)) + [N - 1],
    dtype=torch.long,
    device=DEVICE
)

ALL_INDICES = torch.arange(N, device=DEVICE)

DATA_MASK = torch.ones(
    N,
    dtype=torch.bool,
    device=DEVICE
)

DATA_MASK[PILOT_INDICES] = False
DATA_INDICES = ALL_INDICES[DATA_MASK]

NUM_PILOTS = PILOT_INDICES.numel()
NUM_DATA = DATA_INDICES.numel()

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# ============================================================
# 2. QPSK MODULATION
# ============================================================

def qpsk_modulate(bits):

    bits = bits.reshape(-1, 2).float()

    real = 1.0 - 2.0 * bits[:, 0]
    imag = 1.0 - 2.0 * bits[:, 1]

    symbols = torch.complex(real, imag) / (2.0 ** 0.5)

    return symbols


# ============================================================
# 3. QPSK DEMODULATION
# ============================================================

def qpsk_demodulate(symbols):

    real_bits = (symbols.real < 0).int()
    imag_bits = (symbols.imag < 0).int()

    return torch.stack(
        [real_bits, imag_bits],
        dim=-1
    ).reshape(-1)


# ============================================================
# 4. GENERATE RAYLEIGH CHANNEL
# ============================================================

def generate_rayleigh_channel():

    real = torch.randn(
        NUM_SYMBOLS,
        NUM_TAPS,
        device=DEVICE
    )

    imag = torch.randn(
        NUM_SYMBOLS,
        NUM_TAPS,
        device=DEVICE
    )

    # Independent complex Gaussian taps.
    taps = torch.complex(real, imag)

    # Normalize average total channel power to 1.
    taps = taps / (2.0 * NUM_TAPS) ** 0.5

    # Frequency response for each OFDM symbol.
    channel_frequency = torch.fft.fft(
        taps,
        n=N,
        dim=1
    )

    return taps, channel_frequency


# ============================================================
# 5. CREATE OFDM TRANSMISSION
# ============================================================

def create_transmission():

    # Generate bits for DATA subcarriers only.
    bits = torch.randint(
        0,
        2,
        (NUM_SYMBOLS, NUM_DATA, 2),
        device=DEVICE
    )

    # QPSK modulation.
    # IMPORTANT: Restore the 2D OFDM grid shape.
    data_symbols = qpsk_modulate(bits).reshape(
        NUM_SYMBOLS,
        NUM_DATA
    )

    # Known pilot symbols.
    pilot_symbols = torch.ones(
        NUM_SYMBOLS,
        NUM_PILOTS,
        dtype=torch.complex64,
        device=DEVICE
    )

    # Complete frequency-domain grid.
    frequency_grid = torch.zeros(
        NUM_SYMBOLS,
        N,
        dtype=torch.complex64,
        device=DEVICE
    )

    frequency_grid[:, DATA_INDICES] = data_symbols
    frequency_grid[:, PILOT_INDICES] = pilot_symbols

    return bits, data_symbols, pilot_symbols, frequency_grid


# ============================================================
# 6. LS CHANNEL ESTIMATION + INTERPOLATION
# ============================================================

def estimate_channel_ls(received, pilot_symbols):

    # Extract received pilot subcarriers.
    received_pilots = received[:, PILOT_INDICES]

    # LS estimate:
    # H_est = Y_pilot / X_pilot
    pilot_estimates = received_pilots / pilot_symbols

    # Linear interpolation between pilot positions.
    left_indices = (
        torch.bucketize(
            ALL_INDICES,
            PILOT_INDICES,
            right=True
        ) - 1
    ).clamp(0, NUM_PILOTS - 1)

    right_indices = (
        left_indices + 1
    ).clamp(max=NUM_PILOTS - 1)

    left_positions = PILOT_INDICES[left_indices]
    right_positions = PILOT_INDICES[right_indices]

    denominator = (
        right_positions - left_positions
    ).clamp(min=1)

    alpha = (
        ALL_INDICES - left_positions
    ).float() / denominator.float()

    alpha = alpha.unsqueeze(0)

    left_values = pilot_estimates[:, left_indices]
    right_values = pilot_estimates[:, right_indices]

    estimated_channel = (
        left_values * (1.0 - alpha)
        + right_values * alpha
    )

    return estimated_channel, pilot_estimates


# ============================================================
# 7. MMSE EQUALIZATION
# ============================================================

def mmse_equalize(received, channel, noise_variance):

    denominator = (
        channel.abs().square() + noise_variance
    )

    equalized = (
        received * torch.conj(channel)
    ) / denominator

    return equalized


# ============================================================
# 8. BER CALCULATION
# ============================================================

def calculate_ber(original_bits, decoded_bits):

    errors = torch.sum(
        original_bits != decoded_bits
    ).item()

    total_bits = original_bits.numel()

    ber = errors / total_bits

    return errors, ber


# ============================================================
# 9. CHANNEL NMSE
# ============================================================

def calculate_nmse(actual, estimated):

    error_power = (
        (actual - estimated).abs().square().mean()
    )

    actual_power = actual.abs().square().mean()

    return (error_power / actual_power).item()


# ============================================================
# 10. ADD AWGN
# ============================================================

def add_awgn(signal, noise_variance):

    noise_real = torch.randn(
        signal.shape,
        device=DEVICE
    )

    noise_imag = torch.randn(
        signal.shape,
        device=DEVICE
    )

    noise = torch.complex(
        noise_real,
        noise_imag
    )

    noise = noise * (noise_variance / 2.0) ** 0.5

    return signal + noise


# ============================================================
# 11. MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 65)
    print(" OFDM CHANNEL ESTIMATION: LS + LINEAR INTERPOLATION")
    print("=" * 65)

    print("Device:", DEVICE)
    print("Subcarriers:", N)
    print("OFDM symbols:", NUM_SYMBOLS)
    print("Rayleigh channel taps:", NUM_TAPS)
    print("Cyclic prefix:", CP_LENGTH)
    print("Pilot subcarriers:", NUM_PILOTS)
    print("Data subcarriers:", NUM_DATA)

    # --------------------------------------------------------
    # Generate data and pilot symbols.
    # --------------------------------------------------------

    original_bits, data_symbols, pilot_symbols, tx_grid = (
        create_transmission()
    )

    # IFFT: frequency domain to time domain.
    tx_time = torch.fft.ifft(
        tx_grid,
        dim=1
    ) * (N ** 0.5)

    # Add cyclic prefix.
    cyclic_prefix = tx_time[:, -CP_LENGTH:]

    tx_with_cp = torch.cat(
        [cyclic_prefix, tx_time],
        dim=1
    )

    print("\nTransmission generated successfully.")
    print("Frequency grid:", tuple(tx_grid.shape))
    print("Time signal:", tuple(tx_with_cp.shape))

    # --------------------------------------------------------
    # Generate Rayleigh channel.
    # --------------------------------------------------------

    channel_taps, actual_channel = generate_rayleigh_channel()

    average_channel_power = (
        channel_taps.abs().square().sum(dim=1).mean().item()
    )

    print("\nRayleigh channel generated.")
    print("Average channel power:", average_channel_power)

    # --------------------------------------------------------
    # Result storage.
    # --------------------------------------------------------

    perfect_ber = []
    estimated_ber = []
    channel_nmse = []

    actual_channel_plot = None
    estimated_channel_plot = None

    # --------------------------------------------------------
    # SNR loop.
    # --------------------------------------------------------

    for snr_db in SNR_VALUES:

        print(f"\nTesting SNR: {snr_db} dB")

        # QPSK symbol energy is 1.
        # Noise variance is defined per complex sample.
        noise_variance = 10.0 ** (-snr_db / 10.0)

        # Frequency-domain channel model:
        # Y = H * X + N
        received_clean = actual_channel * tx_grid

        received = add_awgn(
            received_clean,
            noise_variance
        )

        # ----------------------------------------------------
        # LS ESTIMATION
        # ----------------------------------------------------

        estimated_channel, pilot_estimates = estimate_channel_ls(
            received,
            pilot_symbols
        )

        nmse = calculate_nmse(
            actual_channel,
            estimated_channel
        )

        # ----------------------------------------------------
        # Extract DATA subcarriers.
        # ----------------------------------------------------

        received_data = received[:, DATA_INDICES]

        actual_data_channel = actual_channel[:, DATA_INDICES]

        estimated_data_channel = estimated_channel[:, DATA_INDICES]

        # ----------------------------------------------------
        # RECEIVER A: PERFECT CSI
        # ----------------------------------------------------

        perfect_equalized = mmse_equalize(
            received_data,
            actual_data_channel,
            noise_variance
        )

        perfect_decoded = qpsk_demodulate(
            perfect_equalized
        )

        perfect_errors, perfect_value = calculate_ber(
            original_bits.reshape(-1),
            perfect_decoded
        )

        # ----------------------------------------------------
        # RECEIVER B: ESTIMATED CSI
        # ----------------------------------------------------

        estimated_equalized = mmse_equalize(
            received_data,
            estimated_data_channel,
            noise_variance
        )

        estimated_decoded = qpsk_demodulate(
            estimated_equalized
        )

        estimated_errors, estimated_value = calculate_ber(
            original_bits.reshape(-1),
            estimated_decoded
        )

        # ----------------------------------------------------
        # Save metrics.
        # ----------------------------------------------------

        perfect_ber.append(perfect_value)
        estimated_ber.append(estimated_value)
        channel_nmse.append(nmse)

        print(
            f"Perfect CSI   | Errors: {perfect_errors:7d} | "
            f"BER: {perfect_value:.6e}"
        )

        print(
            f"Estimated CSI | Errors: {estimated_errors:7d} | "
            f"BER: {estimated_value:.6e}"
        )

        print(f"Channel NMSE: {nmse:.6e}")

        # Save channel response for visualization at 12 dB.
        if snr_db == 12:

            actual_channel_plot = (
                actual_channel[0].abs().detach().cpu().numpy()
            )

            estimated_channel_plot = (
                estimated_channel[0].abs().detach().cpu().numpy()
            )

    # ========================================================
    # 12. BER COMPARISON GRAPH
    # ========================================================

    ber_path = os.path.join(
        OUTPUT_DIR,
        "ofdm_channel_estimation_ber.png"
    )

    plt.figure(figsize=(10, 6))

    plt.semilogy(
        SNR_VALUES,
        perfect_ber,
        marker="o",
        linewidth=2,
        label="Perfect CSI"
    )

    plt.semilogy(
        SNR_VALUES,
        estimated_ber,
        marker="s",
        linewidth=2,
        label="LS Estimated CSI"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate (BER)")

    plt.title("OFDM: Perfect CSI vs Estimated CSI")

    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    plt.savefig(ber_path, dpi=300)
    plt.show()

    # ========================================================
    # 13. CHANNEL ESTIMATION GRAPH
    # ========================================================

    channel_path = os.path.join(
        OUTPUT_DIR,
        "ofdm_channel_estimation_comparison.png"
    )

    if actual_channel_plot is not None:

        plt.figure(figsize=(11, 6))

        plt.plot(
            range(N),
            actual_channel_plot,
            marker=".",
            label="Actual channel"
        )

        plt.plot(
            range(N),
            estimated_channel_plot,
            linestyle="--",
            label="LS estimated channel"
        )

        plt.scatter(
            PILOT_INDICES.cpu().numpy(),
            estimated_channel_plot[
                PILOT_INDICES.cpu().numpy()
            ],
            marker="x",
            s=65,
            label="Pilot positions"
        )

        plt.xlabel("Subcarrier Index")
        plt.ylabel("Channel Magnitude")

        plt.title("Actual vs Estimated Channel at 12 dB")

        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        plt.savefig(channel_path, dpi=300)
        plt.show()

    # ========================================================
    # 14. NMSE GRAPH
    # ========================================================

    nmse_path = os.path.join(
        OUTPUT_DIR,
        "ofdm_channel_estimation_nmse.png"
    )

    plt.figure(figsize=(10, 6))

    plt.semilogy(
        SNR_VALUES,
        channel_nmse,
        marker="o",
        linewidth=2
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Channel NMSE")

    plt.title("LS Channel Estimation Accuracy")

    plt.grid(True, which="both")
    plt.tight_layout()

    plt.savefig(nmse_path, dpi=300)
    plt.show()

    # ========================================================
    # 15. FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print(" CHANNEL ESTIMATION EXPERIMENT COMPLETED")
    print("=" * 65)

    print("\nSNR | Perfect BER | Estimated BER | Channel NMSE")

    for i, snr in enumerate(SNR_VALUES):

        print(
            f"{snr:2d} dB | "
            f"{perfect_ber[i]:.6e} | "
            f"{estimated_ber[i]:.6e} | "
            f"{channel_nmse[i]:.6e}"
        )

    print("\nGraphs saved:")

    print(ber_path)
    print(channel_path)
    print(nmse_path)

    print("\nExperiment completed successfully!")


# ============================================================
# 16. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
