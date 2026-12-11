
import os
import time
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

# Expected channel power per subcarrier.
# Our normalized Rayleigh channel has E[|H|^2] = 1.
CHANNEL_VARIANCE = 1.0

PILOT_INDICES = torch.tensor(
    list(range(0, N, 4)) + [N - 1],
    dtype=torch.long,
    device=DEVICE
)

ALL_INDICES = torch.arange(N, device=DEVICE)

DATA_MASK = torch.ones(N, dtype=torch.bool, device=DEVICE)
DATA_MASK[PILOT_INDICES] = False

DATA_INDICES = ALL_INDICES[DATA_MASK]

NUM_PILOTS = len(PILOT_INDICES)
NUM_DATA = len(DATA_INDICES)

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

    return torch.complex(real, imag) / (2.0 ** 0.5)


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
# 4. RAYLEIGH CHANNEL GENERATION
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

    taps = torch.complex(real, imag)

    # Normalize total average channel power to approximately 1.
    taps = taps / (2.0 * NUM_TAPS) ** 0.5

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

    bits = torch.randint(
        0,
        2,
        (NUM_SYMBOLS, NUM_DATA, 2),
        device=DEVICE
    )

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
# 6. CHANNEL ESTIMATION: LS
# ============================================================

def estimate_channel_ls(received_pilots, pilot_symbols):

    # LS = Yp / Xp
    return received_pilots / pilot_symbols


# ============================================================
# 7. CHANNEL ESTIMATION: SCALAR MMSE
# ============================================================

def estimate_channel_mmse(
    received_pilots,
    pilot_symbols,
    noise_variance
):

    # Scalar MMSE estimator:
    #
    # H_MMSE = (sigma_H^2 * conj(Xp))
    #          -------------------------------- * Yp
    #          (sigma_H^2 * |Xp|^2 + sigma_N^2)
    #
    numerator = (
        CHANNEL_VARIANCE * torch.conj(pilot_symbols)
    )

    denominator = (
        CHANNEL_VARIANCE * pilot_symbols.abs().square()
        + noise_variance
    )

    mmse_estimate = (
        numerator / denominator
    ) * received_pilots

    return mmse_estimate


# ============================================================
# 8. LINEAR INTERPOLATION
# ============================================================

def interpolate_channel(pilot_estimates):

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

    return estimated_channel


# ============================================================
# 9. MMSE EQUALIZATION
# ============================================================

def mmse_equalize(received, channel, noise_variance):

    denominator = (
        channel.abs().square() + noise_variance
    )

    return (
        received * torch.conj(channel)
    ) / denominator


# ============================================================
# 10. ADD AWGN
# ============================================================

def add_awgn(signal, noise_variance):

    real = torch.randn(
        signal.shape,
        device=DEVICE
    )

    imag = torch.randn(
        signal.shape,
        device=DEVICE
    )

    noise = torch.complex(real, imag)

    noise = noise * (noise_variance / 2.0) ** 0.5

    return signal + noise


# ============================================================
# 11. BER AND NMSE
# ============================================================

def calculate_ber(original_bits, decoded_bits):

    errors = torch.sum(
        original_bits.reshape(-1) != decoded_bits.reshape(-1)
    ).item()

    total_bits = original_bits.numel()

    return errors, errors / total_bits


def calculate_nmse(actual, estimated):

    error_power = (
        (actual - estimated).abs().square().mean()
    )

    actual_power = actual.abs().square().mean()

    return (error_power / actual_power).item()


# ============================================================
# 12. MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 70)
    print(" OFDM CHANNEL ESTIMATION: PERFECT CSI vs LS vs MMSE")
    print("=" * 70)

    print("Device:", DEVICE)
    print("Subcarriers:", N)
    print("OFDM symbols:", NUM_SYMBOLS)
    print("Rayleigh taps:", NUM_TAPS)
    print("Cyclic prefix:", CP_LENGTH)
    print("Pilot subcarriers:", NUM_PILOTS)
    print("Data subcarriers:", NUM_DATA)

    # --------------------------------------------------------
    # Create transmission
    # --------------------------------------------------------

    original_bits, data_symbols, pilot_symbols, tx_grid = (
        create_transmission()
    )

    # Build OFDM time-domain waveform and cyclic prefix.
    tx_time = torch.fft.ifft(
        tx_grid,
        dim=1
    ) * (N ** 0.5)

    cyclic_prefix = tx_time[:, -CP_LENGTH:]

    tx_with_cp = torch.cat(
        [cyclic_prefix, tx_time],
        dim=1
    )

    print("\nTransmission created.")
    print("Frequency grid:", tuple(tx_grid.shape))
    print("Time-domain signal:", tuple(tx_with_cp.shape))

    # --------------------------------------------------------
    # Generate one channel realization per OFDM symbol
    # --------------------------------------------------------

    channel_taps, actual_channel = generate_rayleigh_channel()

    average_channel_power = (
        channel_taps.abs().square().sum(dim=1).mean().item()
    )

    print("\nRayleigh channel generated.")
    print("Average channel power:", average_channel_power)

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    perfect_ber = []
    ls_ber = []
    mmse_ber = []

    ls_nmse = []
    mmse_nmse = []

    actual_plot = None
    ls_plot = None
    mmse_plot = None

    experiment_start = time.perf_counter()

    # --------------------------------------------------------
    # SNR LOOP
    # --------------------------------------------------------

    for snr_db in SNR_VALUES:

        print(f"\nTesting SNR: {snr_db} dB")

        # QPSK symbol energy = 1.
        # This experiment defines SNR as Es/N0.
        noise_variance = 10.0 ** (-snr_db / 10.0)

        # Received frequency-domain signal:
        # Y = H * X + N
        received_clean = actual_channel * tx_grid

        received = add_awgn(
            received_clean,
            noise_variance
        )

        # ----------------------------------------------------
        # Extract received pilot signals
        # ----------------------------------------------------

        received_pilots = received[:, PILOT_INDICES]

        # ----------------------------------------------------
        # LS ESTIMATION
        # ----------------------------------------------------

        ls_pilot_estimates = estimate_channel_ls(
            received_pilots,
            pilot_symbols
        )

        ls_channel = interpolate_channel(
            ls_pilot_estimates
        )

        # ----------------------------------------------------
        # MMSE ESTIMATION
        # ----------------------------------------------------

        mmse_pilot_estimates = estimate_channel_mmse(
            received_pilots,
            pilot_symbols,
            noise_variance
        )

        mmse_channel = interpolate_channel(
            mmse_pilot_estimates
        )

        # ----------------------------------------------------
        # Calculate estimation NMSE
        # ----------------------------------------------------

        ls_error = calculate_nmse(
            actual_channel,
            ls_channel
        )

        mmse_error = calculate_nmse(
            actual_channel,
            mmse_channel
        )

        # ----------------------------------------------------
        # Extract data subcarriers
        # ----------------------------------------------------

        received_data = received[:, DATA_INDICES]

        perfect_channel_data = actual_channel[:, DATA_INDICES]
        ls_channel_data = ls_channel[:, DATA_INDICES]
        mmse_channel_data = mmse_channel[:, DATA_INDICES]

        # ----------------------------------------------------
        # RECEIVER A: PERFECT CSI
        # ----------------------------------------------------

        perfect_output = mmse_equalize(
            received_data,
            perfect_channel_data,
            noise_variance
        )

        perfect_decoded = qpsk_demodulate(
            perfect_output
        )

        perfect_errors, perfect_value = calculate_ber(
            original_bits,
            perfect_decoded
        )

        # ----------------------------------------------------
        # RECEIVER B: LS
        # ----------------------------------------------------

        ls_output = mmse_equalize(
            received_data,
            ls_channel_data,
            noise_variance
        )

        ls_decoded = qpsk_demodulate(ls_output)

        ls_errors, ls_value = calculate_ber(
            original_bits,
            ls_decoded
        )

        # ----------------------------------------------------
        # RECEIVER C: MMSE
        # ----------------------------------------------------

        mmse_output = mmse_equalize(
            received_data,
            mmse_channel_data,
            noise_variance
        )

        mmse_decoded = qpsk_demodulate(mmse_output)

        mmse_errors, mmse_value = calculate_ber(
            original_bits,
            mmse_decoded
        )

        # ----------------------------------------------------
        # Store results
        # ----------------------------------------------------

        perfect_ber.append(perfect_value)
        ls_ber.append(ls_value)
        mmse_ber.append(mmse_value)

        ls_nmse.append(ls_error)
        mmse_nmse.append(mmse_error)

        # ----------------------------------------------------
        # Print results
        # ----------------------------------------------------

        print(
            f"Perfect CSI | Errors: {perfect_errors:7d} | "
            f"BER: {perfect_value:.6e}"
        )

        print(
            f"LS          | Errors: {ls_errors:7d} | "
            f"BER: {ls_value:.6e} | NMSE: {ls_error:.6e}"
        )

        print(
            f"MMSE        | Errors: {mmse_errors:7d} | "
            f"BER: {mmse_value:.6e} | NMSE: {mmse_error:.6e}"
        )

        if snr_db == 12:

            actual_plot = (
                actual_channel[0].abs().detach().cpu().numpy()
            )

            ls_plot = (
                ls_channel[0].abs().detach().cpu().numpy()
            )

            mmse_plot = (
                mmse_channel[0].abs().detach().cpu().numpy()
            )

    # ========================================================
    # 13. BER COMPARISON GRAPH
    # ========================================================

    plt.figure(figsize=(10, 6))

    plt.semilogy(
        SNR_VALUES,
        perfect_ber,
        marker="o",
        label="Perfect CSI"
    )

    plt.semilogy(
        SNR_VALUES,
        ls_ber,
        marker="s",
        label="LS Estimation"
    )

    plt.semilogy(
        SNR_VALUES,
        mmse_ber,
        marker="^",
        label="Scalar MMSE Estimation"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate")

    plt.title("OFDM: Perfect CSI vs LS vs MMSE")

    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    ber_path = os.path.join(
        OUTPUT_DIR,
        "ofdm_ls_vs_mmse_ber.png"
    )

    plt.savefig(ber_path, dpi=300)
    plt.show()

    # ========================================================
    # 14. CHANNEL ESTIMATION COMPARISON
    # ========================================================

    if actual_plot is not None:

        plt.figure(figsize=(11, 6))

        plt.plot(
            range(N),
            actual_plot,
            label="Actual channel",
            linewidth=2
        )

        plt.plot(
            range(N),
            ls_plot,
            linestyle="--",
            label="LS estimate"
        )

        plt.plot(
            range(N),
            mmse_plot,
            linestyle=":",
            label="MMSE estimate"
        )

        plt.scatter(
            PILOT_INDICES.cpu().numpy(),
            actual_plot[PILOT_INDICES.cpu().numpy()],
            marker="x",
            label="Pilot positions"
        )

        plt.xlabel("Subcarrier Index")
        plt.ylabel("Channel Magnitude")

        plt.title("Channel Estimation Comparison at 12 dB")

        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        channel_path = os.path.join(
            OUTPUT_DIR,
            "ofdm_ls_vs_mmse_channel.png"
        )

        plt.savefig(channel_path, dpi=300)
        plt.show()

    # ========================================================
    # 15. NMSE COMPARISON
    # ========================================================

    plt.figure(figsize=(10, 6))

    plt.semilogy(
        SNR_VALUES,
        ls_nmse,
        marker="s",
        label="LS NMSE"
    )

    plt.semilogy(
        SNR_VALUES,
        mmse_nmse,
        marker="^",
        label="MMSE NMSE"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Normalized Mean Square Error")

    plt.title("LS vs MMSE Channel Estimation Accuracy")

    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    nmse_path = os.path.join(
        OUTPUT_DIR,
        "ofdm_ls_vs_mmse_nmse.png"
    )

    plt.savefig(nmse_path, dpi=300)
    plt.show()

    # ========================================================
    # 16. FINAL SUMMARY
    # ========================================================

    elapsed = time.perf_counter() - experiment_start

    print("\n" + "=" * 70)
    print(" MMSE CHANNEL ESTIMATION EXPERIMENT COMPLETED")
    print("=" * 70)

    print(
        "\nSNR | Perfect BER | LS BER | MMSE BER | "
        "LS NMSE | MMSE NMSE"
    )

    for i, snr in enumerate(SNR_VALUES):

        print(
            f"{snr:2d} dB | "
            f"{perfect_ber[i]:.5e} | "
            f"{ls_ber[i]:.5e} | "
            f"{mmse_ber[i]:.5e} | "
            f"{ls_nmse[i]:.5e} | "
            f"{mmse_nmse[i]:.5e}"
        )

    print("\nGraphs saved:")
    print(ber_path)
    print(channel_path)
    print(nmse_path)

    print(f"\nExperiment time: {elapsed:.2f} seconds")
    print("Device:", DEVICE)

    print("\nExperiment completed successfully!")


# ============================================================
# 17. RUN
# ============================================================

if __name__ == "__main__":
    main()
