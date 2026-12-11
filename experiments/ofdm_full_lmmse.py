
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

CHANNEL_VARIANCE = 1.0

PILOT_INDICES = torch.tensor(
    list(range(0, N, 4)) + [N - 1],
    dtype=torch.long,
    device=DEVICE
)

ALL_INDICES = torch.arange(N, device=DEVICE)

DATA_MASK = torch.ones(
    N, dtype=torch.bool, device=DEVICE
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

    taps = torch.complex(real, imag)

    # Each tap has complex variance 1 / NUM_TAPS.
    taps = taps / (2.0 * NUM_TAPS) ** 0.5

    # Frequency response of the three-tap channel.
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

    return bits, pilot_symbols, frequency_grid


# ============================================================
# 6. BUILD CHANNEL COVARIANCE MATRICES
# ============================================================

def build_channel_covariance():

    # Frequency response:
    #
    # H[k] = sum(h[l] * exp(-j*2*pi*k*l/N))
    #
    # The taps are independent, zero-mean, and have equal
    # average power 1 / NUM_TAPS.

    k = ALL_INDICES.float().unsqueeze(1)

    l = torch.arange(
        NUM_TAPS,
        dtype=torch.float32,
        device=DEVICE
    ).unsqueeze(0)

    phase = (
        -2.0 * torch.pi * k * l / N
    )

    frequency_matrix = torch.exp(
        1j * phase
    ).to(torch.complex64)

    # R_HH = E[H H^H]
    #
    # Shape: [N, N]

    R_HH = (
        frequency_matrix
        @ frequency_matrix.conj().transpose(0, 1)
    ) / NUM_TAPS

    # Correlation between all subcarriers and pilots.
    # Shape: [N, NUM_PILOTS]

    R_HP = R_HH[:, PILOT_INDICES]

    # Correlation between pilot subcarriers.
    # Shape: [NUM_PILOTS, NUM_PILOTS]

    R_PP = R_HH[
        PILOT_INDICES[:, None],
        PILOT_INDICES[None, :]
    ]

    return R_HP, R_PP


# ============================================================
# 7. LS ESTIMATION
# ============================================================

def estimate_ls(received_pilots, pilot_symbols):

    # LS pilot estimates.
    pilot_estimates = received_pilots / pilot_symbols

    # Linear interpolation.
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
# 8. SCALAR MMSE ESTIMATION
# ============================================================

def estimate_scalar_mmse(
    received_pilots,
    pilot_symbols,
    noise_variance
):

    numerator = (
        CHANNEL_VARIANCE * torch.conj(pilot_symbols)
    )

    denominator = (
        CHANNEL_VARIANCE * pilot_symbols.abs().square()
        + noise_variance
    )

    pilot_estimates = (
        numerator / denominator
    ) * received_pilots

    # Interpolate pilot estimates across the subcarriers.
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

    denominator_positions = (
        right_positions - left_positions
    ).clamp(min=1)

    alpha = (
        ALL_INDICES - left_positions
    ).float() / denominator_positions.float()

    alpha = alpha.unsqueeze(0)

    left_values = pilot_estimates[:, left_indices]
    right_values = pilot_estimates[:, right_indices]

    return (
        left_values * (1.0 - alpha)
        + right_values * alpha
    )


# ============================================================
# 9. FULL LMMSE ESTIMATION
# ============================================================

def estimate_full_lmmse(
    received_pilots,
    pilot_symbols,
    noise_variance,
    R_HP,
    R_PP
):

    # Pilot observations:
    # Yp = Hp * Xp + Np
    #
    # Convert observations into channel observations.
    pilot_observations = (
        received_pilots / pilot_symbols
    )

    # For pilot symbols of unit magnitude:
    # Effective noise variance remains noise_variance.
    #
    # LMMSE:
    # H_hat = R_HP @ inverse(R_PP + noise_variance * I) @ Yp

    identity = torch.eye(
        NUM_PILOTS,
        dtype=torch.complex64,
        device=DEVICE
    )

    system_matrix = (
        R_PP
        + noise_variance * identity
    )

    # Solve the linear system instead of explicitly
    # calculating the inverse matrix.
    #
    # A X = B
    #
    # Shape of B: [NUM_PILOTS, NUM_SYMBOLS]

    solved = torch.linalg.solve(
        system_matrix,
        pilot_observations.transpose(0, 1)
    )

    # Shape: [N, NUM_SYMBOLS]
    estimated = R_HP @ solved

    # Return [NUM_SYMBOLS, N].
    return estimated.transpose(0, 1)


# ============================================================
# 10. AWGN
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
# 11. MMSE EQUALIZATION
# ============================================================

def mmse_equalize(received, channel, noise_variance):

    denominator = (
        channel.abs().square() + noise_variance
    )

    return (
        received * torch.conj(channel)
    ) / denominator


# ============================================================
# 12. METRICS
# ============================================================

def calculate_ber(original_bits, decoded_bits):

    errors = torch.sum(
        original_bits.reshape(-1)
        != decoded_bits.reshape(-1)
    ).item()

    return errors, errors / original_bits.numel()


def calculate_nmse(actual, estimated):

    error_power = (
        (actual - estimated).abs().square().mean()
    )

    actual_power = actual.abs().square().mean()

    return (error_power / actual_power).item()


# ============================================================
# 13. MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 75)
    print(" OFDM: PERFECT CSI vs LS vs SCALAR MMSE vs FULL LMMSE")
    print("=" * 75)

    print("Device:", DEVICE)
    print("Subcarriers:", N)
    print("OFDM symbols:", NUM_SYMBOLS)
    print("Rayleigh taps:", NUM_TAPS)
    print("Cyclic prefix:", CP_LENGTH)
    print("Pilots:", NUM_PILOTS)
    print("Data subcarriers:", NUM_DATA)

    # --------------------------------------------------------
    # Generate transmission
    # --------------------------------------------------------

    original_bits, pilot_symbols, tx_grid = create_transmission()

    tx_time = torch.fft.ifft(
        tx_grid,
        dim=1
    ) * (N ** 0.5)

    cyclic_prefix = tx_time[:, -CP_LENGTH:]

    tx_with_cp = torch.cat(
        [cyclic_prefix, tx_time],
        dim=1
    )

    print("\nTransmission generated.")
    print("Frequency grid:", tuple(tx_grid.shape))
    print("Time signal with CP:", tuple(tx_with_cp.shape))

    # --------------------------------------------------------
    # Generate channel
    # --------------------------------------------------------

    channel_taps, actual_channel = generate_rayleigh_channel()

    print("\nRayleigh channel generated.")

    print(
        "Average channel power:",
        channel_taps.abs().square().sum(dim=1).mean().item()
    )

    # --------------------------------------------------------
    # Build theoretical covariance matrices
    # --------------------------------------------------------

    R_HP, R_PP = build_channel_covariance()

    print("\nChannel covariance matrices created.")
    print("R_HP shape:", tuple(R_HP.shape))
    print("R_PP shape:", tuple(R_PP.shape))

    # Check covariance diagonal against expected channel power.
    print(
        "Average theoretical channel power:",
        R_HH_diagonal_mean()
    )

    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    perfect_ber = []
    ls_ber = []
    scalar_mmse_ber = []
    full_lmmse_ber = []

    ls_nmse = []
    scalar_mmse_nmse = []
    full_lmmse_nmse = []

    channel_plot = None

    start_time = time.perf_counter()

    # --------------------------------------------------------
    # SNR LOOP
    # --------------------------------------------------------

    for snr_db in SNR_VALUES:

        print(f"\nTesting SNR: {snr_db} dB")

        # QPSK symbol energy = 1.
        # SNR is defined here as Es/N0.
        noise_variance = 10.0 ** (-snr_db / 10.0)

        # Same transmitted signal and channel for all receivers.
        received_clean = actual_channel * tx_grid

        received = add_awgn(
            received_clean,
            noise_variance
        )

        received_pilots = received[:, PILOT_INDICES]
        received_data = received[:, DATA_INDICES]

        # ----------------------------------------------------
        # PERFECT CSI
        # ----------------------------------------------------

        perfect_data_channel = actual_channel[:, DATA_INDICES]

        perfect_output = mmse_equalize(
            received_data,
            perfect_data_channel,
            noise_variance
        )

        perfect_decoded = qpsk_demodulate(perfect_output)

        perfect_errors, perfect_value = calculate_ber(
            original_bits,
            perfect_decoded
        )

        # ----------------------------------------------------
        # LS
        # ----------------------------------------------------

        ls_channel = estimate_ls(
            received_pilots,
            pilot_symbols
        )

        ls_output = mmse_equalize(
            received_data,
            ls_channel[:, DATA_INDICES],
            noise_variance
        )

        ls_decoded = qpsk_demodulate(ls_output)

        ls_errors, ls_value = calculate_ber(
            original_bits,
            ls_decoded
        )

        # ----------------------------------------------------
        # SCALAR MMSE
        # ----------------------------------------------------

        scalar_mmse_channel = estimate_scalar_mmse(
            received_pilots,
            pilot_symbols,
            noise_variance
        )

        scalar_output = mmse_equalize(
            received_data,
            scalar_mmse_channel[:, DATA_INDICES],
            noise_variance
        )

        scalar_decoded = qpsk_demodulate(scalar_output)

        scalar_errors, scalar_value = calculate_ber(
            original_bits,
            scalar_decoded
        )

        # ----------------------------------------------------
        # FULL LMMSE
        # ----------------------------------------------------

        full_lmmse_channel = estimate_full_lmmse(
            received_pilots,
            pilot_symbols,
            noise_variance,
            R_HP,
            R_PP
        )

        full_lmmse_output = mmse_equalize(
            received_data,
            full_lmmse_channel[:, DATA_INDICES],
            noise_variance
        )

        full_lmmse_decoded = qpsk_demodulate(
            full_lmmse_output
        )

        full_errors, full_value = calculate_ber(
            original_bits,
            full_lmmse_decoded
        )

        # ----------------------------------------------------
        # NMSE
        # ----------------------------------------------------

        ls_error = calculate_nmse(
            actual_channel,
            ls_channel
        )

        scalar_error = calculate_nmse(
            actual_channel,
            scalar_mmse_channel
        )

        full_error = calculate_nmse(
            actual_channel,
            full_lmmse_channel
        )

        # ----------------------------------------------------
        # Save results
        # ----------------------------------------------------

        perfect_ber.append(perfect_value)
        ls_ber.append(ls_value)
        scalar_mmse_ber.append(scalar_value)
        full_lmmse_ber.append(full_value)

        ls_nmse.append(ls_error)
        scalar_mmse_nmse.append(scalar_error)
        full_lmmse_nmse.append(full_error)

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
            f"Scalar MMSE | Errors: {scalar_errors:7d} | "
            f"BER: {scalar_value:.6e} | NMSE: {scalar_error:.6e}"
        )

        print(
            f"Full LMMSE  | Errors: {full_errors:7d} | "
            f"BER: {full_value:.6e} | NMSE: {full_error:.6e}"
        )

        if snr_db == 12:

            channel_plot = (
                actual_channel[0].abs().detach().cpu().numpy(),
                ls_channel[0].abs().detach().cpu().numpy(),
                scalar_mmse_channel[0].abs().detach().cpu().numpy(),
                full_lmmse_channel[0].abs().detach().cpu().numpy()
            )

    # ========================================================
    # 14. BER GRAPH
    # ========================================================

    plt.figure(figsize=(11, 7))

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
        label="LS"
    )

    plt.semilogy(
        SNR_VALUES,
        scalar_mmse_ber,
        marker="^",
        label="Scalar MMSE"
    )

    plt.semilogy(
        SNR_VALUES,
        full_lmmse_ber,
        marker="D",
        label="Full LMMSE"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate")

    plt.title("OFDM Channel Estimation: BER Comparison")

    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    ber_path = os.path.join(
        OUTPUT_DIR,
        "ofdm_full_lmmse_ber.png"
    )

    plt.savefig(ber_path, dpi=300)
    plt.show()

    # ========================================================
    # 15. NMSE GRAPH
    # ========================================================

    plt.figure(figsize=(11, 7))

    plt.semilogy(
        SNR_VALUES,
        ls_nmse,
        marker="s",
        label="LS"
    )

    plt.semilogy(
        SNR_VALUES,
        scalar_mmse_nmse,
        marker="^",
        label="Scalar MMSE"
    )

    plt.semilogy(
        SNR_VALUES,
        full_lmmse_nmse,
        marker="D",
        label="Full LMMSE"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Normalized Mean Square Error")

    plt.title("Channel Estimation Accuracy: NMSE")

    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    nmse_path = os.path.join(
        OUTPUT_DIR,
        "ofdm_full_lmmse_nmse.png"
    )

    plt.savefig(nmse_path, dpi=300)
    plt.show()

    # ========================================================
    # 16. CHANNEL RESPONSE GRAPH
    # ========================================================

    if channel_plot is not None:

        actual, ls, scalar, full = channel_plot

        plt.figure(figsize=(12, 7))

        plt.plot(
            range(N),
            actual,
            label="Actual channel",
            linewidth=2
        )

        plt.plot(
            range(N),
            ls,
            linestyle="--",
            label="LS"
        )

        plt.plot(
            range(N),
            scalar,
            linestyle=":",
            label="Scalar MMSE"
        )

        plt.plot(
            range(N),
            full,
            linestyle="-.",
            label="Full LMMSE"
        )

        plt.scatter(
            PILOT_INDICES.cpu().numpy(),
            actual[PILOT_INDICES.cpu().numpy()],
            marker="x",
            label="Pilot positions"
        )

        plt.xlabel("Subcarrier Index")
        plt.ylabel("Channel Magnitude")

        plt.title("Actual vs Estimated Channel at 12 dB")

        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        channel_path = os.path.join(
            OUTPUT_DIR,
            "ofdm_full_lmmse_channel.png"
        )

        plt.savefig(channel_path, dpi=300)
        plt.show()

    # ========================================================
    # 17. FINAL SUMMARY
    # ========================================================

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 75)
    print(" FULL LMMSE EXPERIMENT COMPLETED")
    print("=" * 75)

    print(
        "\nSNR | Perfect BER | LS BER | Scalar MMSE BER | Full LMMSE BER"
    )

    for i, snr in enumerate(SNR_VALUES):

        print(
            f"{snr:2d} dB | "
            f"{perfect_ber[i]:.5e} | "
            f"{ls_ber[i]:.5e} | "
            f"{scalar_mmse_ber[i]:.5e} | "
            f"{full_lmmse_ber[i]:.5e}"
        )

    print("\nNMSE comparison:")

    print("SNR | LS NMSE | Scalar MMSE NMSE | Full LMMSE NMSE")

    for i, snr in enumerate(SNR_VALUES):

        print(
            f"{snr:2d} dB | "
            f"{ls_nmse[i]:.5e} | "
            f"{scalar_mmse_nmse[i]:.5e} | "
            f"{full_lmmse_nmse[i]:.5e}"
        )

    print("\nGraphs saved:")
    print(ber_path)
    print(nmse_path)

    if channel_plot is not None:
        print(channel_path)

    print(f"\nExecution time: {elapsed:.2f} seconds")
    print("Device:", DEVICE)

    print("\nExperiment completed successfully!")


# ============================================================
# 18. HELPER: THEORETICAL CHANNEL POWER
# ============================================================

def R_HH_diagonal_mean():

    return CHANNEL_VARIANCE


# ============================================================
# 19. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
