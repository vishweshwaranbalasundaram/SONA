
import torch
import matplotlib.pyplot as plt
import os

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
CP_LENGTH = 8
NUM_TAPS = 3

SNR_VALUES = [0, 4, 8, 12, 16, 20, 24]

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# ============================================================
# 2. QPSK MODULATION
# ============================================================

def qpsk_modulate(bits):

    pairs = bits.reshape(-1, 2).float()

    real = 1.0 - 2.0 * pairs[:, 0]
    imag = 1.0 - 2.0 * pairs[:, 1]

    return torch.complex(real, imag) / (2 ** 0.5)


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

    # Independent complex Gaussian channel taps.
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

    # Normalize average channel power to 1.
    taps = taps / (2 * NUM_TAPS) ** 0.5

    # Frequency response of each OFDM symbol.
    channel_frequency = torch.fft.fft(
        taps,
        n=N,
        dim=1
    )

    return taps, channel_frequency


# ============================================================
# 5. GENERATE OFDM TRANSMISSION
# ============================================================

def create_ofdm_signal(bits):

    qpsk_symbols = qpsk_modulate(bits)

    frequency_symbols = qpsk_symbols.reshape(
        NUM_SYMBOLS,
        N
    )

    # IFFT: frequency domain to time domain.
    time_symbols = torch.fft.ifft(
        frequency_symbols,
        dim=1
    ) * (N ** 0.5)

    # Add cyclic prefix.
    cyclic_prefix = time_symbols[:, -CP_LENGTH:]

    tx_with_cp = torch.cat(
        [cyclic_prefix, time_symbols],
        dim=1
    )

    return frequency_symbols, tx_with_cp


# ============================================================
# 6. RAYLEIGH CHANNEL + AWGN
# ============================================================

def apply_channel(frequency_symbols, channel_frequency, snr_db):

    # Perfect-CP frequency-domain channel model:
    # Y[k] = H[k] * X[k] + N[k]

    faded_signal = channel_frequency * frequency_symbols

    # Average channel tap power is normalized to 1.
    # QPSK symbol energy is 1.
    # Therefore noise variance is 10^(-SNR/10).
    noise_variance = 10 ** (-snr_db / 10)

    noise_real = torch.randn(
        faded_signal.shape,
        device=DEVICE
    )

    noise_imag = torch.randn(
        faded_signal.shape,
        device=DEVICE
    )

    noise = torch.complex(
        noise_real,
        noise_imag
    )

    noise = noise * (noise_variance / 2) ** 0.5

    received = faded_signal + noise

    return received


# ============================================================
# 7. CHANNEL EQUALIZATION
# ============================================================

def equalize_channel(received, channel_frequency):

    # Zero-Forcing equalization with perfect channel knowledge.
    epsilon = 1e-10

    equalized = received * torch.conj(
        channel_frequency
    ) / (
        channel_frequency.abs().square() + epsilon
    )

    return equalized


# ============================================================
# 8. BER CALCULATION
# ============================================================

def calculate_ber(original_bits, decoded_bits):

    errors = torch.sum(
        original_bits != decoded_bits
    ).item()

    total_bits = original_bits.numel()

    return errors, errors / total_bits


# ============================================================
# 9. MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 60)
    print(" OFDM OVER RAYLEIGH FADING CHANNEL")
    print("=" * 60)

    print("Device:", DEVICE)
    print("Subcarriers:", N)
    print("OFDM symbols:", NUM_SYMBOLS)
    print("Cyclic prefix:", CP_LENGTH)
    print("Rayleigh channel taps:", NUM_TAPS)

    # --------------------------------------------------------
    # Generate original information bits.
    # --------------------------------------------------------

    original_bits = torch.randint(
        0,
        2,
        (NUM_SYMBOLS * N * 2,),
        device=DEVICE
    )

    # --------------------------------------------------------
    # OFDM transmitter.
    # --------------------------------------------------------

    frequency_symbols, tx_signal = create_ofdm_signal(
        original_bits
    )

    # --------------------------------------------------------
    # Generate Rayleigh channel.
    # One channel realization per OFDM symbol.
    # --------------------------------------------------------

    channel_taps, channel_frequency = (
        generate_rayleigh_channel()
    )

    print("\nChannel generated successfully.")

    print(
        "Average channel tap power:",
        channel_taps.abs().square().sum(dim=1).mean().item()
    )

    # --------------------------------------------------------
    # SNR LOOP.
    # --------------------------------------------------------

    ber_values = []
    error_values = []

    for snr_db in SNR_VALUES:

        print(f"\nTesting SNR: {snr_db} dB")

        # Apply fading and AWGN.
        received = apply_channel(
            frequency_symbols,
            channel_frequency,
            snr_db
        )

        # Equalize using known channel response.
        equalized = equalize_channel(
            received,
            channel_frequency
        )

        # Recover bits.
        decoded_bits = qpsk_demodulate(
            equalized
        )

        # Calculate BER.
        errors, ber = calculate_ber(
            original_bits,
            decoded_bits
        )

        error_values.append(errors)
        ber_values.append(ber)

        print(
            f"Rayleigh OFDM | "
            f"SNR: {snr_db:2d} dB | "
            f"Errors: {errors:7d} | "
            f"BER: {ber:.6e}"
        )

    # ========================================================
    # 10. PLOT BER
    # ========================================================

    plt.figure(figsize=(10, 6))

    plt.semilogy(
        SNR_VALUES,
        ber_values,
        marker="o",
        linewidth=2,
        label="OFDM with Rayleigh fading"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate (BER)")

    plt.title(
        "OFDM Performance over Rayleigh Fading Channel"
    )

    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    graph_path = os.path.join(
        OUTPUT_DIR,
        "ofdm_rayleigh_ber.png"
    )

    plt.savefig(
        graph_path,
        dpi=300
    )

    plt.show()

    # ========================================================
    # 11. DISPLAY CHANNEL RESPONSE
    # ========================================================

    first_channel = channel_frequency[0].abs().cpu().numpy()

    plt.figure(figsize=(10, 5))

    plt.plot(
        range(N),
        first_channel,
        marker="."
    )

    plt.xlabel("Subcarrier Index")
    plt.ylabel("Channel Magnitude")

    plt.title(
        "Rayleigh Channel Frequency Response "
        "(First OFDM Symbol)"
    )

    plt.grid(True)
    plt.tight_layout()

    channel_graph_path = os.path.join(
        OUTPUT_DIR,
        "rayleigh_channel_response.png"
    )

    plt.savefig(
        channel_graph_path,
        dpi=300
    )

    plt.show()

    # ========================================================
    # 12. SUMMARY
    # ========================================================

    print("\n" + "=" * 60)
    print(" EXPERIMENT COMPLETED")
    print("=" * 60)

    print("\nSNR       BER")

    for snr, ber in zip(SNR_VALUES, ber_values):

        print(f"{snr:2d} dB    {ber:.6e}")

    print("\nSaved graphs:")
    print(graph_path)
    print(channel_graph_path)


if __name__ == "__main__":
    main()
