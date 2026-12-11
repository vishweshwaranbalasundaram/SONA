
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

SNR_VALUES = [0, 4, 8, 12, 16, 20, 24]

# Three-tap multipath channel
CHANNEL = torch.tensor(
    [0.8, 0.4, 0.2],
    dtype=torch.float32,
    device=DEVICE
).to(torch.complex64)

CHANNEL_LENGTH = CHANNEL.numel()

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# ============================================================
# 2. QPSK MODULATION
# ============================================================

def qpsk_modulate(bits):
    """
    Convert pairs of bits into QPSK symbols.
    """

    bits = bits.reshape(-1, 2).float()

    real = 1.0 - 2.0 * bits[:, 0]
    imag = 1.0 - 2.0 * bits[:, 1]

    symbols = torch.complex(real, imag) / (2 ** 0.5)

    return symbols


# ============================================================
# 3. QPSK DEMODULATION
# ============================================================

def qpsk_demodulate(symbols):
    """
    Recover bits using hard-decision detection.
    """

    bits_real = (symbols.real < 0).int()
    bits_imag = (symbols.imag < 0).int()

    bits = torch.stack(
        [bits_real, bits_imag],
        dim=-1
    )

    return bits.reshape(-1)


# ============================================================
# 4. LINEAR MULTIPATH CONVOLUTION
# ============================================================

def apply_multipath_channel(signal):
    """
    Apply causal linear convolution.

    y[n] = h[0]x[n] + h[1]x[n-1] + h[2]x[n-2]

    FFT-based convolution is used to preserve the complete
    output, including the channel tail.
    """

    signal_length = signal.numel()

    output_length = signal_length + CHANNEL_LENGTH - 1

    fft_length = 1 << (output_length - 1).bit_length()

    signal_fft = torch.fft.fft(
        signal,
        n=fft_length
    )

    channel_fft = torch.fft.fft(
        CHANNEL,
        n=fft_length
    )

    received = torch.fft.ifft(
        signal_fft * channel_fft
    )

    return received[:output_length]


# ============================================================
# 5. ADD COMPLEX AWGN
# ============================================================

def add_awgn(signal, snr_db, noise_variance):
    """
    Add complex Gaussian noise.

    Complex noise variance is:
    E[|noise|^2] = noise_variance
    """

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

    noise = noise * torch.sqrt(
        torch.tensor(
            noise_variance / 2,
            device=DEVICE
        )
    )

    return signal + noise


# ============================================================
# 6. OFDM TRANSMITTER
# ============================================================

def create_ofdm_symbols(bits):
    """
    Generate frequency-domain QPSK symbols and convert
    them into time-domain OFDM symbols using IFFT.
    """

    qpsk_symbols = qpsk_modulate(bits)

    frequency_symbols = qpsk_symbols.reshape(
        NUM_SYMBOLS,
        N
    )

    # IFFT converts frequency-domain subcarriers
    # into time-domain OFDM samples.
    time_symbols = torch.fft.ifft(
        frequency_symbols,
        dim=1
    ) * (N ** 0.5)

    return time_symbols


# ============================================================
# 7. CREATE TRANSMISSION STREAMS
# ============================================================

def create_transmission_streams(time_symbols):

    # --------------------------------------------------------
    # NO CYCLIC PREFIX
    # --------------------------------------------------------

    tx_no_cp = time_symbols.reshape(-1)

    # --------------------------------------------------------
    # WITH CYCLIC PREFIX
    # --------------------------------------------------------

    cyclic_prefix = time_symbols[:, -CP_LENGTH:]

    symbols_with_cp = torch.cat(
        [cyclic_prefix, time_symbols],
        dim=1
    )

    tx_with_cp = symbols_with_cp.reshape(-1)

    return tx_no_cp, tx_with_cp


# ============================================================
# 8. RECEIVER
# ============================================================

def receive(rx, with_cp):
    """
    Remove CP if present, perform FFT, equalize the channel,
    and recover the transmitted bits.
    """

    if with_cp:

        block_length = N + CP_LENGTH

        expected_length = NUM_SYMBOLS * block_length

        # Extract exactly the transmitted OFDM blocks.
        rx = rx[:expected_length]

        assert rx.numel() == expected_length

        rx_blocks = rx.reshape(
            NUM_SYMBOLS,
            block_length
        )

        # Remove cyclic prefix.
        useful_samples = rx_blocks[:, CP_LENGTH:]

    else:

        expected_length = NUM_SYMBOLS * N

        # Preserve the original OFDM symbol boundaries.
        rx = rx[:expected_length]

        assert rx.numel() == expected_length

        rx_blocks = rx.reshape(
            NUM_SYMBOLS,
            N
        )

        useful_samples = rx_blocks

    # --------------------------------------------------------
    # FFT: TIME DOMAIN -> FREQUENCY DOMAIN
    # --------------------------------------------------------

    received_frequency = torch.fft.fft(
        useful_samples,
        dim=1
    ) / (N ** 0.5)

    # --------------------------------------------------------
    # CHANNEL FREQUENCY RESPONSE
    # --------------------------------------------------------

    channel_frequency = torch.fft.fft(
        CHANNEL,
        n=N
    )

    # --------------------------------------------------------
    # ZERO-FORCING EQUALIZATION
    # Same equalizer for both experiments.
    # --------------------------------------------------------

    equalized = received_frequency / channel_frequency.unsqueeze(0)

    # --------------------------------------------------------
    # QPSK DEMODULATION
    # --------------------------------------------------------

    decoded_bits = qpsk_demodulate(equalized)

    return decoded_bits


# ============================================================
# 9. BER CALCULATION
# ============================================================

def calculate_ber(original_bits, decoded_bits):

    errors = torch.sum(
        original_bits != decoded_bits
    ).item()

    total_bits = original_bits.numel()

    ber = errors / total_bits

    return errors, ber


# ============================================================
# 10. MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 60)
    print(" CONTROLLED OFDM: CP vs NO CP")
    print("=" * 60)

    print(f"Device: {DEVICE}")
    print(f"Subcarriers: {N}")
    print(f"OFDM symbols: {NUM_SYMBOLS}")
    print(f"CP length: {CP_LENGTH}")
    print(f"Channel: {CHANNEL.cpu().numpy()}")

    # --------------------------------------------------------
    # Generate one common set of information bits.
    # Both experiments transmit exactly the same bits.
    # --------------------------------------------------------

    original_bits = torch.randint(
        0,
        2,
        (NUM_SYMBOLS * N * 2,),
        device=DEVICE
    )

    # --------------------------------------------------------
    # Generate OFDM signals.
    # --------------------------------------------------------

    time_symbols = create_ofdm_symbols(original_bits)

    tx_no_cp, tx_with_cp = create_transmission_streams(
        time_symbols
    )

    # --------------------------------------------------------
    # Apply the same multipath channel.
    # --------------------------------------------------------

    clean_no_cp = apply_multipath_channel(tx_no_cp)

    clean_with_cp = apply_multipath_channel(tx_with_cp)

    # Common noise calibration based on average transmit
    # power and channel energy.
    average_tx_power = (
        tx_no_cp.abs().square().mean()
        + tx_with_cp.abs().square().mean()
    ) / 2

    channel_energy = CHANNEL.abs().square().sum()

    reference_received_power = (
        average_tx_power * channel_energy
    ).item()

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    ber_no_cp = []
    ber_with_cp = []

    errors_no_cp = []
    errors_with_cp = []

    for snr_db in SNR_VALUES:

        print(f"\nTesting SNR: {snr_db} dB")

        noise_variance = (
            reference_received_power
            * (10 ** (-snr_db / 10))
        )

        # Add independent AWGN to each received stream.
        rx_no_cp = add_awgn(
            clean_no_cp,
            snr_db,
            noise_variance
        )

        rx_with_cp = add_awgn(
            clean_with_cp,
            snr_db,
            noise_variance
        )

        # ----------------------------------------------------
        # NO CP RECEIVER
        # ----------------------------------------------------

        decoded_no_cp = receive(
            rx_no_cp,
            with_cp=False
        )

        # ----------------------------------------------------
        # WITH CP RECEIVER
        # ----------------------------------------------------

        decoded_with_cp = receive(
            rx_with_cp,
            with_cp=True
        )

        # ----------------------------------------------------
        # BER
        # ----------------------------------------------------

        errors_a, ber_a = calculate_ber(
            original_bits,
            decoded_no_cp
        )

        errors_b, ber_b = calculate_ber(
            original_bits,
            decoded_with_cp
        )

        errors_no_cp.append(errors_a)
        errors_with_cp.append(errors_b)

        ber_no_cp.append(ber_a)
        ber_with_cp.append(ber_b)

        print(
            f"Without CP | Errors: {errors_a:7d} | "
            f"BER: {ber_a:.6e}"
        )

        print(
            f"With CP    | Errors: {errors_b:7d} | "
            f"BER: {ber_b:.6e}"
        )

    # ========================================================
    # 11. PLOT BER COMPARISON
    # ========================================================

    plt.figure(figsize=(10, 6))

    plt.semilogy(
        SNR_VALUES,
        ber_no_cp,
        marker="o",
        linewidth=2,
        label="OFDM without CP"
    )

    plt.semilogy(
        SNR_VALUES,
        ber_with_cp,
        marker="s",
        linewidth=2,
        label="OFDM with CP"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate (BER)")

    plt.title(
        "OFDM Multipath Performance: "
        "Cyclic Prefix vs No Cyclic Prefix"
    )

    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    graph_path = os.path.join(
        OUTPUT_DIR,
        "ofdm_cp_vs_no_cp.png"
    )

    plt.savefig(
        graph_path,
        dpi=300
    )

    plt.show()

    # ========================================================
    # 12. FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 60)
    print(" EXPERIMENT COMPLETED")
    print("=" * 60)

    print("\nSNR       BER WITHOUT CP       BER WITH CP")

    for i, snr in enumerate(SNR_VALUES):

        print(
            f"{snr:2d} dB    "
            f"{ber_no_cp[i]:.6e}       "
            f"{ber_with_cp[i]:.6e}"
        )

    print("\nGraph saved to:", graph_path)

    print("\nMultipath experiment completed successfully!")


# ============================================================
# 13. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
