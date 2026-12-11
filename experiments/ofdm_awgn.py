
import torch
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION
# ==========================================

DEVICE = (
    f"cuda:{torch.cuda.current_device()}"
    if torch.cuda.is_available()
    else "cpu"
)

NUM_SUBCARRIERS = 64
NUM_OFDM_SYMBOLS = 1000
CP_LENGTH = 16

SNR_DB_VALUES = [0, 2, 4, 6, 8, 10, 12, 14]

torch.manual_seed(42)

print("=" * 50)
print("       QPSK-OFDM SIMULATION")
print("=" * 50)
print("Device:", DEVICE)
print("GPU:", torch.cuda.get_device_name(0)
      if torch.cuda.is_available() else "CPU")


# ==========================================
# 2. GENERATE RANDOM BITS
# ==========================================

num_bits = NUM_SUBCARRIERS * NUM_OFDM_SYMBOLS * 2

bits = torch.randint(
    0, 2, (num_bits,), device=DEVICE
)

# QPSK: 2 bits per symbol
bit_pairs = bits.reshape(-1, 2).float()

print("\nTotal bits:", num_bits)


# ==========================================
# 3. QPSK MODULATION
# ==========================================

real = 1 - 2 * bit_pairs[:, 0]
imag = 1 - 2 * bit_pairs[:, 1]

qpsk_symbols = torch.complex(real, imag) / np.sqrt(2)

# Arrange symbols into OFDM frames
ofdm_frequency = qpsk_symbols.reshape(
    NUM_OFDM_SYMBOLS, NUM_SUBCARRIERS
)

print("QPSK symbols:", qpsk_symbols.numel())


# ==========================================
# 4. IFFT - FREQUENCY TO TIME DOMAIN
# ==========================================

ofdm_time = torch.fft.ifft(
    ofdm_frequency,
    dim=1,
    norm="ortho"
)


# ==========================================
# 5. ADD CYCLIC PREFIX
# ==========================================

cyclic_prefix = ofdm_time[:, -CP_LENGTH:]

ofdm_transmitted = torch.cat(
    [cyclic_prefix, ofdm_time],
    dim=1
)

print("OFDM signal shape:", ofdm_transmitted.shape)


# ==========================================
# 6. AWGN CHANNEL
# ==========================================

ber_results = []

for snr_db in SNR_DB_VALUES:

    snr_linear = 10 ** (snr_db / 10)

    signal_power = torch.mean(
        torch.abs(ofdm_transmitted) ** 2
    )

    noise_power = signal_power / snr_linear

    noise = torch.sqrt(noise_power / 2) * (
        torch.randn(
            ofdm_transmitted.shape,
            device=DEVICE
        )
        + 1j * torch.randn(
            ofdm_transmitted.shape,
            device=DEVICE
        )
    )

    noise = noise.to(torch.complex64)

    received = ofdm_transmitted + noise


    # ======================================
    # 7. REMOVE CYCLIC PREFIX
    # ======================================

    received_without_cp = received[:, CP_LENGTH:]


    # ======================================
    # 8. FFT - TIME TO FREQUENCY DOMAIN
    # ======================================

    received_frequency = torch.fft.fft(
        received_without_cp,
        dim=1,
        norm="ortho"
    )


    # ======================================
    # 9. QPSK DEMODULATION
    # ======================================

    recovered_bits = torch.stack(
        [
            (received_frequency.real < 0).int(),
            (received_frequency.imag < 0).int()
        ],
        dim=-1
    ).reshape(-1)


    # ======================================
    # 10. BER CALCULATION
    # ======================================

    errors = torch.sum(recovered_bits != bits).item()

    ber = errors / num_bits

    ber_results.append(ber)

    print(
        f"SNR: {snr_db:2} dB | "
        f"Errors: {errors:6} | "
        f"BER: {ber:.6e}"
    )


# ==========================================
# 11. VISUALIZE BER
# ==========================================

plt.figure(figsize=(9, 6))

plt.semilogy(
    SNR_DB_VALUES,
    ber_results,
    marker="o",
    linewidth=2,
    label="QPSK-OFDM over AWGN"
)

plt.xlabel("SNR (dB)")
plt.ylabel("Bit Error Rate (BER)")
plt.title("QPSK-OFDM Performance over AWGN")
plt.grid(True, which="both")
plt.legend()

plt.tight_layout()

plt.savefig(
    "outputs/ofdm_awgn_ber.png",
    dpi=300
)

plt.show()

print("\nExperiment completed!")
print("Graph saved: outputs/ofdm_awgn_ber.png")
