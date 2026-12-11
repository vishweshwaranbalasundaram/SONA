
import os
import time
import torch
import matplotlib.pyplot as plt

# ============================================================
# MIMO: SISO vs 2x2 vs 4x4
# QPSK over Rayleigh fading
# ZF vs MMSE detection
# ============================================================

torch.manual_seed(42)

DEVICE = (
    f"cuda:{torch.cuda.current_device()}"
    if torch.cuda.is_available()
    else "cpu"
)

SNR_DB = [0, 4, 8, 12, 16, 20, 24]
ANTENNA_CONFIGS = [1, 2, 4]

NUM_BLOCKS = 30000
CHUNK_SIZE = 3000

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print(" MIMO DETECTION: SISO vs 2x2 vs 4x4")
print("=" * 70)
print("Device:", DEVICE)
print("QPSK modulation")
print("Channel: Rayleigh flat fading")
print("Receiver: Perfect CSI")
print("Blocks per configuration:", NUM_BLOCKS)


# ------------------------------------------------------------
# QPSK modulation
# ------------------------------------------------------------

def qpsk_modulate(bits):
    """
    Two bits produce one unit-energy QPSK symbol.
    """
    bits = bits.reshape(-1, 2).float()

    real = 1.0 - 2.0 * bits[:, 0]
    imag = 1.0 - 2.0 * bits[:, 1]

    return torch.complex(real, imag) / (2.0 ** 0.5)


def qpsk_demodulate(symbols):
    """
    Recover bits using the signs of real and imaginary parts.
    """
    real_bits = (symbols.real < 0).to(torch.int64)
    imag_bits = (symbols.imag < 0).to(torch.int64)

    return torch.stack(
        [real_bits, imag_bits], dim=-1
    ).reshape(-1)


# ------------------------------------------------------------
# Generate Rayleigh MIMO channel
# ------------------------------------------------------------

def generate_channel(batch_size, antennas):
    """
    H has shape [batch, Nr, Nt].

    Each complex channel coefficient has variance 1/Nt.
    This keeps average received signal power per receive
    antenna approximately constant as Nt changes.
    """
    real = torch.randn(
        batch_size, antennas, antennas, device=DEVICE
    )

    imag = torch.randn(
        batch_size, antennas, antennas, device=DEVICE
    )

    return torch.complex(real, imag) / (2.0 * antennas) ** 0.5


# ------------------------------------------------------------
# ZF detector
# ------------------------------------------------------------

def zf_detector(H, y):
    """
    x_hat = pinv(H) @ y
    """
    H_pinv = torch.linalg.pinv(H)

    return torch.bmm(
        H_pinv, y.unsqueeze(-1)
    ).squeeze(-1)


# ------------------------------------------------------------
# MMSE detector
# ------------------------------------------------------------

def mmse_detector(H, y, noise_variance):
    """
    x_hat = (H^H H + sigma^2 I)^(-1) H^H y
    """
    H_hermitian = H.conj().transpose(-2, -1)

    H_hermitian_H = torch.bmm(H_hermitian, H)

    antennas = H.shape[-1]

    identity = torch.eye(
        antennas, dtype=H.dtype, device=DEVICE
    ).unsqueeze(0)

    regularized = (
        H_hermitian_H + noise_variance * identity
    )

    right_side = torch.bmm(
        H_hermitian, y.unsqueeze(-1)
    )

    estimate = torch.linalg.solve(
        regularized, right_side
    )

    return estimate.squeeze(-1)


# ------------------------------------------------------------
# Run one MIMO simulation
# ------------------------------------------------------------

def simulate_mimo(antennas, snr_db):

    total_errors_zf = 0
    total_errors_mmse = 0
    total_bits = 0

    snr_linear = 10.0 ** (snr_db / 10.0)

    # Average received signal power per receive antenna = 1.
    noise_variance = 1.0 / snr_linear
    noise_std = (noise_variance / 2.0) ** 0.5

    completed = 0

    while completed < NUM_BLOCKS:

        batch_size = min(
            CHUNK_SIZE, NUM_BLOCKS - completed
        )

        # Generate independent QPSK streams.
        tx_bits = torch.randint(
            0, 2,
            (batch_size, antennas, 2),
            device=DEVICE
        )

        tx_symbols = qpsk_modulate(tx_bits).reshape(
        batch_size, antennas
        )

        # Generate channel and received signal.
        H = generate_channel(batch_size, antennas)

        noiseless_y = torch.bmm(
            H, tx_symbols.unsqueeze(-1)
        ).squeeze(-1)

        noise_real = torch.randn_like(noiseless_y.real)
        noise_imag = torch.randn_like(noiseless_y.imag)

        noise = torch.complex(
            noise_real, noise_imag
        ) * noise_std

        y = noiseless_y + noise

        # Detect transmitted symbols.
        zf_estimate = zf_detector(H, y)

        mmse_estimate = mmse_detector(
            H, y, noise_variance
        )

        # Recover bits.
        zf_bits = qpsk_demodulate(zf_estimate)
        mmse_bits = qpsk_demodulate(mmse_estimate)

        original_bits = tx_bits.reshape(-1)

        total_errors_zf += (
            zf_bits != original_bits
        ).sum().item()

        total_errors_mmse += (
            mmse_bits != original_bits
        ).sum().item()

        total_bits += original_bits.numel()
        completed += batch_size

    return (
        total_errors_zf / total_bits,
        total_errors_mmse / total_bits,
        total_errors_zf,
        total_errors_mmse,
        total_bits
    )


# ------------------------------------------------------------
# Main experiment
# ------------------------------------------------------------

results = {}

start_time = time.time()

for antennas in ANTENNA_CONFIGS:

    label = "SISO" if antennas == 1 else f"{antennas}x{antennas} MIMO"

    results[antennas] = {
        "ZF": [],
        "MMSE": []
    }

    print("\n" + "=" * 65)
    print(f" CONFIGURATION: {label}")
    print("=" * 65)

    for snr in SNR_DB:

        ber_zf, ber_mmse, errors_zf, errors_mmse, total_bits = (
            simulate_mimo(antennas, snr)
        )

        results[antennas]["ZF"].append(ber_zf)
        results[antennas]["MMSE"].append(ber_mmse)

        print(
            f"SNR {snr:2d} dB | "
            f"ZF BER: {ber_zf:.6e} | "
            f"MMSE BER: {ber_mmse:.6e} | "
            f"ZF errors: {errors_zf:7d} | "
            f"MMSE errors: {errors_mmse:7d}"
        )


# ------------------------------------------------------------
# Plot 1: ZF comparison
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

for antennas in ANTENNA_CONFIGS:
    label = "SISO" if antennas == 1 else f"{antennas}x{antennas} MIMO"

    plt.semilogy(
        SNR_DB,
        results[antennas]["ZF"],
        marker="o",
        label=label
    )

plt.xlabel("SNR (dB)")
plt.ylabel("Bit Error Rate (BER)")
plt.title("MIMO BER Comparison - ZF Detection")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()
plt.savefig(
    f"{OUTPUT_DIR}/mimo_zf_comparison.png",
    dpi=200
)
plt.close()


# ------------------------------------------------------------
# Plot 2: MMSE comparison
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

for antennas in ANTENNA_CONFIGS:
    label = "SISO" if antennas == 1 else f"{antennas}x{antennas} MIMO"

    plt.semilogy(
        SNR_DB,
        results[antennas]["MMSE"],
        marker="o",
        label=label
    )

plt.xlabel("SNR (dB)")
plt.ylabel("Bit Error Rate (BER)")
plt.title("MIMO BER Comparison - MMSE Detection")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()
plt.savefig(
    f"{OUTPUT_DIR}/mimo_mmse_comparison.png",
    dpi=200
)
plt.close()


# ------------------------------------------------------------
# Plot 3: ZF vs MMSE for each configuration
# ------------------------------------------------------------

for antennas in ANTENNA_CONFIGS:

    label = "SISO" if antennas == 1 else f"{antennas}x{antennas} MIMO"

    plt.figure(figsize=(9, 5))

    plt.semilogy(
        SNR_DB,
        results[antennas]["ZF"],
        marker="o",
        label="ZF"
    )

    plt.semilogy(
        SNR_DB,
        results[antennas]["MMSE"],
        marker="s",
        label="MMSE"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate (BER)")
    plt.title(f"{label}: ZF vs MMSE")
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/mimo_{antennas}x{antennas}_detectors.png",
        dpi=200
    )

    plt.close()


# ------------------------------------------------------------
# Final summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print(" MIMO EXPERIMENT COMPLETED")
print("=" * 70)

print("\nAll BER results:")
print("SNR | Configuration | ZF BER | MMSE BER")

for antennas in ANTENNA_CONFIGS:
    label = "SISO" if antennas == 1 else f"{antennas}x{antennas}"

    for i, snr in enumerate(SNR_DB):
        print(
            f"{snr:2d} dB | {label:13s} | "
            f"{results[antennas]['ZF'][i]:.6e} | "
            f"{results[antennas]['MMSE'][i]:.6e}"
        )

print("\nGraphs saved:")
print("outputs/mimo_zf_comparison.png")
print("outputs/mimo_mmse_comparison.png")
print("outputs/mimo_1x1_detectors.png")
print("outputs/mimo_2x2_detectors.png")
print("outputs/mimo_4x4_detectors.png")

print(f"\nExecution time: {time.time() - start_time:.2f} seconds")
print("Device:", DEVICE)
