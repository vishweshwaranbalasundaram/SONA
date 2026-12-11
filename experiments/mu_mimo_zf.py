
import os
import time
import torch
import matplotlib.pyplot as plt

# ============================================================
# EXPERIMENT 8: MULTI-USER MIMO
# 4 transmit antennas serving 2 users
# MRT vs Zero-Forcing (ZF) precoding
# ============================================================

torch.manual_seed(42)

DEVICE = (
    f"cuda:{torch.cuda.current_device()}"
    if torch.cuda.is_available()
    else "cpu"
)

NUM_TX = 4
NUM_USERS = 2

SNR_DB = [0, 4, 8, 12, 16, 20, 24]

NUM_BLOCKS = 50000
CHUNK_SIZE = 5000

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print(" MULTI-USER MIMO: MRT vs ZF PRECODING")
print("=" * 70)
print("Device:", DEVICE)
print("Transmit antennas:", NUM_TX)
print("Simultaneous users:", NUM_USERS)
print("Modulation: QPSK")
print("Channel: Independent Rayleigh fading")
print("Total transmit power: 1")
print("Receiver: Perfect effective-channel knowledge")
print("Blocks per SNR:", NUM_BLOCKS)


# ------------------------------------------------------------
# QPSK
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
# Channel generation
# ------------------------------------------------------------

def generate_channel(batch_size):
    """
    H shape: [batch, users, transmit antennas]

    Each coefficient follows CN(0,1).
    """

    real = torch.randn(
        batch_size, NUM_USERS, NUM_TX,
        device=DEVICE
    )

    imag = torch.randn(
        batch_size, NUM_USERS, NUM_TX,
        device=DEVICE
    )

    return torch.complex(real, imag) / (2.0 ** 0.5)


# ------------------------------------------------------------
# Normalize precoder to fixed total transmit power
# ------------------------------------------------------------

def normalize_precoder(W):
    """
    W shape: [batch, transmit antennas, users]

    Enforce ||W||_F^2 = 1 for each channel realization.
    """

    power = torch.sum(
        W.abs().square(),
        dim=(-2, -1),
        keepdim=True
    )

    return W / torch.sqrt(power)


# ------------------------------------------------------------
# MRT precoding
# ------------------------------------------------------------

def mrt_precoder(H):
    """
    W = H^H, followed by total-power normalization.
    """

    W = H.conj().transpose(-2, -1)

    return normalize_precoder(W)


# ------------------------------------------------------------
# Zero-Forcing precoding
# ------------------------------------------------------------

def zf_precoder(H):
    """
    W = H^H (H H^H)^(-1)

    Use a linear solve instead of explicitly
    calculating the matrix inverse.
    """

    H_hermitian = H.conj().transpose(-2, -1)

    HH = torch.bmm(H, H_hermitian)

    identity = torch.eye(
        NUM_USERS,
        dtype=H.dtype,
        device=DEVICE
    ).unsqueeze(0).expand(H.shape[0], -1, -1)

    solved = torch.linalg.solve(HH, identity)

    W = torch.bmm(H_hermitian, solved)

    return normalize_precoder(W)


# ------------------------------------------------------------
# Run one MU-MIMO simulation
# ------------------------------------------------------------

def simulate(snr_db, precoding_method):

    total_errors = 0
    total_bits = 0

    total_interference = 0.0
    total_desired_power = 0.0

    noise_variance = 10.0 ** (-snr_db / 10.0)
    noise_std = (noise_variance / 2.0) ** 0.5

    completed = 0

    while completed < NUM_BLOCKS:

        batch_size = min(
            CHUNK_SIZE,
            NUM_BLOCKS - completed
        )

        # Independent data for each user.
        tx_bits = torch.randint(
            0, 2,
            (batch_size, NUM_USERS, 2),
            device=DEVICE
        )

        symbols = qpsk_modulate(tx_bits.reshape(-1))
        symbols = symbols.reshape(batch_size, NUM_USERS)

        # Generate user channels.
        H = generate_channel(batch_size)

        # Calculate precoder.
        if precoding_method == "MRT":
            W = mrt_precoder(H)
        elif precoding_method == "ZF":
            W = zf_precoder(H)
        else:
            raise ValueError("Unknown precoding method")

        # Transmit signals from all antennas.
        # x = W s
        x = torch.bmm(
            W, symbols.unsqueeze(-1)
        ).squeeze(-1)

        # Received signals at all users.
        # y = H W s + n
        effective_channel = torch.bmm(H, W)

        received_without_noise = torch.bmm(
            H, x.unsqueeze(-1)
        ).squeeze(-1)

        noise_real = torch.randn(
            batch_size, NUM_USERS, device=DEVICE
        )

        noise_imag = torch.randn(
            batch_size, NUM_USERS, device=DEVICE
        )

        noise = torch.complex(
            noise_real, noise_imag
        ) * noise_std

        received = received_without_noise + noise

        # Each user knows its own effective desired channel.
        desired_channel = torch.diagonal(
            effective_channel,
            dim1=-2,
            dim2=-1
        )

        # Remove the desired channel's amplitude and phase.
        estimates = received / desired_channel

        # Decode the independent user streams.
        detected_bits = qpsk_demodulate(
            estimates.reshape(-1)
        )

        original_bits = tx_bits.reshape(-1)

        total_errors += (
            detected_bits != original_bits
        ).sum().item()

        total_bits += original_bits.numel()

        # Measure residual interference.
        off_diagonal = effective_channel.clone()

        diagonal_indices = torch.arange(
            NUM_USERS, device=DEVICE
        )

        off_diagonal[:, diagonal_indices, diagonal_indices] = 0

        interference_power = off_diagonal.abs().square().sum(
            dim=(-2, -1)
        )

        desired_power = desired_channel.abs().square().sum(
            dim=-1
        )

        total_interference += interference_power.sum().item()
        total_desired_power += desired_power.sum().item()

        completed += batch_size

    ber = total_errors / total_bits

    interference_ratio = (
        total_interference /
        (total_desired_power + 1e-15)
    )

    return ber, total_errors, interference_ratio


# ------------------------------------------------------------
# Main experiment
# ------------------------------------------------------------

results = {
    "MRT": [],
    "ZF": [],
    "MRT_INTERFERENCE": [],
    "ZF_INTERFERENCE": []
}

start_time = time.time()

for snr in SNR_DB:

    print("\n" + "=" * 65)
    print(f" TESTING SNR: {snr} dB")
    print("=" * 65)

    ber_mrt, errors_mrt, interference_mrt = simulate(
        snr, "MRT"
    )

    ber_zf, errors_zf, interference_zf = simulate(
        snr, "ZF"
    )

    results["MRT"].append(ber_mrt)
    results["ZF"].append(ber_zf)

    results["MRT_INTERFERENCE"].append(interference_mrt)
    results["ZF_INTERFERENCE"].append(interference_zf)

    print(
        f"MRT | BER: {ber_mrt:.6e} | "
        f"Errors: {errors_mrt:7d} | "
        f"Interference ratio: {interference_mrt:.6e}"
    )

    print(
        f"ZF  | BER: {ber_zf:.6e} | "
        f"Errors: {errors_zf:7d} | "
        f"Interference ratio: {interference_zf:.6e}"
    )


# ------------------------------------------------------------
# Plot 1: BER comparison
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.semilogy(
    SNR_DB,
    results["MRT"],
    marker="o",
    label="MRT Precoding"
)

plt.semilogy(
    SNR_DB,
    results["ZF"],
    marker="s",
    label="ZF Precoding"
)

plt.xlabel("SNR (dB)")
plt.ylabel("Bit Error Rate")
plt.title("Multi-User MIMO: MRT vs ZF")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/mu_mimo_ber.png",
    dpi=200
)
plt.close()


# ------------------------------------------------------------
# Plot 2: Inter-user interference
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.semilogy(
    SNR_DB,
    results["MRT_INTERFERENCE"],
    marker="o",
    label="MRT"
)

plt.semilogy(
    SNR_DB,
    results["ZF_INTERFERENCE"],
    marker="s",
    label="ZF"
)

plt.xlabel("SNR (dB)")
plt.ylabel("Interference / Desired Power")
plt.title("Multi-User Interference Comparison")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/mu_mimo_interference.png",
    dpi=200
)
plt.close()


# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print(" MULTI-USER MIMO EXPERIMENT COMPLETED")
print("=" * 70)

print("\nSNR | MRT BER | ZF BER")

for i, snr in enumerate(SNR_DB):
    print(
        f"{snr:2d} dB | "
        f"{results['MRT'][i]:.6e} | "
        f"{results['ZF'][i]:.6e}"
    )

print("\nGraphs saved:")
print("outputs/mu_mimo_ber.png")
print("outputs/mu_mimo_interference.png")

print(f"\nExecution time: {time.time() - start_time:.2f} seconds")
print("Device:", DEVICE)
