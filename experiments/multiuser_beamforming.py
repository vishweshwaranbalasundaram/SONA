
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device(
    f"cuda:{torch.cuda.current_device()}"
    if torch.cuda.is_available()
    else "cpu"
)

NUM_TX = 32
USER_COUNTS = [2, 4, 8, 16]
SNR_DB = [0, 4, 8, 12, 16, 20, 24]
NUM_BLOCKS = 20_000

torch.manual_seed(42)

print("=" * 65)
print("EXPERIMENT 11: MULTI-USER BEAMFORMING")
print("=" * 65)
print(f"Device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(DEVICE)}")
print(f"Base-station antennas: {NUM_TX}")
print(f"Users: {USER_COUNTS}")
print(f"Blocks per SNR: {NUM_BLOCKS}")


# --------------------------------------------------
# 2. QPSK MODULATION AND DEMODULATION
# --------------------------------------------------

def qpsk_modulate(bits):
    """
    bits shape: [batch, users, 2]
    Output shape: [batch, users]
    """
    real = 1.0 - 2.0 * bits[..., 0].float()
    imag = 1.0 - 2.0 * bits[..., 1].float()

    return torch.complex(real, imag) / math.sqrt(2)


def qpsk_demodulate(symbols):
    """
    Returns estimated bits with shape [batch, users, 2].
    """
    bits_real = (symbols.real < 0).long()
    bits_imag = (symbols.imag < 0).long()

    return torch.stack([bits_real, bits_imag], dim=-1)


# --------------------------------------------------
# 3. CHANNEL AND PRECODERS
# --------------------------------------------------

def generate_channel(batch_size, num_users):
    """
    Flat Rayleigh channel.
    H shape: [batch, users, transmit antennas]
    """
    real = torch.randn(
        batch_size, num_users, NUM_TX, device=DEVICE
    )
    imag = torch.randn(
        batch_size, num_users, NUM_TX, device=DEVICE
    )

    return torch.complex(real, imag) / math.sqrt(2)


def normalize_precoder(W):
    """
    Normalize each block so total transmit power is 1.
    W shape: [batch, antennas, users]
    """
    power = torch.sum(torch.abs(W) ** 2, dim=(1, 2), keepdim=True)
    return W / torch.sqrt(power.clamp_min(1e-12))


def make_precoders(H, noise_variance):
    """
    H: [batch, users, antennas]
    Returns MRT, ZF and RZF precoders.
    """
    batch_size, num_users, num_tx = H.shape

    Hh = H.conj().transpose(1, 2)
    identity = torch.eye(
        num_users, dtype=H.dtype, device=DEVICE
    ).expand(batch_size, -1, -1)

    # MRT: maximum-ratio transmission
    W_mrt = normalize_precoder(Hh)

    # ZF: zero-forcing
    gram = H @ Hh
    W_zf = Hh @ torch.linalg.solve(gram, identity)
    W_zf = normalize_precoder(W_zf)

    # RZF: regularized zero-forcing
    alpha = num_users * noise_variance
    regularized_gram = gram + alpha * identity
    W_rzf = Hh @ torch.linalg.solve(regularized_gram, identity)
    W_rzf = normalize_precoder(W_rzf)

    return {
        "MRT": W_mrt,
        "ZF": W_zf,
        "RZF": W_rzf,
    }


# --------------------------------------------------
# 4. RUN ONE SIMULATION
# --------------------------------------------------

def simulate(num_users, snr_db):
    bits = torch.randint(
        0, 2,
        (NUM_BLOCKS, num_users, 2),
        device=DEVICE
    )

    symbols = qpsk_modulate(bits)

    H = generate_channel(NUM_BLOCKS, num_users)

    # Complex noise variance: E[|n|^2] = 1/SNR
    snr_linear = 10 ** (snr_db / 10)
    noise_variance = 1.0 / snr_linear

    precoders = make_precoders(H, noise_variance)

    # Use the same receiver noise for all three methods.
    noise_real = torch.randn(
        NUM_BLOCKS, num_users, device=DEVICE
    )
    noise_imag = torch.randn(
        NUM_BLOCKS, num_users, device=DEVICE
    )
    noise = torch.complex(noise_real, noise_imag)
    noise = noise * math.sqrt(noise_variance / 2)

    results = {}

    for method, W in precoders.items():

        # Transmit all users' symbols through the precoder.
        transmitted = torch.matmul(W, symbols.unsqueeze(-1))

        # Pass the transmitted signal through the channel.
        received = torch.matmul(H, transmitted).squeeze(-1) + noise

        # Effective channel between all users.
        effective_channel = H @ W

        # Each receiver compensates for its own effective
        # complex channel gain. Residual multi-user interference
        # remains for MRT and imperfectly for RZF.
        desired_gain = torch.diagonal(
            effective_channel, dim1=1, dim2=2
        )

        equalized = received / desired_gain

        estimated_bits = qpsk_demodulate(equalized)

        errors = torch.sum(estimated_bits != bits).item()
        total_bits = bits.numel()

        results[method] = errors / total_bits

    return results


# --------------------------------------------------
# 5. RUN ALL USER COUNTS AND SNR VALUES
# --------------------------------------------------

all_results = {
    method: {users: [] for users in USER_COUNTS}
    for method in ["MRT", "ZF", "RZF"]
}

for users in USER_COUNTS:
    print(f"\n{'-' * 55}")
    print(f"NUMBER OF USERS: {users} | TX ANTENNAS: {NUM_TX}")
    print(f"{'-' * 55}")

    for snr in SNR_DB:
        result = simulate(users, snr)

        for method in all_results:
            all_results[method][users].append(result[method])

        print(
            f"SNR {snr:2d} dB | "
            f"MRT {result['MRT']:.6e} | "
            f"ZF {result['ZF']:.6e} | "
            f"RZF {result['RZF']:.6e}"
        )


# --------------------------------------------------
# 6. PLOT RESULTS
# --------------------------------------------------

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

for users in USER_COUNTS:
    plt.figure(figsize=(9, 6))

    for method in ["MRT", "ZF", "RZF"]:
        plt.semilogy(
            SNR_DB,
            all_results[method][users],
            marker="o",
            label=method
        )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate (BER)")
    plt.title(
        f"32-Antenna Base Station: {users} Users "
        f"({users}x2 QPSK bits per block)"
    )
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    filename = output_dir / f"beamforming_{users}_users.png"
    plt.savefig(filename, dpi=200)
    plt.close()

print("\n" + "=" * 65)
print("EXPERIMENT COMPLETED")
print(f"Graphs saved in: {output_dir.resolve()}")
print("=" * 65)
