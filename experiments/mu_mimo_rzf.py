
import os
import time
import torch
import matplotlib.pyplot as plt

# ============================================================
# EXPERIMENT 9: MU-MIMO PRECODING
# MRT vs ZF vs RZF
# ============================================================

torch.manual_seed(42)

DEVICE = (
    f"cuda:{torch.cuda.current_device()}"
    if torch.cuda.is_available()
    else "cpu"
)

NUM_TX = 4
NUM_USERS = 2

NUM_BLOCKS = 50000
CHUNK_SIZE = 5000

SNR_DB = [0, 4, 8, 12, 16, 20, 24]

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print(" MU-MIMO: MRT vs ZF vs RZF")
print("=" * 70)
print("Device:", DEVICE)
print("Transmit antennas:", NUM_TX)
print("Users:", NUM_USERS)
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
    real_bits = (symbols.real < 0).long()
    imag_bits = (symbols.imag < 0).long()

    return torch.stack(
        [real_bits, imag_bits], dim=-1
    ).reshape(-1)


# ------------------------------------------------------------
# Rayleigh channel
# ------------------------------------------------------------

def generate_channel(batch_size):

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
# Fixed total transmit power
# ------------------------------------------------------------

def normalize_precoder(W):

    power = W.abs().square().sum(
        dim=(-2, -1),
        keepdim=True
    )

    return W / torch.sqrt(power.clamp_min(1e-15))


# ------------------------------------------------------------
# MRT
# ------------------------------------------------------------

def mrt_precoder(H):

    W = H.conj().transpose(-2, -1)

    return normalize_precoder(W)


# ------------------------------------------------------------
# ZF
# ------------------------------------------------------------

def zf_precoder(H):

    Hh = H.conj().transpose(-2, -1)

    gram = torch.bmm(H, Hh)

    identity = torch.eye(
        NUM_USERS,
        dtype=H.dtype,
        device=DEVICE
    ).unsqueeze(0).expand(H.shape[0], -1, -1)

    solved = torch.linalg.solve(gram, identity)

    W = torch.bmm(Hh, solved)

    return normalize_precoder(W)


# ------------------------------------------------------------
# RZF
# ------------------------------------------------------------

def rzf_precoder(H, alpha):

    Hh = H.conj().transpose(-2, -1)

    gram = torch.bmm(H, Hh)

    identity = torch.eye(
        NUM_USERS,
        dtype=H.dtype,
        device=DEVICE
    ).unsqueeze(0).expand(H.shape[0], -1, -1)

    regularized_gram = (
        gram + alpha * identity
    )

    solved = torch.linalg.solve(
        regularized_gram,
        identity
    )

    W = torch.bmm(Hh, solved)

    return normalize_precoder(W)


# ------------------------------------------------------------
# Simulation
# ------------------------------------------------------------

def simulate(snr_db):

    noise_variance = 10.0 ** (-snr_db / 10.0)
    noise_std = (noise_variance / 2.0) ** 0.5

    # Heuristic regularization strength.
    alpha = NUM_USERS * noise_variance

    methods = ["MRT", "ZF", "RZF"]

    errors = {method: 0 for method in methods}
    interference = {method: 0.0 for method in methods}
    desired_power = {method: 0.0 for method in methods}

    total_bits = 0
    completed = 0

    while completed < NUM_BLOCKS:

        batch = min(
            CHUNK_SIZE,
            NUM_BLOCKS - completed
        )

        # Same transmitted data for all methods.
        tx_bits = torch.randint(
            0, 2,
            (batch, NUM_USERS, 2),
            device=DEVICE
        )

        symbols = qpsk_modulate(
            tx_bits.reshape(-1)
        ).reshape(batch, NUM_USERS)

        # Same channel realization for all methods.
        H = generate_channel(batch)

        noise = torch.complex(
            torch.randn(batch, NUM_USERS, device=DEVICE),
            torch.randn(batch, NUM_USERS, device=DEVICE)
        ) * noise_std

        precoders = {
            "MRT": mrt_precoder(H),
            "ZF": zf_precoder(H),
            "RZF": rzf_precoder(H, alpha)
        }

        for method, W in precoders.items():

            effective_channel = torch.bmm(H, W)

            transmitted = torch.bmm(
                W, symbols.unsqueeze(-1)
            ).squeeze(-1)

            received = (
                torch.bmm(
                    H, transmitted.unsqueeze(-1)
                ).squeeze(-1)
                + noise
            )

            desired = torch.diagonal(
                effective_channel,
                dim1=-2,
                dim2=-1
            )

            estimates = received / desired

            detected = qpsk_demodulate(
                estimates.reshape(-1)
            )

            errors[method] += (
                detected != tx_bits.reshape(-1)
            ).sum().item()

            off_diagonal = effective_channel.clone()

            indices = torch.arange(
                NUM_USERS, device=DEVICE
            )

            off_diagonal[:, indices, indices] = 0

            interference[method] += (
                off_diagonal.abs().square().sum().item()
            )

            desired_power[method] += (
                desired.abs().square().sum().item()
            )

        total_bits += tx_bits.numel()
        completed += batch

    output = {}

    for method in methods:

        output[method] = {
            "ber": errors[method] / total_bits,
            "errors": errors[method],
            "interference_ratio": (
                interference[method] /
                (desired_power[method] + 1e-15)
            )
        }

    return output, alpha


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

results = {
    "MRT": [],
    "ZF": [],
    "RZF": []
}

interference_results = {
    "MRT": [],
    "ZF": [],
    "RZF": []
}

start = time.time()

for snr in SNR_DB:

    print("\n" + "=" * 65)
    print(f"SNR: {snr} dB")
    print("=" * 65)

    output, alpha = simulate(snr)

    print(f"RZF alpha: {alpha:.6e}")

    for method in ["MRT", "ZF", "RZF"]:

        ber = output[method]["ber"]
        errors = output[method]["errors"]
        ratio = output[method]["interference_ratio"]

        results[method].append(ber)
        interference_results[method].append(ratio)

        print(
            f"{method:3s} | "
            f"BER: {ber:.6e} | "
            f"Errors: {errors:7d} | "
            f"Interference ratio: {ratio:.6e}"
        )


# ------------------------------------------------------------
# BER graph
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

for method in ["MRT", "ZF", "RZF"]:

    plt.semilogy(
        SNR_DB,
        [max(v, 0.5 / (NUM_BLOCKS * NUM_USERS * 2))
         for v in results[method]],
        marker="o",
        label=method
    )

plt.xlabel("SNR (dB)")
plt.ylabel("Bit Error Rate")
plt.title("MU-MIMO: MRT vs ZF vs RZF")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/mu_mimo_rzf_ber.png",
    dpi=200
)
plt.close()


# ------------------------------------------------------------
# Interference graph
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

for method in ["MRT", "ZF", "RZF"]:

    plt.semilogy(
        SNR_DB,
        interference_results[method],
        marker="o",
        label=method
    )

plt.xlabel("SNR (dB)")
plt.ylabel("Interference / Desired Power")
plt.title("MU-MIMO Interference Comparison")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/mu_mimo_rzf_interference.png",
    dpi=200
)
plt.close()


# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print(" EXPERIMENT 9 COMPLETED")
print("=" * 70)

print("\nSNR | MRT BER | ZF BER | RZF BER")

for i, snr in enumerate(SNR_DB):

    print(
        f"{snr:2d} dB | "
        f"{results['MRT'][i]:.6e} | "
        f"{results['ZF'][i]:.6e} | "
        f"{results['RZF'][i]:.6e}"
    )

print("\nGraphs saved:")
print("outputs/mu_mimo_rzf_ber.png")
print("outputs/mu_mimo_rzf_interference.png")

print(f"\nExecution time: {time.time() - start:.2f} seconds")
print("Device:", DEVICE)
