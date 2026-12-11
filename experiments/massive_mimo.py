
import os
import time
import torch
import matplotlib.pyplot as plt

# ============================================================
# EXPERIMENT 10: MASSIVE MIMO
# 4 vs 8 vs 16 vs 32 transmit antennas
# MRT vs ZF precoding
# ============================================================

torch.manual_seed(42)

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is unavailable. Activate your NVIDIA_SONA .venv "
        "and check PyTorch CUDA before running."
    )

DEVICE = torch.device("cuda:0")

NUM_USERS = 2
ANTENNA_CONFIGS = [4, 8, 16, 32]

SNR_DB = [0, 4, 8, 12, 16, 20, 24]

NUM_BLOCKS = 30000
CHUNK_SIZE = 3000

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 72)
print(" MASSIVE MIMO: ANTENNA SCALING EXPERIMENT")
print("=" * 72)
print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("Device:", torch.cuda.get_device_name(0))
print("Users:", NUM_USERS)
print("Antenna configurations:", ANTENNA_CONFIGS)
print("Blocks per SNR:", NUM_BLOCKS)


# ------------------------------------------------------------
# QPSK modulation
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

def generate_channel(batch_size, num_tx):

    real = torch.randn(
        batch_size, NUM_USERS, num_tx,
        device=DEVICE
    )

    imag = torch.randn(
        batch_size, NUM_USERS, num_tx,
        device=DEVICE
    )

    # Each channel coefficient has unit average power.
    return torch.complex(real, imag) / (2.0 ** 0.5)


# ------------------------------------------------------------
# Normalize total precoder power
# ------------------------------------------------------------

def normalize_precoder(W):

    power = W.abs().square().sum(
        dim=(-2, -1),
        keepdim=True
    )

    return W / torch.sqrt(power.clamp_min(1e-15))


# ------------------------------------------------------------
# MRT precoding
# ------------------------------------------------------------

def mrt_precoder(H):

    W = H.conj().transpose(-2, -1)

    return normalize_precoder(W)


# ------------------------------------------------------------
# ZF precoding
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
# One antenna configuration
# ------------------------------------------------------------

def simulate(num_tx, snr_db):

    noise_variance = 10.0 ** (-snr_db / 10.0)
    noise_std = (noise_variance / 2.0) ** 0.5

    methods = ["MRT", "ZF"]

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

        # Two independent QPSK streams.
        tx_bits = torch.randint(
            0, 2,
            (batch, NUM_USERS, 2),
            device=DEVICE
        )

        symbols = qpsk_modulate(
            tx_bits.reshape(-1)
        ).reshape(batch, NUM_USERS)

        # Generate the channel once for both precoders.
        H = generate_channel(batch, num_tx)

        # Shared receiver noise for fair comparison.
        noise = torch.complex(
            torch.randn(
                batch, NUM_USERS, device=DEVICE
            ),
            torch.randn(
                batch, NUM_USERS, device=DEVICE
            )
        ) * noise_std

        precoders = {
            "MRT": mrt_precoder(H),
            "ZF": zf_precoder(H)
        }

        for method, W in precoders.items():

            # Effective channel: H W
            effective_channel = torch.bmm(H, W)

            # Transmit from all antennas.
            transmitted = torch.bmm(
                W, symbols.unsqueeze(-1)
            ).squeeze(-1)

            # Received signal: H W s + n
            received = (
                torch.bmm(
                    H, transmitted.unsqueeze(-1)
                ).squeeze(-1)
                + noise
            )

            # Desired channel coefficient for each user.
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

            # Measure inter-user interference.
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

    return output


# ------------------------------------------------------------
# Run all antenna configurations
# ------------------------------------------------------------

results = {
    num_tx: {
        "MRT": [],
        "ZF": [],
        "MRT_INTERFERENCE": [],
        "ZF_INTERFERENCE": []
    }
    for num_tx in ANTENNA_CONFIGS
}

start = time.time()

for num_tx in ANTENNA_CONFIGS:

    print("\n" + "#" * 72)
    print(f" BASE STATION ANTENNAS: {num_tx}")
    print("#" * 72)

    for snr in SNR_DB:

        output = simulate(num_tx, snr)

        for method in ["MRT", "ZF"]:

            ber = output[method]["ber"]
            errors = output[method]["errors"]
            ratio = output[method]["interference_ratio"]

            results[num_tx][method].append(ber)

            results[num_tx][method + "_INTERFERENCE"].append(
                ratio
            )

            print(
                f"{snr:2d} dB | {method:3s} | "
                f"BER: {ber:.6e} | "
                f"Errors: {errors:7d} | "
                f"Interference ratio: {ratio:.6e}"
            )


# ------------------------------------------------------------
# Plot 1: MRT antenna scaling
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

for num_tx in ANTENNA_CONFIGS:

    values = results[num_tx]["MRT"]

    plt.semilogy(
        SNR_DB,
        [max(v, 0.5 / (NUM_BLOCKS * NUM_USERS * 2))
         for v in values],
        marker="o",
        label=f"{num_tx} antennas"
    )

plt.xlabel("SNR (dB)")
plt.ylabel("Bit Error Rate")
plt.title("Massive MIMO: MRT Antenna Scaling")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/massive_mimo_mrt.png",
    dpi=200
)
plt.close()


# ------------------------------------------------------------
# Plot 2: ZF antenna scaling
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

for num_tx in ANTENNA_CONFIGS:

    values = results[num_tx]["ZF"]

    plt.semilogy(
        SNR_DB,
        [max(v, 0.5 / (NUM_BLOCKS * NUM_USERS * 2))
         for v in values],
        marker="s",
        label=f"{num_tx} antennas"
    )

plt.xlabel("SNR (dB)")
plt.ylabel("Bit Error Rate")
plt.title("Massive MIMO: ZF Antenna Scaling")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/massive_mimo_zf.png",
    dpi=200
)
plt.close()


# ------------------------------------------------------------
# Plot 3: Interference comparison at 8 dB
# ------------------------------------------------------------

snr_index = SNR_DB.index(8)

plt.figure(figsize=(10, 6))

mrt_interference = [
    results[n]["MRT_INTERFERENCE"][snr_index]
    for n in ANTENNA_CONFIGS
]

zf_interference = [
    results[n]["ZF_INTERFERENCE"][snr_index]
    for n in ANTENNA_CONFIGS
]

plt.semilogy(
    ANTENNA_CONFIGS,
    mrt_interference,
    marker="o",
    label="MRT"
)

plt.semilogy(
    ANTENNA_CONFIGS,
    zf_interference,
    marker="s",
    label="ZF"
)

plt.xlabel("Number of Transmit Antennas")
plt.ylabel("Interference / Desired Power")
plt.title("Interference vs Antenna Count at 8 dB")
plt.xticks(ANTENNA_CONFIGS)
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/massive_mimo_interference.png",
    dpi=200
)
plt.close()


# ------------------------------------------------------------
# Summary at 8 dB
# ------------------------------------------------------------

print("\n" + "=" * 72)
print(" MASSIVE MIMO SUMMARY AT 8 dB")
print("=" * 72)

for num_tx in ANTENNA_CONFIGS:

    mrt = results[num_tx]["MRT"][snr_index]
    zf = results[num_tx]["ZF"][snr_index]

    print(
        f"{num_tx:2d} antennas | "
        f"MRT BER: {mrt:.6e} | "
        f"ZF BER: {zf:.6e}"
    )

print("\nGraphs saved:")
print("outputs/massive_mimo_mrt.png")
print("outputs/massive_mimo_zf.png")
print("outputs/massive_mimo_interference.png")

print(f"\nExecution time: {time.time() - start:.2f} seconds")
print("GPU:", torch.cuda.get_device_name(0))
