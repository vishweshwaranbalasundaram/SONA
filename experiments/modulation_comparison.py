
import torch
import matplotlib.pyplot as plt
from pathlib import Path

from sionna.phy.mapping import Mapper, Demapper
from sionna.phy.channel import AWGN

# ---------------------------------
# 1. CONFIGURATION
# ---------------------------------

DEVICE = (
    f"cuda:{torch.cuda.current_device()}"
    if torch.cuda.is_available()
    else "cpu"
)

NUM_BITS = 80000

EBNO_DB = [-2, 0, 2, 4, 6, 8, 10, 12, 14]

MODULATIONS = {
    "BPSK": ("pam", 1),
    "QPSK": ("qam", 2),
    "16-QAM": ("qam", 4),
}

torch.manual_seed(42)

print("=" * 55)
print("NVIDIA SIONNA - MODULATION COMPARISON")
print("=" * 55)
print("Device:", DEVICE)
print("PyTorch:", torch.__version__)

# ---------------------------------
# 2. CHANNEL
# ---------------------------------

channel = AWGN(device=DEVICE)

# ---------------------------------
# 3. SIMULATION FUNCTION
# ---------------------------------

def simulate(modulation_name, constellation_type, bits_per_symbol):

    mapper = Mapper(
        constellation_type,
        bits_per_symbol,
        device=DEVICE
    )

    demapper = Demapper(
        "app",
        constellation_type,
        bits_per_symbol,
        hard_out=True,
        device=DEVICE
    )

    ber_values = []

    for ebno in EBNO_DB:

        # Generate random binary data
        bits = torch.randint(
            0, 2,
            (1, NUM_BITS),
            dtype=torch.float32,
            device=DEVICE
        )

        # Transmitter: bits -> symbols
        symbols = mapper(bits)

        # Calculate noise variance for unit-energy
        # constellation and uncoded transmission
        ebno_linear = 10 ** (ebno / 10)
        noise_variance = 1.0 / (
            bits_per_symbol * ebno_linear
        )

        # Wireless channel
        received = channel(symbols, noise_variance)

        # Receiver: symbols -> estimated bits
        estimated_bits = demapper(
            received,
            noise_variance
        )

        # Calculate bit errors
        errors = torch.sum(bits != estimated_bits).item()

        ber = errors / NUM_BITS
        ber_values.append(ber)

        print(
            f"{modulation_name:7s} | "
            f"Eb/N0: {ebno:>3} dB | "
            f"Errors: {int(errors):>6} | "
            f"BER: {ber:.6e}"
        )

    return ber_values


# ---------------------------------
# 4. RUN ALL MODULATIONS
# ---------------------------------

results = {}

for name, (constellation, bits_per_symbol) in MODULATIONS.items():

    print(f"\nTesting {name}...")

    results[name] = simulate(
        name,
        constellation,
        bits_per_symbol
    )


# ---------------------------------
# 5. VISUALIZE BER
# ---------------------------------

plt.figure(figsize=(10, 6))

for name, ber_values in results.items():

    # Avoid zero values on logarithmic graph
    plot_values = [
        max(value, 0.5 / NUM_BITS)
        for value in ber_values
    ]

    plt.semilogy(
        EBNO_DB,
        plot_values,
        marker="o",
        linewidth=2,
        label=name
    )

plt.xlabel("Eb/N0 (dB)")
plt.ylabel("Bit Error Rate (BER)")
plt.title("BPSK vs QPSK vs 16-QAM")

plt.grid(True, which="both", linestyle="--")
plt.legend()
plt.tight_layout()

# Save output
Path("outputs").mkdir(exist_ok=True)

plt.savefig(
    "outputs/modulation_comparison.png",
    dpi=200
)

print("\nExperiment completed!")
print("Graph saved: outputs/modulation_comparison.png")

plt.show()
