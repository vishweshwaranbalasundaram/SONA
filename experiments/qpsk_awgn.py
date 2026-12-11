import csv
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import numpy as np
import sionna as sn

# Reproducible experiment
torch.manual_seed(42)
sn.phy.config.seed = 42

# Select GPU when available
device = "cuda" if torch.cuda.is_available() else "cpu"
print("=" * 55)
print("EXPERIMENT 01: QPSK over AWGN")
print("=" * 55)
print("Sionna:", sn.__version__)
print("Device:", device)

# QPSK configuration
NUM_BITS_PER_SYMBOL = 2
BATCH_SIZE = 100
BLOCK_LENGTH = 1000
EBNO_VALUES = [0, 2, 4, 6, 8, 10]

# Sionna PHY components
binary_source = sn.phy.mapping.BinarySource()
mapper = sn.phy.mapping.Mapper("qam", NUM_BITS_PER_SYMBOL)
channel = sn.phy.channel.AWGN()
demapper = sn.phy.mapping.Demapper(
    "app", "qam", NUM_BITS_PER_SYMBOL
)

# Simulate different Eb/N0 values
print("\nEb/N0 (dB) | BER")
print("-" * 30)
results = []
for ebno_db in EBNO_VALUES:

    # Calculate noise variance
    noise_variance = sn.phy.utils.ebnodb2no(
        ebno_db=ebno_db,
        num_bits_per_symbol=NUM_BITS_PER_SYMBOL,
        coderate=1.0
    )

    # Generate information bits
    bits = binary_source([BATCH_SIZE, BLOCK_LENGTH])

    # Transmitter: bits -> QPSK symbols
    symbols = mapper(bits)

    # Channel: transmit through AWGN
    received = channel(symbols, noise_variance)

    # Receiver: soft demapping
    llr = demapper(received, noise_variance)

    # Hard decisions (positive LLR means bit 1)
    detected_bits = (llr > 0).float()

    # Calculate bit error rate
    errors = torch.sum(bits != detected_bits).item()
    total_bits = bits.numel()
    ber = errors / total_bits
    results.append({
    "ebno_db": ebno_db,
    "errors": errors,
    "total_bits": total_bits,
    "ber": ber
})
    print(f"{ebno_db:10} | {ber:.6f}")

# Create results directory
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

# Save CSV
csv_path = output_dir / "qpsk_awgn_results.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["ebno_db", "errors", "total_bits", "ber"]
    )
    writer.writeheader()
    writer.writerows(results)

# Plot BER
ebno = [r["ebno_db"] for r in results]
ber_values = [r["ber"] for r in results]

plt.figure(figsize=(9, 6))
plt.semilogy(ebno, ber_values, "o-", label="QPSK simulation")
plt.xlabel("Eb/N0 (dB)")
plt.ylabel("Bit Error Rate (BER)")
plt.title("QPSK over AWGN Channel")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()

plt.savefig(output_dir / "qpsk_awgn_ber.png", dpi=300)
plt.show()

print("\nExperiment completed!")
print("CSV:", csv_path)
print("Graph:", output_dir / "qpsk_awgn_ber.png")
