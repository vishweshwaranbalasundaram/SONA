
import os
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# EXPERIMENT 16: WIRELESS CHANNEL DATASET GENERATION
# ============================================================

DEVICE = (
    f"cuda:{torch.cuda.current_device()}"
    if torch.cuda.is_available()
    else "cpu"
)

torch.manual_seed(42)
np.random.seed(42)

# -------------------- CONFIGURATION -------------------------

TOTAL_SAMPLES = 30_000
BATCH_SIZE = 1_000
BITS_PER_PACKET = 512

SNR_MIN_DB = -2.0
SNR_MAX_DB = 24.0

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CSV_PATH = os.path.join(
    OUTPUT_DIR,
    "wireless_channel_dataset.csv"
)

PLOT_PATH = os.path.join(
    OUTPUT_DIR,
    "dataset_ber_distribution.png"
)

FEATURE_COLUMNS = [
    "snr_db",
    "noise_variance",
    "pilot_gain_db",
    "pilot_phase_rad",
    "estimated_snr_db"
]

CSV_COLUMNS = FEATURE_COLUMNS + [
    "actual_ber",
    "quality_label"
]

print("=" * 68)
print("EXPERIMENT 16: WIRELESS CHANNEL DATASET GENERATION")
print("=" * 68)

print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name())

print("Total samples:", TOTAL_SAMPLES)
print("Bits per packet:", BITS_PER_PACKET)
print("SNR range:", SNR_MIN_DB, "to", SNR_MAX_DB, "dB")


# -------------------- QPSK MODULATION -----------------------

def qpsk_modulate(bits):

    real = 1.0 - 2.0 * bits[:, :, 0].float()
    imag = 1.0 - 2.0 * bits[:, :, 1].float()

    return torch.complex(real, imag) / np.sqrt(2.0)


def qpsk_demodulate(symbols):

    bit_real = (symbols.real < 0).long()
    bit_imag = (symbols.imag < 0).long()

    return torch.stack(
        [bit_real, bit_imag],
        dim=-1
    )


# -------------------- DATA GENERATION ----------------------

def generate_batch(batch_size):

    # Random SNR for each transmission packet.
    snr_db = (
        torch.rand(batch_size, device=DEVICE)
        * (SNR_MAX_DB - SNR_MIN_DB)
        + SNR_MIN_DB
    )

    snr_linear = 10.0 ** (snr_db / 10.0)

    # Unit-power QPSK signal, so noise variance = 1/SNR.
    noise_variance = 1.0 / snr_linear

    # One complex Rayleigh fading coefficient per packet.
    channel_real = torch.randn(
        batch_size, 1, device=DEVICE
    )

    channel_imag = torch.randn(
        batch_size, 1, device=DEVICE
    )

    channel = torch.complex(
        channel_real,
        channel_imag
    ) / np.sqrt(2.0)

    # Generate random information bits.
    bits = torch.randint(
        0,
        2,
        (batch_size, BITS_PER_PACKET // 2, 2),
        device=DEVICE
    )

    transmitted_symbols = qpsk_modulate(bits)

    # Known pilot symbol is 1 + 0j.
    pilot_noise = torch.complex(
        torch.randn(batch_size, 1, device=DEVICE),
        torch.randn(batch_size, 1, device=DEVICE)
    ) * torch.sqrt(noise_variance[:, None] / 2.0)

    received_pilot = channel + pilot_noise

    # Least Squares channel estimate.
    estimated_channel = received_pilot

    # Transmit QPSK through the fading channel.
    data_noise = torch.complex(
        torch.randn(
            batch_size,
            BITS_PER_PACKET // 2,
            device=DEVICE
        ),
        torch.randn(
            batch_size,
            BITS_PER_PACKET // 2,
            device=DEVICE
        )
    ) * torch.sqrt(noise_variance[:, None] / 2.0)

    received_symbols = (
        channel * transmitted_symbols + data_noise
    )

    # Scalar MMSE equalization.
    equalized_symbols = (
        estimated_channel.conj() * received_symbols
    ) / (
        estimated_channel.abs().square()
        + noise_variance[:, None]
    )

    # Recover bits.
    recovered_bits = qpsk_demodulate(
        equalized_symbols
    )

    # Actual packet BER.
    errors = (
        recovered_bits != bits
    ).sum(dim=(1, 2))

    actual_ber = (
        errors.float() / BITS_PER_PACKET
    )

    # ---------------- FEATURE ENGINEERING ------------------

    pilot_gain_db = 10.0 * torch.log10(
        estimated_channel.abs().squeeze(1).square()
        + 1e-12
    )

    pilot_phase_rad = torch.angle(
        estimated_channel.squeeze(1)
    )

    estimated_snr_db = 10.0 * torch.log10(
        (
            estimated_channel.abs().squeeze(1).square()
            + 1e-12
        )
        / noise_variance
    )

    # Quality labels based on measured packet BER.
    quality_label = torch.where(
        actual_ber <= 0.01,
        torch.zeros_like(errors),
        torch.where(
            actual_ber <= 0.10,
            torch.ones_like(errors),
            torch.full_like(errors, 2)
        )
    )

    return {
        "snr_db": snr_db,
        "noise_variance": noise_variance,
        "pilot_gain_db": pilot_gain_db,
        "pilot_phase_rad": pilot_phase_rad,
        "estimated_snr_db": estimated_snr_db,
        "actual_ber": actual_ber,
        "quality_label": quality_label
    }


# -------------------- CREATE CSV DATASET -------------------

def generate_dataset():

    class_names = {
        0: "Good",
        1: "Moderate",
        2: "Poor"
    }

    class_counts = {
        "Good": 0,
        "Moderate": 0,
        "Poor": 0
    }

    all_ber = []

    samples_written = 0

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=CSV_COLUMNS
        )

        writer.writeheader()

        while samples_written < TOTAL_SAMPLES:

            current_batch = min(
                BATCH_SIZE,
                TOTAL_SAMPLES - samples_written
            )

            batch = generate_batch(current_batch)

            # Move only generated results to CPU for CSV writing.
            cpu_data = {
                key: value.detach().cpu().numpy()
                for key, value in batch.items()
            }

            for i in range(current_batch):

                label_id = int(
                    cpu_data["quality_label"][i]
                )

                label = class_names[label_id]

                writer.writerow({
                    "snr_db": float(cpu_data["snr_db"][i]),
                    "noise_variance": float(
                        cpu_data["noise_variance"][i]
                    ),
                    "pilot_gain_db": float(
                        cpu_data["pilot_gain_db"][i]
                    ),
                    "pilot_phase_rad": float(
                        cpu_data["pilot_phase_rad"][i]
                    ),
                    "estimated_snr_db": float(
                        cpu_data["estimated_snr_db"][i]
                    ),
                    "actual_ber": float(
                        cpu_data["actual_ber"][i]
                    ),
                    "quality_label": label
                })

                class_counts[label] += 1

            all_ber.extend(
                cpu_data["actual_ber"].tolist()
            )

            samples_written += current_batch

            print(
                f"Generated {samples_written:,} "
                f"/ {TOTAL_SAMPLES:,} samples"
            )

    return class_counts, np.array(all_ber)


# -------------------- DATASET ANALYSIS ---------------------

def analyze_dataset(class_counts, ber_values):

    print("\n" + "=" * 68)
    print("DATASET GENERATION SUMMARY")
    print("=" * 68)

    print("CSV file:", CSV_PATH)
    print("Total samples:", len(ber_values))

    print("\nQuality class distribution:")

    for label, count in class_counts.items():

        percentage = (
            count / len(ber_values)
        ) * 100.0

        print(
            f"{label:10s}: {count:7,d} "
            f"({percentage:6.2f}%)"
        )

    print("\nBER statistics:")

    print(f"Minimum BER: {ber_values.min():.6e}")
    print(f"Maximum BER: {ber_values.max():.6e}")
    print(f"Average BER: {ber_values.mean():.6e}")
    print(f"Median BER:  {np.median(ber_values):.6e}")

    plt.figure(figsize=(10, 6))

    plt.hist(
        ber_values,
        bins=50,
        edgecolor="black"
    )

    plt.xlabel("Actual Packet BER")
    plt.ylabel("Number of Samples")
    plt.title("Wireless Channel Dataset: BER Distribution")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOT_PATH,
        dpi=200
    )

    plt.close()

    print("\nGraph saved:", PLOT_PATH)


# -------------------- EXECUTION ----------------------------

if __name__ == "__main__":

    class_counts, ber_values = generate_dataset()

    analyze_dataset(
        class_counts,
        ber_values
    )

    print("\n" + "=" * 68)
    print("EXPERIMENT 16 COMPLETED SUCCESSFULLY")
    print("=" * 68)
