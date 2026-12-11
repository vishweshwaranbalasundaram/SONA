
"""
================================================================
NVIDIA_SONA
EXPERIMENT 22: INTELLIGENT ADAPTIVE MODULATION
================================================================

Objective:
Build a confidence-aware AI transmission controller.

Compare:
    1. Fixed BPSK
    2. Fixed QPSK
    3. Fixed 16-QAM
    4. AI-adaptive BPSK / QPSK / 16-QAM

AI inputs:
    SNR
    Pilot channel gain
    Pilot phase sine
    Pilot phase cosine

AI classes:
    0 = Good
    1 = Moderate
    2 = Poor

Controller:
    Good + confident + strong estimated SNR -> 16-QAM
    Suitable estimated SNR                  -> QPSK
    Weak or uncertain channel                -> BPSK

Target BER: 1%

Channel:
    Single-tap Rayleigh fading + complex AWGN

Receiver:
    Noisy pilot-based LS channel estimation
    MMSE equalization
    Minimum-distance demodulation

This is an educational research simulation, not a complete
3GPP-compliant 5G/6G physical-layer implementation.
================================================================
"""

from pathlib import Path
import csv

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import joblib


# ================================================================
# 1. CONFIGURATION
# ================================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = OUTPUT_DIR / "wireless_neural_network.pth"
SCALER_PATH = OUTPUT_DIR / "wireless_feature_scaler.joblib"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

NUM_PACKETS = 1000
BITS_PER_PACKET = 512

SNR_VALUES = [0, 6, 12, 18, 24]

TARGET_BER = 0.01

# Confidence and estimated-SNR thresholds.
CONFIDENCE_16QAM = 0.80
CONFIDENCE_QPSK = 0.60

MIN_SNR_QPSK_DB = 7.0
MIN_SNR_16QAM_DB = 13.0

RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ================================================================
# 2. DISPLAY CONFIGURATION
# ================================================================

print("\n" + "=" * 75)
print("       EXPERIMENT 22: INTELLIGENT ADAPTIVE MODULATION")
print("=" * 75)

print("\nSYSTEM CONFIGURATION")
print("-" * 75)

print("Device                  :", DEVICE)

if torch.cuda.is_available():
    print("GPU                     :", torch.cuda.get_device_name(0))

print("Packets per SNR         :", NUM_PACKETS)
print("Bits per packet         :", BITS_PER_PACKET)
print("SNR values              :", SNR_VALUES)
print("Target BER              :", TARGET_BER)
print("16-QAM confidence limit :", CONFIDENCE_16QAM)
print("QPSK confidence limit   :", CONFIDENCE_QPSK)

print("QPSK estimated SNR limit:", MIN_SNR_QPSK_DB, "dB")
print("16-QAM estimated SNR    :", MIN_SNR_16QAM_DB, "dB")


# ================================================================
# 3. CHECK MODEL FILES
# ================================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

if not SCALER_PATH.exists():
    raise FileNotFoundError(
        f"Feature scaler not found: {SCALER_PATH}"
    )


# ================================================================
# 4. NEURAL NETWORK ARCHITECTURE
# ================================================================

class WirelessQualityNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3)
        )

    def forward(self, x):
        return self.network(x)


# ================================================================
# 5. LOAD TRAINED AI MODEL
# ================================================================

print("\nLOADING TRAINED AI MODEL")
print("-" * 75)

model = WirelessQualityNN().to(DEVICE)

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

scaler = joblib.load(SCALER_PATH)

print("Neural network loaded successfully.")
print("Feature scaler loaded successfully.")
print("Inference device:", DEVICE)


# ================================================================
# 6. MODULATION CONFIGURATION
# ================================================================

BITS_PER_SYMBOL = {
    "BPSK": 1,
    "QPSK": 2,
    "16QAM": 4
}


# ================================================================
# 7. CREATE CONSTELLATIONS
# ================================================================

def create_constellation(modulation):

    """
    Create unit-average-energy Gray-coded constellations.

    Bit labels are stored in most-significant-bit-first order.
    """

    if modulation == "BPSK":

        points = [
            1 + 0j,
            -1 + 0j
        ]

        labels = [
            [0],
            [1]
        ]

    elif modulation == "QPSK":

        points = [
            (1 + 1j) / np.sqrt(2),
            (1 - 1j) / np.sqrt(2),
            (-1 + 1j) / np.sqrt(2),
            (-1 - 1j) / np.sqrt(2)
        ]

        labels = [
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1]
        ]

    elif modulation == "16QAM":

        levels = {
            (0, 0): -3,
            (0, 1): -1,
            (1, 1): 1,
            (1, 0): 3
        }

        points = []
        labels = []

        for index in range(16):

            bits = [
                (index >> 3) & 1,
                (index >> 2) & 1,
                (index >> 1) & 1,
                index & 1
            ]

            i_value = levels[tuple(bits[:2])]
            q_value = levels[tuple(bits[2:])]

            symbol = complex(
                i_value,
                q_value
            ) / np.sqrt(10)

            points.append(symbol)
            labels.append(bits)

    else:

        raise ValueError(
            f"Unknown modulation: {modulation}"
        )

    constellation = torch.tensor(
        points,
        dtype=torch.complex64,
        device=DEVICE
    )

    bit_labels = torch.tensor(
        labels,
        dtype=torch.int64,
        device=DEVICE
    )

    return constellation, bit_labels


CONSTELLATIONS = {
    modulation: create_constellation(modulation)
    for modulation in ["BPSK", "QPSK", "16QAM"]
}


# ================================================================
# 8. MODULATION
# ================================================================

def modulate(bits, modulation):

    bits_per_symbol = BITS_PER_SYMBOL[modulation]

    constellation, _ = CONSTELLATIONS[modulation]

    grouped_bits = bits.reshape(
        bits.shape[0],
        -1,
        bits_per_symbol
    )

    weights = 2 ** torch.arange(
        bits_per_symbol - 1,
        -1,
        -1,
        device=DEVICE
    )

    indices = torch.sum(
        grouped_bits * weights,
        dim=-1
    ).long()

    return constellation[indices]


# ================================================================
# 9. DEMODULATION
# ================================================================

def demodulate(received_symbols, modulation):

    constellation, bit_labels = CONSTELLATIONS[modulation]

    distances = torch.abs(
        received_symbols.unsqueeze(-1) - constellation
    ) ** 2

    detected_indices = torch.argmin(
        distances,
        dim=-1
    )

    decoded_bits = bit_labels[detected_indices]

    return decoded_bits.reshape(
        received_symbols.shape[0],
        -1
    )


# ================================================================
# 10. COMPLEX GAUSSIAN GENERATOR
# ================================================================

def complex_gaussian(shape):

    real = torch.randn(
        shape,
        device=DEVICE
    )

    imag = torch.randn(
        shape,
        device=DEVICE
    )

    return torch.complex(
        real,
        imag
    ) / np.sqrt(2)


# ================================================================
# 11. RAYLEIGH CHANNEL
# ================================================================

def generate_channel(num_packets):

    """
    Single-tap Rayleigh channel.

    h ~ CN(0,1)
    """

    return complex_gaussian(
        (num_packets,)
    )


# ================================================================
# 12. GENERATE SHARED PILOT OBSERVATIONS
# ================================================================

def estimate_channel(channel, snr_db):

    """
    Use one known pilot per packet.

    LS estimation:
        h_hat = y_pilot / x_pilot

    All four transmission systems use the same channel
    estimate for each packet.
    """

    gamma = 10 ** (snr_db / 10.0)

    pilot_noise_variance = 1.0 / (2.0 * gamma)

    pilot = torch.ones(
        channel.shape,
        dtype=torch.complex64,
        device=DEVICE
    )

    noise = complex_gaussian(
        channel.shape
    )

    received_pilot = (
        channel * pilot
        + np.sqrt(pilot_noise_variance) * noise
    )

    return received_pilot / pilot


# ================================================================
# 13. AI CHANNEL QUALITY PREDICTION
# ================================================================

def predict_channel_quality(channel_estimate, snr_db):

    """
    Feature order matches the trained Experiment 19 model.
    """

    pilot_gain_db = (
        20.0
        * torch.log10(
            torch.abs(channel_estimate).clamp_min(1e-8)
        )
    )

    pilot_phase = torch.angle(
        channel_estimate
    )

    features = torch.stack(
        [
            torch.full_like(
                pilot_gain_db,
                float(snr_db)
            ),
            pilot_gain_db,
            torch.sin(pilot_phase),
            torch.cos(pilot_phase)
        ],
        dim=1
    )

    scaled_features = scaler.transform(
        features.detach().cpu().numpy()
    )

    scaled_tensor = torch.tensor(
        scaled_features,
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():

        logits = model(scaled_tensor)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predicted_classes = torch.argmax(
            probabilities,
            dim=1
        )

        confidence = torch.max(
            probabilities,
            dim=1
        ).values

    return predicted_classes, confidence, probabilities


# ================================================================
# 14. INTELLIGENT MODULATION CONTROLLER
# ================================================================

def select_modulation(
    predicted_classes,
    confidence,
    channel_estimate,
    snr_db
):

    """
    Confidence-aware and estimated-SNR-aware controller.

    Good + confident + strong channel:
        16-QAM

    Suitable channel and sufficient confidence:
        QPSK

    Otherwise:
        BPSK

    The thresholds are engineering policy settings.
    They are not mathematically guaranteed BER limits.
    """

    estimated_channel_gain_db = (
        20.0
        * torch.log10(
            torch.abs(channel_estimate).clamp_min(1e-8)
        )
    )

    estimated_effective_snr_db = (
        snr_db + estimated_channel_gain_db
    )

    selected_modulation = torch.full(
        predicted_classes.shape,
        0,
        dtype=torch.int64,
        device=DEVICE
    )

    # Encoding:
    # 0 = BPSK
    # 1 = QPSK
    # 2 = 16-QAM

    good_and_confident = (
        (predicted_classes == 0)
        & (confidence >= CONFIDENCE_16QAM)
        & (estimated_effective_snr_db >= MIN_SNR_16QAM_DB)
    )

    suitable_for_qpsk = (
        (predicted_classes != 2)
        & (confidence >= CONFIDENCE_QPSK)
        & (estimated_effective_snr_db >= MIN_SNR_QPSK_DB)
    )

    selected_modulation[suitable_for_qpsk] = 1

    selected_modulation[good_and_confident] = 2

    return selected_modulation, estimated_effective_snr_db


# ================================================================
# 15. TRANSMIT AND RECEIVE
# ================================================================

def transmit_and_receive(
    bits,
    channel,
    channel_estimate,
    noise_bank,
    modulation,
    snr_db
):

    """
    Use shared channel, pilot estimate and common noise samples
    for a fairer comparison between modulation strategies.
    """

    bits_per_symbol = BITS_PER_SYMBOL[modulation]

    gamma = 10 ** (snr_db / 10.0)

    noise_variance = (
        1.0 / (bits_per_symbol * gamma)
    )

    transmitted = modulate(
        bits,
        modulation
    )

    num_symbols = transmitted.shape[1]

    # Use the same underlying standardized noise samples
    # across the compared strategies.
    noise = noise_bank[:, :num_symbols]

    received = (
        channel.unsqueeze(1) * transmitted
        + np.sqrt(noise_variance) * noise
    )

    # MMSE equalization using the estimated channel.
    h_est = channel_estimate.unsqueeze(1)

    equalized = (
        received * torch.conj(h_est)
    ) / (
        torch.abs(h_est) ** 2
        + noise_variance
    )

    decoded = demodulate(
        equalized,
        modulation
    )

    errors_per_packet = torch.sum(
        decoded != bits,
        dim=1
    )

    return {
        "errors": int(torch.sum(errors_per_packet).item()),
        "bits": int(bits.numel()),
        "packet_errors": int(
            torch.sum(errors_per_packet > 0).item()
        ),
        "packets": int(bits.shape[0]),
        "symbols": int(transmitted.numel())
    }


# ================================================================
# 16. CALCULATE METRICS
# ================================================================

def calculate_metrics(result):

    ber = (
        result["errors"] / result["bits"]
        if result["bits"] > 0
        else 0.0
    )

    per = (
        result["packet_errors"] / result["packets"]
        if result["packets"] > 0
        else 0.0
    )

    throughput = (
        (result["bits"] - result["errors"])
        / result["symbols"]
        if result["symbols"] > 0
        else 0.0
    )

    return {
        "ber": ber,
        "per": per,
        "throughput": throughput
    }


# ================================================================
# 17. RUN ONE SNR EXPERIMENT
# ================================================================

def run_experiment(snr_db):

    print("\n" + "=" * 75)
    print(f"RUNNING EXPERIMENT AT {snr_db} dB")
    print("=" * 75)

    # ------------------------------------------------------------
    # Generate shared information bits and channel
    # ------------------------------------------------------------

    bits = torch.randint(
        0,
        2,
        (NUM_PACKETS, BITS_PER_PACKET),
        device=DEVICE
    )

    channel = generate_channel(
        NUM_PACKETS
    )

    channel_estimate = estimate_channel(
        channel,
        snr_db
    )

    # Common standardized noise bank.
    # Each modulation uses the required number of its initial
    # noise samples, with the correct noise variance.
    noise_bank = complex_gaussian(
        (NUM_PACKETS, BITS_PER_PACKET)
    )

    # ------------------------------------------------------------
    # AI prediction and modulation decision
    # ------------------------------------------------------------

    predicted_classes, confidence, probabilities = (
        predict_channel_quality(
            channel_estimate,
            snr_db
        )
    )

    selected_modulation, estimated_snr = select_modulation(
        predicted_classes,
        confidence,
        channel_estimate,
        snr_db
    )

    # ------------------------------------------------------------
    # Evaluate fixed modulation schemes
    # ------------------------------------------------------------

    results = {}

    for modulation in ["BPSK", "QPSK", "16QAM"]:

        raw = transmit_and_receive(
            bits,
            channel,
            channel_estimate,
            noise_bank,
            modulation,
            snr_db
        )

        results[modulation] = calculate_metrics(raw)

    # ------------------------------------------------------------
    # Evaluate AI-adaptive transmission
    # ------------------------------------------------------------

    adaptive_raw = {
        "errors": 0,
        "bits": 0,
        "packet_errors": 0,
        "packets": 0,
        "symbols": 0
    }

    modulation_counts = {
        "BPSK": 0,
        "QPSK": 0,
        "16QAM": 0
    }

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

    for class_id, class_name in class_names.items():

        class_counts[class_name] = int(
            torch.sum(predicted_classes == class_id).item()
        )

    modulation_map = {
        0: "BPSK",
        1: "QPSK",
        2: "16QAM"
    }

    for modulation_id, modulation in modulation_map.items():

        selected_indices = torch.where(
            selected_modulation == modulation_id
        )[0]

        count = selected_indices.numel()

        modulation_counts[modulation] = count

        if count == 0:
            continue

        group_result = transmit_and_receive(
            bits[selected_indices],
            channel[selected_indices],
            channel_estimate[selected_indices],
            noise_bank[selected_indices],
            modulation,
            snr_db
        )

        for key in adaptive_raw:
            adaptive_raw[key] += group_result[key]

    results["AI-Adaptive"] = calculate_metrics(
        adaptive_raw
    )

    # ------------------------------------------------------------
    # Additional statistics
    # ------------------------------------------------------------

    mean_confidence = float(
        torch.mean(confidence).item()
    )

    average_estimated_snr = float(
        torch.mean(estimated_snr).item()
    )

    target_met = (
        results["AI-Adaptive"]["ber"] <= TARGET_BER
    )

    # ------------------------------------------------------------
    # DISPLAY RESULTS
    # ------------------------------------------------------------

    print("\nFIXED MODULATION RESULTS")

    for modulation in ["BPSK", "QPSK", "16QAM"]:

        item = results[modulation]

        print(
            f"{modulation:8s} | "
            f"BER: {item['ber']:.6e} | "
            f"PER: {item['per']:.4f} | "
            f"Throughput: {item['throughput']:.4f}"
        )

    print("\nAI-ADAPTIVE RESULTS")

    item = results["AI-Adaptive"]

    print(f"BER                 : {item['ber']:.6e}")
    print(f"Packet Error Rate   : {item['per']:.6f}")
    print(f"Throughput          : {item['throughput']:.6f}")

    print("\nAI PREDICTIONS")

    for name, count in class_counts.items():
        print(f"{name:12s}: {count}")

    print("\nCONTROLLER MODULATION SELECTION")

    for name, count in modulation_counts.items():
        print(f"{name:8s}: {count}")

    print("\nCONTROLLER STATISTICS")

    print(f"Mean confidence      : {mean_confidence:.4f}")
    print(f"Mean estimated SNR   : {average_estimated_snr:.3f} dB")

    print(
        "Target BER status    :",
        "MET" if target_met else "NOT MET"
    )

    # ------------------------------------------------------------
    # RETURN RESULT ROW
    # ------------------------------------------------------------

    row = {
        "snr_db": snr_db,
        "target_ber": TARGET_BER,
        "fixed_bpsk_ber": results["BPSK"]["ber"],
        "fixed_qpsk_ber": results["QPSK"]["ber"],
        "fixed_16qam_ber": results["16QAM"]["ber"],
        "adaptive_ber": results["AI-Adaptive"]["ber"],
        "fixed_bpsk_per": results["BPSK"]["per"],
        "fixed_qpsk_per": results["QPSK"]["per"],
        "fixed_16qam_per": results["16QAM"]["per"],
        "adaptive_per": results["AI-Adaptive"]["per"],
        "fixed_bpsk_throughput": results["BPSK"]["throughput"],
        "fixed_qpsk_throughput": results["QPSK"]["throughput"],
        "fixed_16qam_throughput": results["16QAM"]["throughput"],
        "adaptive_throughput": results["AI-Adaptive"]["throughput"],
        "predicted_good": class_counts["Good"],
        "predicted_moderate": class_counts["Moderate"],
        "predicted_poor": class_counts["Poor"],
        "selected_bpsk": modulation_counts["BPSK"],
        "selected_qpsk": modulation_counts["QPSK"],
        "selected_16qam": modulation_counts["16QAM"],
        "mean_confidence": mean_confidence,
        "mean_estimated_snr_db": average_estimated_snr,
        "target_ber_met": target_met
    }

    return row


# ================================================================
# 18. SAVE CSV RESULTS
# ================================================================

def save_results(results):

    csv_path = (
        OUTPUT_DIR
        / "intelligent_adaptive_results.csv"
    )

    with open(
        csv_path,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nCSV SAVED:")
    print(csv_path)


# ================================================================
# 19. BER GRAPH
# ================================================================

def plot_ber(results):

    snr = [r["snr_db"] for r in results]

    plt.figure(figsize=(10, 6))

    series = [
        ("fixed_bpsk_ber", "Fixed BPSK"),
        ("fixed_qpsk_ber", "Fixed QPSK"),
        ("fixed_16qam_ber", "Fixed 16-QAM"),
        ("adaptive_ber", "AI-Adaptive")
    ]

    for key, label in series:

        values = [
            max(r[key], 1e-7)
            for r in results
        ]

        plt.semilogy(
            snr,
            values,
            marker="o",
            linewidth=2,
            label=label
        )

    plt.axhline(
        TARGET_BER,
        linestyle="--",
        label="Target BER (1%)"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate")
    plt.title("Intelligent Adaptive Modulation: BER Comparison")

    plt.grid(
        True,
        which="both",
        alpha=0.3
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "intelligent_adaptive_ber.png",
        dpi=200
    )

    plt.close()


# ================================================================
# 20. THROUGHPUT GRAPH
# ================================================================

def plot_throughput(results):

    snr = [r["snr_db"] for r in results]

    plt.figure(figsize=(10, 6))

    series = [
        ("fixed_bpsk_throughput", "Fixed BPSK"),
        ("fixed_qpsk_throughput", "Fixed QPSK"),
        ("fixed_16qam_throughput", "Fixed 16-QAM"),
        ("adaptive_throughput", "AI-Adaptive")
    ]

    for key, label in series:

        values = [
            r[key]
            for r in results
        ]

        plt.plot(
            snr,
            values,
            marker="o",
            linewidth=2,
            label=label
        )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Effective Throughput (bits/channel use)")
    plt.title("Intelligent Adaptive Modulation: Throughput")

    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "intelligent_adaptive_throughput.png",
        dpi=200
    )

    plt.close()


# ================================================================
# 21. MODULATION SELECTION GRAPH
# ================================================================

def plot_modulation_selection(results):

    snr = [r["snr_db"] for r in results]

    plt.figure(figsize=(10, 6))

    series = [
        ("selected_bpsk", "BPSK"),
        ("selected_qpsk", "QPSK"),
        ("selected_16qam", "16-QAM")
    ]

    for key, label in series:

        values = [
            r[key]
            for r in results
        ]

        plt.plot(
            snr,
            values,
            marker="o",
            linewidth=2,
            label=label
        )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Number of Packets")
    plt.title("Intelligent Controller: Modulation Selection")

    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "intelligent_modulation_selection.png",
        dpi=200
    )

    plt.close()


# ================================================================
# 22. MAIN EXECUTION
# ================================================================

def main():

    print("\nSTARTING EXPERIMENT 22")

    results = []

    for snr_db in SNR_VALUES:

        row = run_experiment(
            snr_db
        )

        results.append(row)

    # Save CSV.
    save_results(results)

    # Generate graphs.
    print("\nGENERATING PERFORMANCE GRAPHS")

    plot_ber(results)

    plot_throughput(results)

    plot_modulation_selection(results)

    # ------------------------------------------------------------
    # FINAL SUMMARY
    # ------------------------------------------------------------

    print("\n" + "=" * 105)

    print("EXPERIMENT 22 COMPLETED")

    print("=" * 105)

    print(
        f"{'SNR':>6}"
        f"{'BPSK BER':>14}"
        f"{'QPSK BER':>14}"
        f"{'16QAM BER':>14}"
        f"{'AI BER':>14}"
        f"{'AI TP':>12}"
        f"{'Target':>12}"
    )

    print("-" * 105)

    for r in results:

        print(
            f"{r['snr_db']:>6}"
            f"{r['fixed_bpsk_ber']:>14.5e}"
            f"{r['fixed_qpsk_ber']:>14.5e}"
            f"{r['fixed_16qam_ber']:>14.5e}"
            f"{r['adaptive_ber']:>14.5e}"
            f"{r['adaptive_throughput']:>12.4f}"
            f"{'MET' if r['target_ber_met'] else 'MISSED':>12}"
        )

    print("\nGENERATED FILES")

    print("-" * 75)

    print("1. intelligent_adaptive_results.csv")
    print("2. intelligent_adaptive_ber.png")
    print("3. intelligent_adaptive_throughput.png")
    print("4. intelligent_modulation_selection.png")

    print("\nOutput directory:", OUTPUT_DIR)

    print("\nEXPERIMENT 22 FINISHED SUCCESSFULLY")


# ================================================================
# 23. PROGRAM ENTRY POINT
# ================================================================

if __name__ == "__main__":
    main()
