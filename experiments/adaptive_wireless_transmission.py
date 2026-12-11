
"""
===============================================================
NVIDIA_SONA
EXPERIMENT 21: AI-ADAPTIVE WIRELESS TRANSMISSION
===============================================================

Objective:
Compare fixed QPSK transmission against an AI-driven
adaptive modulation system.

AI decisions:
    Good channel     -> 16-QAM
    Moderate channel -> QPSK
    Poor channel     -> BPSK

Wireless channel:
    Single-tap Rayleigh fading + AWGN

Receiver:
    Noisy pilot-based LS channel estimation
    MMSE equalization
    Minimum-distance symbol detection

Metrics:
    BER
    Packet Error Rate
    Effective throughput
    AI modulation selections

Important:
This is an educational wireless simulation, not a complete
3GPP-compliant 5G/6G physical-layer implementation.
===============================================================
"""

from pathlib import Path
import csv

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import joblib


# ===============================================================
# 1. CONFIGURATION
# ===============================================================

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

RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ===============================================================
# 2. DISPLAY CONFIGURATION
# ===============================================================

print("\n" + "=" * 70)
print("       EXPERIMENT 21: AI-ADAPTIVE WIRELESS TRANSMISSION")
print("=" * 70)

print("\nSYSTEM CONFIGURATION")
print("-" * 70)

print("Device             :", DEVICE)

if torch.cuda.is_available():
    print("GPU                :", torch.cuda.get_device_name(0))

print("Packets per SNR    :", NUM_PACKETS)
print("Bits per packet    :", BITS_PER_PACKET)
print("SNR values         :", SNR_VALUES)
print("Output directory   :", OUTPUT_DIR)


# ===============================================================
# 3. CHECK MODEL FILES
# ===============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"\nTrained model not found:\n{MODEL_PATH}"
    )

if not SCALER_PATH.exists():
    raise FileNotFoundError(
        f"\nFeature scaler not found:\n{SCALER_PATH}"
    )


# ===============================================================
# 4. NEURAL NETWORK ARCHITECTURE
# ===============================================================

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


# ===============================================================
# 5. LOAD TRAINED MODEL AND SCALER
# ===============================================================

print("\nLOADING TRAINED AI MODEL")
print("-" * 70)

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
print("Model inference device:", DEVICE)


# ===============================================================
# 6. MODULATION CONFIGURATION
# ===============================================================

BITS_PER_SYMBOL = {

    "BPSK": 1,

    "QPSK": 2,

    "16QAM": 4

}


# ===============================================================
# 7. CREATE MODULATION CONSTELLATIONS
# ===============================================================

def create_constellation(modulation):

    """
    Generate unit-average-energy modulation constellations.

    The bit labels use Gray coding.
    Binary indexing is most-significant-bit first.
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

        # Generate symbols in binary-index order.
        for index in range(16):

            bits = [

                (index >> 3) & 1,

                (index >> 2) & 1,

                (index >> 1) & 1,

                index & 1

            ]

            i_bits = tuple(bits[:2])

            q_bits = tuple(bits[2:])

            i_value = levels[i_bits]

            q_value = levels[q_bits]

            symbol = complex(
                i_value,
                q_value
            ) / np.sqrt(10)

            points.append(symbol)

            labels.append(bits)

    else:

        raise ValueError(
            f"Unsupported modulation: {modulation}"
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

    for modulation in [
        "BPSK",
        "QPSK",
        "16QAM"
    ]

}


# ===============================================================
# 8. MODULATION
# ===============================================================

def modulate(bits, modulation):

    """
    Convert input binary bits into complex constellation symbols.
    """

    bits_per_symbol = BITS_PER_SYMBOL[modulation]

    constellation, _ = CONSTELLATIONS[modulation]

    grouped_bits = bits.reshape(
        bits.shape[0],
        -1,
        bits_per_symbol
    )

    weights = (

        2 ** torch.arange(
            bits_per_symbol - 1,
            -1,
            -1,
            device=DEVICE
        )

    )

    symbol_indices = torch.sum(
        grouped_bits * weights,
        dim=-1
    ).long()

    transmitted_symbols = constellation[symbol_indices]

    return transmitted_symbols


# ===============================================================
# 9. DEMODULATION
# ===============================================================

def demodulate(received_symbols, modulation):

    """
    Minimum Euclidean distance symbol detection.
    """

    constellation, bit_labels = CONSTELLATIONS[modulation]

    distances = torch.abs(

        received_symbols.unsqueeze(-1)
        - constellation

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


# ===============================================================
# 10. COMPLEX GAUSSIAN RANDOM VARIABLES
# ===============================================================

def complex_gaussian(shape):

    """
    Generate complex Gaussian random variables CN(0,1).

    E[|z|^2] = 1
    """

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


# ===============================================================
# 11. RAYLEIGH CHANNEL
# ===============================================================

def generate_rayleigh_channel(num_packets):

    """
    Single-tap flat Rayleigh fading channel.

    h ~ CN(0,1)
    """

    channel = complex_gaussian(
        (num_packets,)
    )

    return channel


# ===============================================================
# 12. ADD AWGN NOISE
# ===============================================================

def add_awgn(signal, noise_variance):

    """
    Add complex AWGN.

    noise_variance represents E[|n|^2].
    """

    noise = complex_gaussian(
        signal.shape
    )

    received_signal = (

        signal
        + noise * np.sqrt(noise_variance)

    )

    return received_signal


# ===============================================================
# 13. AI CHANNEL QUALITY PREDICTION
# ===============================================================

def predict_channel_quality(
    channel_estimate,
    snr_db
):

    """
    Extract the same four input features used during
    neural network training.

    Features:
        1. snr_db
        2. pilot_gain_db
        3. pilot_phase_sin
        4. pilot_phase_cos

    Class encoding:
        0 = Good
        1 = Moderate
        2 = Poor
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

    # The scaler was fitted with scikit-learn.
    # Transform on CPU, then transfer to the GPU.

    scaled_features = scaler.transform(

        features.detach().cpu().numpy()

    )

    scaled_features = torch.tensor(

        scaled_features,

        dtype=torch.float32,

        device=DEVICE

    )

    with torch.no_grad():

        logits = model(
            scaled_features
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predicted_classes = torch.argmax(
            probabilities,
            dim=1
        )

    return predicted_classes, probabilities


# ===============================================================
# 14. TRANSMISSION AND RECEPTION
# ===============================================================

def transmit_and_receive(

    bits,

    channel,

    channel_estimate,

    modulation,

    snr_db

):

    """
    Transmitter:
        Bits -> Modulation -> Wireless channel -> AWGN

    Receiver:
        MMSE equalization -> Demodulation -> Bit comparison
    """

    bits_per_symbol = BITS_PER_SYMBOL[modulation]

    gamma = 10 ** (snr_db / 10.0)

    # Unit-energy symbols:
    #
    # Eb/N0 = gamma
    #
    # Complex noise variance:
    # N0 = 1 / (bits_per_symbol * gamma)

    noise_variance = (

        1.0
        / (bits_per_symbol * gamma)

    )

    # -------------------------------------------------------
    # TRANSMITTER
    # -------------------------------------------------------

    transmitted_symbols = modulate(
        bits,
        modulation
    )

    # -------------------------------------------------------
    # WIRELESS CHANNEL
    # -------------------------------------------------------

    received_symbols = (

        channel.unsqueeze(1)
        * transmitted_symbols

    )

    received_symbols = add_awgn(

        received_symbols,

        noise_variance

    )

    # -------------------------------------------------------
    # MMSE EQUALIZATION
    # -------------------------------------------------------

    h_est = channel_estimate.unsqueeze(1)

    equalized_symbols = (

        received_symbols
        * torch.conj(h_est)

    ) / (

        torch.abs(h_est) ** 2
        + noise_variance

    )

    # -------------------------------------------------------
    # RECEIVER DEMODULATION
    # -------------------------------------------------------

    decoded_bits = demodulate(

        equalized_symbols,

        modulation

    )

    # -------------------------------------------------------
    # ERROR CALCULATION
    # -------------------------------------------------------

    errors_per_packet = torch.sum(

        decoded_bits != bits,

        dim=1

    )

    total_errors = torch.sum(
        errors_per_packet
    ).item()

    packet_errors = torch.sum(

        errors_per_packet > 0

    ).item()

    total_bits = bits.numel()

    total_packets = bits.shape[0]

    total_symbols = transmitted_symbols.numel()

    return {

        "errors": int(total_errors),

        "bits": int(total_bits),

        "packet_errors": int(packet_errors),

        "packets": int(total_packets),

        "symbols": int(total_symbols)

    }


# ===============================================================
# 15. RUN ONE SNR EXPERIMENT
# ===============================================================

def run_snr_experiment(snr_db):

    print("\n" + "-" * 70)

    print(f"RUNNING SIMULATION AT {snr_db} dB")

    print("-" * 70)

    # -------------------------------------------------------
    # GENERATE INFORMATION BITS
    # -------------------------------------------------------

    bits = torch.randint(

        0,

        2,

        (

            NUM_PACKETS,

            BITS_PER_PACKET

        ),

        device=DEVICE

    )

    # -------------------------------------------------------
    # GENERATE SHARED CHANNEL REALIZATIONS
    # -------------------------------------------------------

    channel = generate_rayleigh_channel(
        NUM_PACKETS
    )

    gamma = 10 ** (snr_db / 10.0)

    # Pilot is QPSK-reference normalized.
    pilot_noise_variance = 1.0 / (2.0 * gamma)

    pilot = torch.ones(

        NUM_PACKETS,

        dtype=torch.complex64,

        device=DEVICE

    )

    received_pilot = (

        channel * pilot

    )

    received_pilot = add_awgn(

        received_pilot,

        pilot_noise_variance

    )

    # -------------------------------------------------------
    # LS CHANNEL ESTIMATION
    # -------------------------------------------------------

    channel_estimate = (

        received_pilot / pilot

    )

    # -------------------------------------------------------
    # AI PREDICTION
    # -------------------------------------------------------

    predicted_classes, probabilities = predict_channel_quality(

        channel_estimate,

        snr_db

    )

    # AI class to modulation mapping.
    #
    # Good     -> 16-QAM
    # Moderate -> QPSK
    # Poor     -> BPSK

    adaptive_mapping = {

        0: "16QAM",

        1: "QPSK",

        2: "BPSK"

    }

    # =======================================================
    # SYSTEM A: FIXED QPSK
    # =======================================================

    fixed_result = transmit_and_receive(

        bits,

        channel,

        channel_estimate,

        "QPSK",

        snr_db

    )

    # =======================================================
    # SYSTEM B: AI-ADAPTIVE MODULATION
    # =======================================================

    adaptive_errors = 0

    adaptive_bits = 0

    adaptive_packet_errors = 0

    adaptive_packets = 0

    adaptive_symbols = 0

    modulation_counts = {

        "BPSK": 0,

        "QPSK": 0,

        "16QAM": 0

    }

    # Process packets belonging to each predicted class.

    for class_id, modulation in adaptive_mapping.items():

        selected_indices = torch.where(

            predicted_classes == class_id

        )[0]

        selected_count = selected_indices.numel()

        modulation_counts[modulation] = selected_count

        if selected_count == 0:

            continue

        group_result = transmit_and_receive(

            bits[selected_indices],

            channel[selected_indices],

            channel_estimate[selected_indices],

            modulation,

            snr_db

        )

        adaptive_errors += group_result["errors"]

        adaptive_bits += group_result["bits"]

        adaptive_packet_errors += group_result["packet_errors"]

        adaptive_packets += group_result["packets"]

        adaptive_symbols += group_result["symbols"]

    # -------------------------------------------------------
    # CALCULATE BER
    # -------------------------------------------------------

    fixed_ber = (

        fixed_result["errors"]
        / fixed_result["bits"]

    )

    adaptive_ber = (

        adaptive_errors / adaptive_bits

        if adaptive_bits > 0

        else 0.0

    )

    # -------------------------------------------------------
    # CALCULATE PACKET ERROR RATE
    # -------------------------------------------------------

    fixed_per = (

        fixed_result["packet_errors"]
        / fixed_result["packets"]

    )

    adaptive_per = (

        adaptive_packet_errors / adaptive_packets

        if adaptive_packets > 0

        else 0.0

    )

    # -------------------------------------------------------
    # CALCULATE EFFECTIVE THROUGHPUT
    # -------------------------------------------------------

    # Successful information bits per transmitted data symbol.
    # Pilot/control overhead is not included.

    fixed_throughput = (

        fixed_result["bits"] - fixed_result["errors"]

    ) / fixed_result["symbols"]

    adaptive_throughput = (

        adaptive_bits - adaptive_errors

    ) / adaptive_symbols

    # -------------------------------------------------------
    # AI PREDICTION STATISTICS
    # -------------------------------------------------------

    predicted_good = torch.sum(

        predicted_classes == 0

    ).item()

    predicted_moderate = torch.sum(

        predicted_classes == 1

    ).item()

    predicted_poor = torch.sum(

        predicted_classes == 2

    ).item()

    mean_confidence = torch.mean(

        torch.max(
            probabilities,
            dim=1
        ).values

    ).item()

    # -------------------------------------------------------
    # DISPLAY RESULTS
    # -------------------------------------------------------

    print("\nFIXED QPSK RESULTS")

    print(f"BER                 : {fixed_ber:.8e}")

    print(f"Packet Error Rate   : {fixed_per:.6f}")

    print(f"Throughput          : {fixed_throughput:.6f} bits/use")

    print("\nAI-ADAPTIVE RESULTS")

    print(f"BER                 : {adaptive_ber:.8e}")

    print(f"Packet Error Rate   : {adaptive_per:.6f}")

    print(f"Throughput          : {adaptive_throughput:.6f} bits/use")

    print("\nAI CHANNEL PREDICTIONS")

    print(f"Good                : {predicted_good}")

    print(f"Moderate            : {predicted_moderate}")

    print(f"Poor                : {predicted_poor}")

    print("\nSELECTED MODULATION")

    print(f"BPSK                : {modulation_counts['BPSK']}")

    print(f"QPSK                : {modulation_counts['QPSK']}")

    print(f"16-QAM              : {modulation_counts['16QAM']}")

    print(f"Mean AI confidence  : {mean_confidence:.4f}")

    return {

        "snr_db": snr_db,

        "fixed_ber": fixed_ber,

        "adaptive_ber": adaptive_ber,

        "fixed_per": fixed_per,

        "adaptive_per": adaptive_per,

        "fixed_throughput": fixed_throughput,

        "adaptive_throughput": adaptive_throughput,

        "predicted_good": predicted_good,

        "predicted_moderate": predicted_moderate,

        "predicted_poor": predicted_poor,

        "selected_bpsk": modulation_counts["BPSK"],

        "selected_qpsk": modulation_counts["QPSK"],

        "selected_16qam": modulation_counts["16QAM"],

        "mean_confidence": mean_confidence

    }


# ===============================================================
# 16. SAVE RESULTS TO CSV
# ===============================================================

def save_results(results):

    csv_path = (

        OUTPUT_DIR
        / "adaptive_wireless_results.csv"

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

    print("\nCSV RESULTS SAVED")

    print(csv_path)


# ===============================================================
# 17. PLOT BER COMPARISON
# ===============================================================

def plot_ber(results):

    snr = [

        item["snr_db"]

        for item in results

    ]

    fixed = [

        item["fixed_ber"]

        for item in results

    ]

    adaptive = [

        item["adaptive_ber"]

        for item in results

    ]

    plt.figure(figsize=(10, 6))

    plt.semilogy(

        snr,

        fixed,

        marker="o",

        linewidth=2,

        label="Fixed QPSK"

    )

    plt.semilogy(

        snr,

        adaptive,

        marker="s",

        linewidth=2,

        label="AI-Adaptive"

    )

    plt.xlabel("SNR (dB)")

    plt.ylabel("Bit Error Rate")

    plt.title(
        "Fixed QPSK vs AI-Adaptive Transmission"
    )

    plt.grid(
        True,
        which="both",
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR
        / "adaptive_wireless_ber.png",

        dpi=200

    )

    plt.close()


# ===============================================================
# 18. PLOT THROUGHPUT COMPARISON
# ===============================================================

def plot_throughput(results):

    snr = [

        item["snr_db"]

        for item in results

    ]

    fixed = [

        item["fixed_throughput"]

        for item in results

    ]

    adaptive = [

        item["adaptive_throughput"]

        for item in results

    ]

    plt.figure(figsize=(10, 6))

    plt.plot(

        snr,

        fixed,

        marker="o",

        linewidth=2,

        label="Fixed QPSK"

    )

    plt.plot(

        snr,

        adaptive,

        marker="s",

        linewidth=2,

        label="AI-Adaptive"

    )

    plt.xlabel("SNR (dB)")

    plt.ylabel("Effective Throughput (bits/channel use)")

    plt.title(
        "Fixed QPSK vs AI-Adaptive Throughput"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR
        / "adaptive_wireless_throughput.png",

        dpi=200

    )

    plt.close()


# ===============================================================
# 19. PLOT AI MODULATION SELECTION
# ===============================================================

def plot_modulation_selection(results):

    snr = [

        item["snr_db"]

        for item in results

    ]

    bpsk = [

        item["selected_bpsk"]

        for item in results

    ]

    qpsk = [

        item["selected_qpsk"]

        for item in results

    ]

    qam = [

        item["selected_16qam"]

        for item in results

    ]

    plt.figure(figsize=(10, 6))

    plt.plot(

        snr,

        bpsk,

        marker="o",

        linewidth=2,

        label="BPSK"

    )

    plt.plot(

        snr,

        qpsk,

        marker="s",

        linewidth=2,

        label="QPSK"

    )

    plt.plot(

        snr,

        qam,

        marker="^",

        linewidth=2,

        label="16-QAM"

    )

    plt.xlabel("SNR (dB)")

    plt.ylabel("Number of Packets")

    plt.title(
        "AI-Based Adaptive Modulation Selection"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        OUTPUT_DIR
        / "adaptive_modulation_selection.png",

        dpi=200

    )

    plt.close()


# ===============================================================
# 20. MAIN EXPERIMENT
# ===============================================================

def main():

    print("\nSTARTING EXPERIMENT 21")

    results = []

    for snr_db in SNR_VALUES:

        result = run_snr_experiment(
            snr_db
        )

        results.append(result)

    # -----------------------------------------------------------
    # SAVE CSV
    # -----------------------------------------------------------

    save_results(results)

    # -----------------------------------------------------------
    # GENERATE GRAPHS
    # -----------------------------------------------------------

    print("\nGENERATING PERFORMANCE GRAPHS")

    plot_ber(results)

    plot_throughput(results)

    plot_modulation_selection(results)

    # -----------------------------------------------------------
    # FINAL COMPARISON
    # -----------------------------------------------------------

    print("\n" + "=" * 90)

    print("EXPERIMENT 21 COMPLETED")

    print("=" * 90)

    print(

        f"{'SNR':>6}"

        f"{'Fixed BER':>17}"

        f"{'AI BER':>17}"

        f"{'Fixed TP':>17}"

        f"{'AI TP':>17}"

    )

    print("-" * 90)

    for item in results:

        print(

            f"{item['snr_db']:>6}"

            f"{item['fixed_ber']:>17.6e}"

            f"{item['adaptive_ber']:>17.6e}"

            f"{item['fixed_throughput']:>17.5f}"

            f"{item['adaptive_throughput']:>17.5f}"

        )

    print("\nGENERATED OUTPUT FILES")

    print("-" * 70)

    print("1. adaptive_wireless_results.csv")

    print("2. adaptive_wireless_ber.png")

    print("3. adaptive_wireless_throughput.png")

    print("4. adaptive_modulation_selection.png")

    print("\nAll files saved in:", OUTPUT_DIR)

    print("\nGPU simulation completed successfully.")


# ===============================================================
# 21. EXECUTION
# ===============================================================

if __name__ == "__main__":

    main()
