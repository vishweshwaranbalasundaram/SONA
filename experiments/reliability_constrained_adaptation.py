
"""
======================================================================
NVIDIA_SONA
EXPERIMENT 23B: CALIBRATED RELIABILITY-AWARE ADAPTIVE MODULATION
======================================================================

Objective:
    Maximize effective throughput while targeting actual BER <= 1%.

Modulations:
    BPSK, QPSK, 16-QAM

Controller:
    1. Estimate channel from a known pilot.
    2. Predict channel quality using the trained neural network.
    3. Estimate BER for each candidate modulation.
    4. Account for uncertainty in the channel estimate.
    5. Select the highest-rate eligible modulation.
    6. Measure actual BER and throughput.

Improvements over Experiment 23:
    - Consistent noise variance across modulation schemes.
    - Bayesian channel estimation.
    - Channel-estimation uncertainty included in BER prediction.
    - Channel uncertainty included in MMSE equalization.
    - Conservative internal BER threshold.

Channel:
    Single-tap Rayleigh fading + complex AWGN.

Important:
    This is an educational simulation.
    BER predictions are approximations, not guarantees.
    The final reliability target is checked using actual BER.

======================================================================
"""

from pathlib import Path
import csv
import math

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

# Actual reliability requirement.
TARGET_BER = 0.01

# Conservative internal prediction threshold.
DESIGN_BER = 0.002

# Neural network confidence thresholds.
CONFIDENCE_16QAM = 0.80
CONFIDENCE_QPSK = 0.60

RANDOM_SEED = 2026

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

MODULATIONS = ["BPSK", "QPSK", "16QAM"]

BITS_PER_SYMBOL = {
    "BPSK": 1,
    "QPSK": 2,
    "16QAM": 4
}

CLASS_NAMES = {
    0: "Good",
    1: "Moderate",
    2: "Poor"
}


# ================================================================
# 2. SYSTEM INFORMATION
# ================================================================

print("\n" + "=" * 75)
print("EXPERIMENT 23B: RELIABILITY-AWARE ADAPTIVE MODULATION")
print("=" * 75)

print("\nSYSTEM CONFIGURATION")
print("-" * 75)

print("Device              :", DEVICE)

if torch.cuda.is_available():
    print("GPU                 :", torch.cuda.get_device_name(0))

print("Packets per SNR     :", NUM_PACKETS)
print("Bits per packet     :", BITS_PER_PACKET)
print("SNR values          :", SNR_VALUES)
print("Actual BER target   :", TARGET_BER)
print("Design BER threshold:", DESIGN_BER)

print("SNR convention      : Es/N0, unit-energy symbols")


# ================================================================
# 3. NEURAL NETWORK ARCHITECTURE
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
# 4. LOAD TRAINED MODEL AND SCALER
# ================================================================

def load_ai_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Neural network not found: {MODEL_PATH}"
        )

    if not SCALER_PATH.exists():

        raise FileNotFoundError(
            f"Feature scaler not found: {SCALER_PATH}"
        )

    model = WirelessQualityNN().to(DEVICE)

    state = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    scaler = joblib.load(SCALER_PATH)

    return model, scaler


print("\nLOADING TRAINED AI MODEL")
print("-" * 75)

model, scaler = load_ai_model()

print("Neural network loaded.")
print("Feature scaler loaded.")
print("Inference device:", DEVICE)


# ================================================================
# 5. CONSTELLATION GENERATION
# ================================================================

def create_constellation(modulation):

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
    for modulation in MODULATIONS
}


# ================================================================
# 6. MODULATOR
# ================================================================

def modulate(bits, modulation):

    k = BITS_PER_SYMBOL[modulation]

    constellation, _ = CONSTELLATIONS[modulation]

    grouped = bits.reshape(
        bits.shape[0],
        -1,
        k
    )

    weights = 2 ** torch.arange(
        k - 1,
        -1,
        -1,
        device=DEVICE
    )

    indices = torch.sum(
        grouped * weights,
        dim=-1
    ).long()

    return constellation[indices]


# ================================================================
# 7. DEMODULATOR
# ================================================================

def demodulate(received, modulation):

    constellation, labels = CONSTELLATIONS[modulation]

    distances = torch.abs(
        received.unsqueeze(-1) - constellation
    ) ** 2

    detected_indices = torch.argmin(
        distances,
        dim=-1
    )

    return labels[detected_indices].reshape(
        received.shape[0],
        -1
    )


# ================================================================
# 8. COMPLEX GAUSSIAN RANDOM GENERATOR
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
# 9. RAYLEIGH CHANNEL
# ================================================================

def generate_channel():

    """
    h ~ CN(0,1)

    Average channel power = 1.
    """

    return complex_gaussian(
        (NUM_PACKETS,)
    )


# ================================================================
# 10. PILOT-BASED CHANNEL ESTIMATION
# ================================================================

def estimate_channel(channel, snr_db):

    """
    Received pilot:

        y_p = h + n_p

    Known pilot:

        x_p = 1

    Pilot noise variance:

        N0 = 1 / gamma

    Therefore:

        h_hat = y_p / x_p = y_p
    """

    gamma = 10 ** (snr_db / 10.0)

    noise_variance = 1.0 / gamma

    pilot_noise = complex_gaussian(
        (NUM_PACKETS,)
    )

    received_pilot = (
        channel
        + np.sqrt(noise_variance) * pilot_noise
    )

    return received_pilot


# ================================================================
# 11. BAYESIAN CHANNEL ESTIMATION
# ================================================================

def bayesian_channel_estimate(
    channel_estimate,
    snr_db
):

    """
    Prior:

        h ~ CN(0,1)

    Observation:

        h_hat = h + n

        n ~ CN(0,1/gamma)

    Posterior mean:

        mu = gamma/(gamma+1) * h_hat

    Posterior variance:

        v = 1/(gamma+1)
    """

    gamma = 10 ** (snr_db / 10.0)

    posterior_mean = (
        gamma / (gamma + 1.0)
    ) * channel_estimate

    posterior_variance = (
        1.0 / (gamma + 1.0)
    )

    return posterior_mean, posterior_variance


# ================================================================
# 12. AI CHANNEL QUALITY PREDICTION
# ================================================================

def predict_quality(
    channel_estimate,
    snr_db
):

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

    scaled = scaler.transform(
        features.detach().cpu().numpy()
    )

    scaled = torch.tensor(
        scaled,
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():

        logits = model(scaled)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predicted_class = torch.argmax(
            probabilities,
            dim=1
        )

        confidence = torch.max(
            probabilities,
            dim=1
        ).values

    return predicted_class, confidence


# ================================================================
# 13. Q FUNCTION
# ================================================================

def q_function(x):

    return 0.5 * math.erfc(
        x / math.sqrt(2.0)
    )


# ================================================================
# 14. UNCERTAINTY-AWARE BER ESTIMATION
# ================================================================

def estimate_candidate_ber(
    modulation,
    channel_estimate,
    snr_db
):

    """
    Approximate BER for each modulation.

    Effective channel:

        mu = E[h | pilot observation]

    Effective uncertainty:

        v = Var[h | pilot observation]

    Data noise:

        N0 = 1/gamma

    Effective SINR:

        gamma_eff = |mu|^2 / (v + N0)

    Approximate Gray-coded BER:

        BPSK:
            Q(sqrt(2 * gamma_eff))

        QPSK:
            Q(sqrt(gamma_eff))

        16-QAM:
            3/4 * Q(sqrt(0.2 * gamma_eff))

    The effective Gaussian-noise approximation is
    useful for candidate ranking, but is not exact.
    """

    gamma = 10 ** (snr_db / 10.0)

    h_hat = complex(channel_estimate)

    posterior_mean = (
        gamma / (gamma + 1.0)
    ) * h_hat

    posterior_variance = (
        1.0 / (gamma + 1.0)
    )

    data_noise_variance = (
        1.0 / gamma
    )

    effective_snr = (
        abs(posterior_mean) ** 2
        / (
            posterior_variance
            + data_noise_variance
        )
    )

    effective_snr = max(
        effective_snr,
        1e-12
    )

    if modulation == "BPSK":

        return q_function(
            math.sqrt(2.0 * effective_snr)
        )

    elif modulation == "QPSK":

        return q_function(
            math.sqrt(effective_snr)
        )

    elif modulation == "16QAM":

        return (
            0.75
            * q_function(
                math.sqrt(0.2 * effective_snr)
            )
        )

    raise ValueError(
        f"Unknown modulation: {modulation}"
    )


# ================================================================
# 15. RELIABILITY-AWARE MODULATION CONTROLLER
# ================================================================

def choose_modulation(
    channel_estimate,
    predicted_class,
    confidence,
    snr_db
):

    """
    Select the highest-rate eligible modulation.

    16-QAM:
        Good prediction
        Confidence >= 0.80
        Estimated BER <= DESIGN_BER

    QPSK:
        Not Poor prediction
        Confidence >= 0.60
        Estimated BER <= DESIGN_BER

    BPSK:
        Fallback modulation.

    Important:
        The BPSK fallback does not guarantee that
        the actual BER will meet TARGET_BER.
    """

    selected_cpu = np.zeros(
        NUM_PACKETS,
        dtype=np.int64
    )

    predicted_cpu = (
        predicted_class.detach().cpu().numpy()
    )

    confidence_cpu = (
        confidence.detach().cpu().numpy()
    )

    channel_cpu = (
        channel_estimate.detach().cpu().numpy()
    )

    candidate_estimates = {
        modulation: np.zeros(NUM_PACKETS)
        for modulation in MODULATIONS
    }

    for i in range(NUM_PACKETS):

        estimates = {}

        for modulation in MODULATIONS:

            estimates[modulation] = estimate_candidate_ber(
                modulation,
                channel_cpu[i],
                snr_db
            )

            candidate_estimates[modulation][i] = (
                estimates[modulation]
            )

        # Try the highest-rate modulation first.

        if (
            predicted_cpu[i] == 0
            and confidence_cpu[i] >= CONFIDENCE_16QAM
            and estimates["16QAM"] <= DESIGN_BER
        ):

            selected_cpu[i] = 2

        elif (
            predicted_cpu[i] != 2
            and confidence_cpu[i] >= CONFIDENCE_QPSK
            and estimates["QPSK"] <= DESIGN_BER
        ):

            selected_cpu[i] = 1

        else:

            selected_cpu[i] = 0

    selected = torch.tensor(
        selected_cpu,
        dtype=torch.int64,
        device=DEVICE
    )

    return selected, candidate_estimates


# ================================================================
# 16. TRANSMISSION AND RECEPTION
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
    Fixed physical channel and noise model:

        Es = 1
        N0 = 1/gamma

    Same symbol energy and noise power across
    all modulation schemes.

    Receiver uses Bayesian channel mean and includes
    channel uncertainty in the MMSE denominator.
    """

    gamma = 10 ** (snr_db / 10.0)

    noise_variance = (
        1.0 / gamma
    )

    transmitted = modulate(
        bits,
        modulation
    )

    num_symbols = transmitted.shape[1]

    noise = noise_bank[:, :num_symbols]

    received = (
        channel.unsqueeze(1) * transmitted
        + np.sqrt(noise_variance) * noise
    )

    posterior_mean, posterior_variance = (
        bayesian_channel_estimate(
            channel_estimate,
            snr_db
        )
    )

    h_mean = posterior_mean.unsqueeze(1)

    # Effective disturbance includes:
    # 1. AWGN
    # 2. Channel-estimation uncertainty

    effective_noise_variance = (
        noise_variance + posterior_variance
    )

    # Bayesian MMSE equalizer.
    equalized = (
        received * torch.conj(h_mean)
    ) / (
        torch.abs(h_mean) ** 2
        + effective_noise_variance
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
        "errors": int(
            torch.sum(errors_per_packet).item()
        ),

        "bits": int(
            bits.numel()
        ),

        "packet_errors": int(
            torch.sum(errors_per_packet > 0).item()
        ),

        "packets": int(
            bits.shape[0]
        ),

        "symbols": int(
            transmitted.numel()
        )
    }


# ================================================================
# 17. METRIC CALCULATION
# ================================================================

def calculate_metrics(raw):

    ber = (
        raw["errors"] / raw["bits"]
        if raw["bits"] > 0
        else 0.0
    )

    per = (
        raw["packet_errors"] / raw["packets"]
        if raw["packets"] > 0
        else 0.0
    )

    throughput = (
        raw["bits"] - raw["errors"]
    ) / raw["symbols"] if raw["symbols"] > 0 else 0.0

    return {
        "ber": ber,
        "per": per,
        "throughput": throughput,
        "errors": raw["errors"],
        "bits": raw["bits"],
        "symbols": raw["symbols"]
    }


# ================================================================
# 18. RUN ONE SNR EXPERIMENT
# ================================================================

def run_snr_experiment(snr_db):

    print("\n" + "=" * 75)
    print(f"RUNNING SIMULATION AT {snr_db} dB")
    print("=" * 75)

    # ------------------------------------------------------------
    # Generate shared information.
    # ------------------------------------------------------------

    bits = torch.randint(
        0,
        2,
        (
            NUM_PACKETS,
            BITS_PER_PACKET
        ),
        device=DEVICE
    )

    channel = generate_channel()

    channel_estimate = estimate_channel(
        channel,
        snr_db
    )

    noise_bank = complex_gaussian(
        (
            NUM_PACKETS,
            BITS_PER_PACKET
        )
    )

    # ------------------------------------------------------------
    # Neural network prediction.
    # ------------------------------------------------------------

    predicted_class, confidence = predict_quality(
        channel_estimate,
        snr_db
    )

    # ------------------------------------------------------------
    # Controller decision.
    # ------------------------------------------------------------

    selected, candidate_estimates = choose_modulation(
        channel_estimate,
        predicted_class,
        confidence,
        snr_db
    )

    # ------------------------------------------------------------
    # Fixed modulation simulations.
    # ------------------------------------------------------------

    results = {}

    for modulation in MODULATIONS:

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
    # Adaptive modulation simulation.
    # ------------------------------------------------------------

    adaptive_raw = {
        "errors": 0,
        "bits": 0,
        "packet_errors": 0,
        "packets": 0,
        "symbols": 0
    }

    modulation_ids = {
        0: "BPSK",
        1: "QPSK",
        2: "16QAM"
    }

    selected_counts = {
        "BPSK": 0,
        "QPSK": 0,
        "16QAM": 0
    }

    for modulation_id, modulation in modulation_ids.items():

        indices = torch.where(
            selected == modulation_id
        )[0]

        selected_counts[modulation] = int(
            indices.numel()
        )

        if indices.numel() == 0:
            continue

        raw = transmit_and_receive(
            bits[indices],
            channel[indices],
            channel_estimate[indices],
            noise_bank[indices],
            modulation,
            snr_db
        )

        for key in adaptive_raw:

            adaptive_raw[key] += raw[key]

    results["AI-Adaptive"] = calculate_metrics(
        adaptive_raw
    )

    # ------------------------------------------------------------
    # AI statistics.
    # ------------------------------------------------------------

    prediction_counts = {
        name: int(
            torch.sum(predicted_class == class_id).item()
        )
        for class_id, name in CLASS_NAMES.items()
    }

    mean_confidence = float(
        torch.mean(confidence).item()
    )

    mean_estimated_ber = {
        modulation: float(
            np.mean(candidate_estimates[modulation])
        )
        for modulation in MODULATIONS
    }

    adaptive = results["AI-Adaptive"]

    target_met = (
        adaptive["ber"] <= TARGET_BER
    )

    # ------------------------------------------------------------
    # Print fixed modulation results.
    # ------------------------------------------------------------

    print("\nFIXED MODULATION RESULTS")

    for modulation in MODULATIONS:

        item = results[modulation]

        print(
            f"{modulation:8s} | "
            f"BER: {item['ber']:.6e} | "
            f"PER: {item['per']:.4f} | "
            f"Throughput: {item['throughput']:.4f}"
        )

    # ------------------------------------------------------------
    # Print estimated BER.
    # ------------------------------------------------------------

    print("\nMEAN ANALYTICAL BER ESTIMATES")

    for modulation in MODULATIONS:

        print(
            f"{modulation:8s}: "
            f"{mean_estimated_ber[modulation]:.6e}"
        )

    # ------------------------------------------------------------
    # Print adaptive results.
    # ------------------------------------------------------------

    print("\nRELIABILITY-AWARE AI RESULTS")

    print(
        f"BER                 : {adaptive['ber']:.6e}"
    )

    print(
        f"Packet Error Rate   : {adaptive['per']:.6f}"
    )

    print(
        f"Throughput          : {adaptive['throughput']:.6f}"
    )

    print("\nAI CHANNEL PREDICTIONS")

    for name, count in prediction_counts.items():

        print(f"{name:12s}: {count}")

    print("\nSELECTED MODULATION")

    for name, count in selected_counts.items():

        print(f"{name:8s}: {count}")

    print("\nCONTROLLER STATISTICS")

    print(
        f"Mean AI confidence  : {mean_confidence:.4f}"
    )

    print(
        f"Design BER threshold: {DESIGN_BER:.4f}"
    )

    print(
        "Actual BER target   :",
        "MET" if target_met else "NOT MET"
    )

    # ------------------------------------------------------------
    # Result row.
    # ------------------------------------------------------------

    row = {

        "snr_db": snr_db,

        "target_ber": TARGET_BER,
        "design_ber": DESIGN_BER,

        "bpsk_ber": results["BPSK"]["ber"],
        "qpsk_ber": results["QPSK"]["ber"],
        "qam16_ber": results["16QAM"]["ber"],
        "adaptive_ber": adaptive["ber"],

        "bpsk_per": results["BPSK"]["per"],
        "qpsk_per": results["QPSK"]["per"],
        "qam16_per": results["16QAM"]["per"],
        "adaptive_per": adaptive["per"],

        "bpsk_throughput": results["BPSK"]["throughput"],
        "qpsk_throughput": results["QPSK"]["throughput"],
        "qam16_throughput": results["16QAM"]["throughput"],
        "adaptive_throughput": adaptive["throughput"],

        "estimated_bpsk_ber": mean_estimated_ber["BPSK"],
        "estimated_qpsk_ber": mean_estimated_ber["QPSK"],
        "estimated_qam16_ber": mean_estimated_ber["16QAM"],

        "predicted_good": prediction_counts["Good"],
        "predicted_moderate": prediction_counts["Moderate"],
        "predicted_poor": prediction_counts["Poor"],

        "selected_bpsk": selected_counts["BPSK"],
        "selected_qpsk": selected_counts["QPSK"],
        "selected_16qam": selected_counts["16QAM"],

        "mean_confidence": mean_confidence,

        "target_met": target_met
    }

    return row


# ================================================================
# 19. SAVE CSV RESULTS
# ================================================================

def save_results(results):

    path = (
        OUTPUT_DIR
        / "reliability_constrained_results_23b.csv"
    )

    with open(
        path,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nCSV RESULTS SAVED:")
    print(path)


# ================================================================
# 20. BER GRAPH
# ================================================================

def plot_ber(results):

    snr = [
        row["snr_db"]
        for row in results
    ]

    series = [
        ("bpsk_ber", "Fixed BPSK"),
        ("qpsk_ber", "Fixed QPSK"),
        ("qam16_ber", "Fixed 16-QAM"),
        ("adaptive_ber", "Reliability-aware AI")
    ]

    plt.figure(figsize=(10, 6))

    for key, label in series:

        values = [
            max(row[key], 1e-7)
            for row in results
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
        label="Actual BER target (1%)"
    )

    plt.axhline(
        DESIGN_BER,
        linestyle=":",
        label="Internal design threshold (0.2%)"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate")
    plt.title("Experiment 23B: BER Comparison")

    plt.grid(
        True,
        which="both",
        alpha=0.3
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "reliability_23b_ber.png",
        dpi=200
    )

    plt.close()


# ================================================================
# 21. THROUGHPUT GRAPH
# ================================================================

def plot_throughput(results):

    snr = [
        row["snr_db"]
        for row in results
    ]

    series = [
        ("bpsk_throughput", "Fixed BPSK"),
        ("qpsk_throughput", "Fixed QPSK"),
        ("qam16_throughput", "Fixed 16-QAM"),
        ("adaptive_throughput", "Reliability-aware AI")
    ]

    plt.figure(figsize=(10, 6))

    for key, label in series:

        values = [
            row[key]
            for row in results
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
    plt.title("Experiment 23B: Throughput Comparison")

    plt.grid(
        True,
        alpha=0.3
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "reliability_23b_throughput.png",
        dpi=200
    )

    plt.close()


# ================================================================
# 22. MODULATION SELECTION GRAPH
# ================================================================

def plot_selection(results):

    snr = [
        row["snr_db"]
        for row in results
    ]

    series = [
        ("selected_bpsk", "BPSK"),
        ("selected_qpsk", "QPSK"),
        ("selected_16qam", "16-QAM")
    ]

    plt.figure(figsize=(10, 6))

    for key, label in series:

        values = [
            row[key]
            for row in results
        ]

        plt.plot(
            snr,
            values,
            marker="o",
            linewidth=2,
            label=label
        )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Number of Selected Packets")
    plt.title("Experiment 23B: Modulation Selection")

    plt.grid(
        True,
        alpha=0.3
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "reliability_23b_selection.png",
        dpi=200
    )

    plt.close()


# ================================================================
# 23. PREDICTED VS ACTUAL BER GRAPH
# ================================================================

def plot_prediction(results):

    snr = [
        row["snr_db"]
        for row in results
    ]

    plt.figure(figsize=(10, 6))

    plt.semilogy(
        snr,
        [
            max(row["adaptive_ber"], 1e-7)
            for row in results
        ],
        marker="o",
        label="Actual adaptive BER"
    )

    plt.semilogy(
        snr,
        [
            max(row["estimated_qpsk_ber"], 1e-7)
            for row in results
        ],
        marker="s",
        label="Estimated QPSK BER"
    )

    plt.semilogy(
        snr,
        [
            max(row["estimated_qam16_ber"], 1e-7)
            for row in results
        ],
        marker="^",
        label="Estimated 16-QAM BER"
    )

    plt.axhline(
        TARGET_BER,
        linestyle="--",
        label="Actual BER target"
    )

    plt.axhline(
        DESIGN_BER,
        linestyle=":",
        label="Internal design threshold"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    plt.title("Experiment 23B: Prediction Analysis")

    plt.grid(
        True,
        which="both",
        alpha=0.3
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "reliability_23b_prediction.png",
        dpi=200
    )

    plt.close()


# ================================================================
# 24. FINAL SUMMARY
# ================================================================

def print_final_summary(results):

    print("\n" + "=" * 110)
    print("EXPERIMENT 23B COMPLETED")
    print("=" * 110)

    print(
        f"{'SNR':>6}"
        f"{'BPSK BER':>14}"
        f"{'QPSK BER':>14}"
        f"{'16QAM BER':>14}"
        f"{'AI BER':>14}"
        f"{'AI TP':>12}"
        f"{'Target':>12}"
    )

    print("-" * 110)

    for row in results:

        print(
            f"{row['snr_db']:>6}"
            f"{row['bpsk_ber']:>14.5e}"
            f"{row['qpsk_ber']:>14.5e}"
            f"{row['qam16_ber']:>14.5e}"
            f"{row['adaptive_ber']:>14.5e}"
            f"{row['adaptive_throughput']:>12.4f}"
            f"{'MET' if row['target_met'] else 'MISSED':>12}"
        )

    passed = sum(
        row["target_met"]
        for row in results
    )

    print("\nRELIABILITY SUMMARY")

    print(
        f"Target met at {passed}/{len(results)} SNR levels."
    )

    print("\nGENERATED FILES")

    print("1. reliability_constrained_results_23b.csv")
    print("2. reliability_23b_ber.png")
    print("3. reliability_23b_throughput.png")
    print("4. reliability_23b_selection.png")
    print("5. reliability_23b_prediction.png")

    print("\nOutput directory:")
    print(OUTPUT_DIR)


# ================================================================
# 25. MAIN
# ================================================================

def main():

    print("\nSTARTING EXPERIMENT 23B")

    results = []

    for snr_db in SNR_VALUES:

        row = run_snr_experiment(
            snr_db
        )

        results.append(row)

    save_results(results)

    print("\nGENERATING PERFORMANCE GRAPHS")

    plot_ber(results)
    plot_throughput(results)
    plot_selection(results)
    plot_prediction(results)

    print_final_summary(results)

    print("\nEXPERIMENT 23B FINISHED SUCCESSFULLY")


if __name__ == "__main__":

    main()
