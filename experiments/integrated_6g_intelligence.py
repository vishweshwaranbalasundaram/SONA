
"""
===============================================================
EXPERIMENT 20 - PHASE 2
AI-NATIVE 6G WIRELESS INTELLIGENCE SYSTEM
===============================================================

Pipeline:
    1. Generate wireless QPSK packets
    2. Simulate Rayleigh fading and AWGN
    3. Estimate the wireless channel using LS
    4. Extract machine-learning features
    5. Predict channel quality using a trained PyTorch model
    6. Generate transmission recommendations
    7. Evaluate predictions using classification metrics
    8. Save CSV reports and visualizations

Model:
    Trained PyTorch neural network

Dataset:
    Previously generated synthetic wireless channel dataset

Hardware:
    CUDA GPU when available, otherwise CPU

===============================================================
"""

# ===============================================================
# 1. IMPORT LIBRARIES
# ===============================================================

import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)


# ===============================================================
# 2. CONFIGURATION
# ===============================================================

MODEL_PATH = "outputs/wireless_neural_network.pth"
SCALER_PATH = "outputs/wireless_feature_scaler.joblib"

OUTPUT_DIR = "outputs"

SNR_VALUES = [0, 6, 12, 18, 24]

PACKETS_PER_SNR = 1000
BITS_PER_PACKET = 512

BATCH_SIZE = 512
RANDOM_SEED = 42

CLASS_NAMES = ["Good", "Moderate", "Poor"]

LABEL_TO_ID = {
    "Good": 0,
    "Moderate": 1,
    "Poor": 2,
}

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ===============================================================
# 3. REPRODUCIBILITY AND DEVICE
# ===============================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

rng = np.random.default_rng(RANDOM_SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 72)
print("       AI-NATIVE 6G WIRELESS INTELLIGENCE SYSTEM")
print("                 EXPERIMENT 20 - PHASE 2")
print("=" * 72)

print("\nSYSTEM CONFIGURATION")
print("-" * 72)

print("Execution device :", device)

if torch.cuda.is_available():
    print("GPU              :", torch.cuda.get_device_name(0))

print("SNR levels       :", SNR_VALUES)
print("Packets per SNR  :", PACKETS_PER_SNR)
print("Total packets    :", len(SNR_VALUES) * PACKETS_PER_SNR)
print("Bits per packet  :", BITS_PER_PACKET)


# ===============================================================
# 4. VERIFY TRAINED MODEL FILES
# ===============================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Neural network model not found: {MODEL_PATH}"
    )

if not os.path.exists(SCALER_PATH):
    raise FileNotFoundError(
        f"Feature scaler not found: {SCALER_PATH}"
    )


# ===============================================================
# 5. RECREATE TRAINED NEURAL NETWORK
# ===============================================================

class WirelessQualityNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(4, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 3),
        )

    def forward(self, x):
        return self.network(x)


model = WirelessQualityNet().to(device)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True,
    )
)

model.eval()

scaler = joblib.load(SCALER_PATH)

print("\nMODEL INITIALIZATION")
print("-" * 72)

print("Neural network  : Loaded successfully")
print("Feature scaler  : Loaded successfully")
print("Model mode      : Evaluation")
print("Input features  : 4")
print("Output classes  : 3")


# ===============================================================
# 6. CHANNEL QUALITY CLASSIFICATION
# ===============================================================

def classify_ber(ber):

    if ber <= 0.01:
        return "Good"

    elif ber <= 0.10:
        return "Moderate"

    else:
        return "Poor"


def get_recommendation(quality):

    if quality == "Good":

        return "Maintain current transmission"

    elif quality == "Moderate":

        return "Consider stronger error protection"

    else:

        return "Consider increased transmit power or robust mode"


# ===============================================================
# 7. WIRELESS PACKET SIMULATION
# ===============================================================

def simulate_packet(snr_db):

    # -----------------------------------------------------------
    # A. Convert SNR to linear noise variance
    # -----------------------------------------------------------

    noise_variance = 10 ** (-snr_db / 10)

    # -----------------------------------------------------------
    # B. Generate complex Rayleigh fading channel
    # -----------------------------------------------------------

    channel = (
        rng.normal() + 1j * rng.normal()
    ) / np.sqrt(2)

    # -----------------------------------------------------------
    # C. Generate known pilot
    # -----------------------------------------------------------

    pilot = 1.0 + 0.0j

    pilot_noise = np.sqrt(
        noise_variance / 2
    ) * (
        rng.normal() + 1j * rng.normal()
    )

    received_pilot = (
        channel * pilot + pilot_noise
    )

    # -----------------------------------------------------------
    # D. Least Squares channel estimation
    # -----------------------------------------------------------

    estimated_channel = (
        received_pilot / pilot
    )

    # -----------------------------------------------------------
    # E. Feature engineering
    # -----------------------------------------------------------

    pilot_gain_db = 20 * np.log10(
        max(abs(estimated_channel), 1e-12)
    )

    pilot_phase_rad = np.angle(
        estimated_channel
    )

    pilot_phase_sin = np.sin(
        pilot_phase_rad
    )

    pilot_phase_cos = np.cos(
        pilot_phase_rad
    )

    features = np.array(
        [
            snr_db,
            pilot_gain_db,
            pilot_phase_sin,
            pilot_phase_cos,
        ],
        dtype=np.float32,
    )

    # -----------------------------------------------------------
    # F. Generate random information bits
    # -----------------------------------------------------------

    bits = rng.integers(
        0,
        2,
        size=BITS_PER_PACKET,
    )

    bit_pairs = bits.reshape(-1, 2)

    # -----------------------------------------------------------
    # G. Gray-coded QPSK modulation
    # -----------------------------------------------------------

    symbols = (
        (1 - 2 * bit_pairs[:, 0])
        + 1j * (1 - 2 * bit_pairs[:, 1])
    ) / np.sqrt(2)

    # -----------------------------------------------------------
    # H. Transmit through wireless channel
    # -----------------------------------------------------------

    data_noise = np.sqrt(
        noise_variance / 2
    ) * (
        rng.normal(size=len(symbols))
        + 1j * rng.normal(size=len(symbols))
    )

    received_data = (
        channel * symbols + data_noise
    )

    # -----------------------------------------------------------
    # I. MMSE channel equalization
    # -----------------------------------------------------------

    equalized_symbols = (
        np.conj(estimated_channel) * received_data
    ) / (
        abs(estimated_channel) ** 2
        + noise_variance
    )

    # -----------------------------------------------------------
    # J. QPSK hard-decision decoding
    # -----------------------------------------------------------

    predicted_bits = np.empty(
        BITS_PER_PACKET,
        dtype=np.int64,
    )

    predicted_bits[0::2] = (
        equalized_symbols.real < 0
    ).astype(np.int64)

    predicted_bits[1::2] = (
        equalized_symbols.imag < 0
    ).astype(np.int64)

    # -----------------------------------------------------------
    # K. Calculate actual BER
    # -----------------------------------------------------------

    bit_errors = np.count_nonzero(
        bits != predicted_bits
    )

    actual_ber = (
        bit_errors / BITS_PER_PACKET
    )

    actual_quality = classify_ber(
        actual_ber
    )

    return {

        "snr_db": snr_db,

        "noise_variance": noise_variance,

        "pilot_gain_db": pilot_gain_db,

        "pilot_phase_sin": pilot_phase_sin,

        "pilot_phase_cos": pilot_phase_cos,

        "actual_ber": actual_ber,

        "bit_errors": bit_errors,

        "actual_quality": actual_quality,

        "features": features,
    }


# ===============================================================
# 8. GENERATE 5,000 WIRELESS PACKETS
# ===============================================================

print("\n")
print("=" * 72)
print("                 WIRELESS SIMULATION")
print("=" * 72)

packets = []

total_packets = (
    len(SNR_VALUES) * PACKETS_PER_SNR
)

completed_packets = 0

for snr in SNR_VALUES:

    print(f"\nGenerating packets at SNR = {snr} dB")

    for packet_number in range(
        1,
        PACKETS_PER_SNR + 1,
    ):

        packet = simulate_packet(snr)

        packets.append(packet)

        completed_packets += 1

        if packet_number % 100 == 0:

            progress = (
                completed_packets / total_packets
            ) * 100

            print(
                f"  Progress: {completed_packets}/{total_packets} "
                f"({progress:.1f}%)"
            )


print("\nWireless packet generation completed.")


# ===============================================================
# 9. PREPARE FEATURES FOR AI PREDICTION
# ===============================================================

print("\n")
print("=" * 72)
print("                 AI CHANNEL PREDICTION")
print("=" * 72)

feature_matrix = np.stack(
    [
        packet["features"]
        for packet in packets
    ]
)

# Apply the exact scaler used during model training.
scaled_features = scaler.transform(
    feature_matrix
)

input_tensor = torch.tensor(
    scaled_features,
    dtype=torch.float32,
)

predicted_classes = []
prediction_probabilities = []

# ---------------------------------------------------------------
# Batch inference
# ---------------------------------------------------------------

with torch.no_grad():

    for start in range(
        0,
        len(input_tensor),
        BATCH_SIZE,
    ):

        end = min(
            start + BATCH_SIZE,
            len(input_tensor),
        )

        batch = input_tensor[
            start:end
        ].to(device)

        logits = model(batch)

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

        predictions = torch.argmax(
            probabilities,
            dim=1,
        )

        predicted_classes.extend(
            predictions.cpu().numpy().tolist()
        )

        prediction_probabilities.extend(
            probabilities.cpu().numpy().tolist()
        )

        if end % 1000 == 0 or end == len(input_tensor):

            print(
                f"AI processed: {end}/{len(input_tensor)} packets"
            )


predicted_classes = np.array(
    predicted_classes
)

prediction_probabilities = np.array(
    prediction_probabilities
)


# ===============================================================
# 10. BUILD FINAL RESULTS DATAFRAME
# ===============================================================

results = []

for index, packet in enumerate(packets):

    predicted_id = int(
        predicted_classes[index]
    )

    predicted_quality = CLASS_NAMES[
        predicted_id
    ]

    probabilities = prediction_probabilities[
        index
    ]

    actual_quality = packet[
        "actual_quality"
    ]

    recommendation = get_recommendation(
        predicted_quality
    )

    results.append({

        "packet_id": index + 1,

        "snr_db": packet["snr_db"],

        "noise_variance": packet["noise_variance"],

        "pilot_gain_db": packet["pilot_gain_db"],

        "actual_ber": packet["actual_ber"],

        "bit_errors": packet["bit_errors"],

        "actual_quality": actual_quality,

        "predicted_quality": predicted_quality,

        "prediction_confidence": float(
            np.max(probabilities)
        ),

        "probability_good": float(
            probabilities[0]
        ),

        "probability_moderate": float(
            probabilities[1]
        ),

        "probability_poor": float(
            probabilities[2]
        ),

        "recommendation": recommendation,

        "prediction_correct": (
            actual_quality == predicted_quality
        ),
    })


df = pd.DataFrame(results)


# ===============================================================
# 11. OVERALL CLASSIFICATION METRICS
# ===============================================================

y_true = df["actual_quality"]

y_pred = df["predicted_quality"]

overall_accuracy = accuracy_score(
    y_true,
    y_pred,
)

precision, recall, f1, support = (
    precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASS_NAMES,
        zero_division=0,
    )
)

macro_precision = precision.mean()

macro_recall = recall.mean()

macro_f1 = f1.mean()


print("\n")
print("=" * 72)
print("                 OVERALL EVALUATION")
print("=" * 72)

print(f"\nTotal packets       : {len(df)}")

print(
    f"Overall average BER : {df['actual_ber'].mean():.6f}"
)

print(
    f"Overall accuracy    : {overall_accuracy:.4f} "
    f"({overall_accuracy:.2%})"
)

print(
    f"Macro precision     : {macro_precision:.4f}"
)

print(
    f"Macro recall        : {macro_recall:.4f}"
)

print(
    f"Macro F1-score      : {macro_f1:.4f}"
)


# ===============================================================
# 12. DETAILED CLASSIFICATION REPORT
# ===============================================================

print("\n")
print("=" * 72)
print("              CLASSIFICATION REPORT")
print("=" * 72)

report_text = classification_report(
    y_true,
    y_pred,
    labels=CLASS_NAMES,
    target_names=CLASS_NAMES,
    zero_division=0,
)

print(report_text)

report_dict = classification_report(
    y_true,
    y_pred,
    labels=CLASS_NAMES,
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0,
)

report_df = pd.DataFrame(
    report_dict
).transpose()


# ===============================================================
# 13. CONFUSION MATRIX
# ===============================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=CLASS_NAMES,
)

confusion_df = pd.DataFrame(
    cm,

    index=[
        f"Actual {name}"
        for name in CLASS_NAMES
    ],

    columns=[
        f"Predicted {name}"
        for name in CLASS_NAMES
    ],
)


print("\n")
print("=" * 72)
print("                 CONFUSION MATRIX")
print("=" * 72)

print(confusion_df.to_string())


# ===============================================================
# 14. PERFORMANCE AT EACH SNR LEVEL
# ===============================================================

print("\n")
print("=" * 72)
print("              PERFORMANCE BY SNR")
print("=" * 72)

snr_results = []

for snr in SNR_VALUES:

    subset = df[
        df["snr_db"] == snr
    ]

    actual = subset[
        "actual_quality"
    ]

    predicted = subset[
        "predicted_quality"
    ]

    accuracy = accuracy_score(
        actual,
        predicted,
    )

    p, r, f, _ = precision_recall_fscore_support(
        actual,
        predicted,
        labels=CLASS_NAMES,
        zero_division=0,
    )

    snr_results.append({

        "snr_db": snr,

        "average_ber": subset[
            "actual_ber"
        ].mean(),

        "accuracy": accuracy,

        "macro_precision": p.mean(),

        "macro_recall": r.mean(),

        "macro_f1": f.mean(),

        "average_confidence": subset[
            "prediction_confidence"
        ].mean(),
    })


snr_summary = pd.DataFrame(
    snr_results
)

print(
    snr_summary.round(5).to_string(
        index=False
    )
)


# ===============================================================
# 15. SAVE CSV REPORTS
# ===============================================================

print("\n")
print("=" * 72)
print("                  SAVING RESULTS")
print("=" * 72)

df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "integrated_6g_results.csv",
    ),
    index=False,
)

snr_summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "integrated_6g_snr_summary.csv",
    ),
    index=False,
)

report_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "integrated_6g_classification_report.csv",
    ),
)

confusion_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "integrated_6g_confusion_matrix.csv",
    ),
)


# ===============================================================
# 16. CONFUSION MATRIX VISUALIZATION
# ===============================================================

fig, ax = plt.subplots(
    figsize=(8, 6)
)

image = ax.imshow(
    cm,
    interpolation="nearest",
)

ax.set_title(
    "AI Wireless Channel Quality - Confusion Matrix",
    fontsize=13,
    pad=15,
)

fig.colorbar(
    image,
    ax=ax,
)

ax.set_xticks(
    np.arange(len(CLASS_NAMES))
)

ax.set_yticks(
    np.arange(len(CLASS_NAMES))
)

ax.set_xticklabels(
    CLASS_NAMES
)

ax.set_yticklabels(
    CLASS_NAMES
)

ax.set_xlabel(
    "Predicted Channel Quality"
)

ax.set_ylabel(
    "Actual Channel Quality"
)

threshold = cm.max() / 2 if cm.max() > 0 else 0

for i in range(len(CLASS_NAMES)):

    for j in range(len(CLASS_NAMES)):

        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color=(
                "white"
                if cm[i, j] > threshold
                else "black"
            ),
            fontsize=12,
        )

fig.tight_layout()

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "integrated_6g_confusion_matrix.png",
    ),
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ===============================================================
# 17. SNR VS ACTUAL BER VISUALIZATION
# ===============================================================

fig, ax = plt.subplots(
    figsize=(9, 5)
)

ax.plot(
    snr_summary["snr_db"],
    snr_summary["average_ber"],
    marker="o",
    linewidth=2,
    label="Average actual BER",
)

ax.set_title(
    "Wireless Channel BER vs SNR"
)

ax.set_xlabel(
    "SNR (dB)"
)

ax.set_ylabel(
    "Average Bit Error Rate"
)

ax.set_yscale("log")

ax.grid(
    True,
    which="both",
    linestyle="--",
    alpha=0.5,
)

ax.legend()

fig.tight_layout()

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "integrated_6g_ber_vs_snr.png",
    ),
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ===============================================================
# 18. AI ACCURACY VS SNR VISUALIZATION
# ===============================================================

fig, ax = plt.subplots(
    figsize=(9, 5)
)

ax.plot(
    snr_summary["snr_db"],
    snr_summary["accuracy"] * 100,
    marker="o",
    linewidth=2,
    label="AI prediction accuracy",
)

ax.set_title(
    "AI Channel Quality Prediction Accuracy vs SNR"
)

ax.set_xlabel(
    "SNR (dB)"
)

ax.set_ylabel(
    "Prediction Accuracy (%)"
)

ax.set_ylim(
    0,
    105,
)

ax.grid(
    True,
    linestyle="--",
    alpha=0.5,
)

ax.legend()

fig.tight_layout()

fig.savefig(
    os.path.join(
        OUTPUT_DIR,
        "integrated_6g_accuracy_vs_snr.png",
    ),
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ===============================================================
# 19. FINAL EXPERIMENT REPORT
# ===============================================================

print("\n")
print("=" * 72)
print("              GENERATED OUTPUT FILES")
print("=" * 72)

output_files = [

    "integrated_6g_results.csv",

    "integrated_6g_snr_summary.csv",

    "integrated_6g_classification_report.csv",

    "integrated_6g_confusion_matrix.csv",

    "integrated_6g_confusion_matrix.png",

    "integrated_6g_ber_vs_snr.png",

    "integrated_6g_accuracy_vs_snr.png",
]

for filename in output_files:

    print(
        os.path.join(
            OUTPUT_DIR,
            filename,
        )
    )


print("\n")
print("=" * 72)
print("             FINAL EXPERIMENT SUMMARY")
print("=" * 72)

print(f"Total packets tested : {len(df)}")

print(f"AI accuracy          : {overall_accuracy:.2%}")

print(f"Macro F1-score       : {macro_f1:.4f}")

print(
    f"Average BER          : {df['actual_ber'].mean():.6f}"
)

print("\nEXPERIMENT 20 - PHASE 2 COMPLETED")

print("=" * 72)
