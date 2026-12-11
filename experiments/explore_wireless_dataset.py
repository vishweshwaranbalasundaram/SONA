
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# EXPERIMENT 17: DATASET EXPLORATION & FEATURE ENGINEERING
# ============================================================

INPUT_PATH = "outputs/wireless_channel_dataset.csv"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 68)
print("EXPERIMENT 17: WIRELESS DATASET EXPLORATION")
print("=" * 68)

# -------------------- LOAD DATASET --------------------------

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_PATH}\n"
        "Run Experiment 16 first."
    )

df = pd.read_csv(INPUT_PATH)

print("\n1. DATASET OVERVIEW")
print("-" * 50)

print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head().to_string(index=False))

print("\nData types:")
print(df.dtypes)

# -------------------- DATA QUALITY -------------------------

print("\n2. DATA QUALITY CHECKS")
print("-" * 50)

print("\nMissing values:")
print(df.isnull().sum())

print("\nInfinite values:")
numeric_df = df.select_dtypes(include=[np.number])

print(
    np.isinf(numeric_df).sum()
)

print("\nDuplicate rows:", df.duplicated().sum())

print("\nDescriptive statistics:")
print(df.describe().round(4).to_string())

# -------------------- CLASS DISTRIBUTION -------------------

print("\n3. CHANNEL QUALITY DISTRIBUTION")
print("-" * 50)

class_counts = df["quality_label"].value_counts()

class_percentages = (
    df["quality_label"].value_counts(normalize=True) * 100
)

for label in ["Good", "Moderate", "Poor"]:

    subset = df[df["quality_label"] == label]

    sample = subset.sample(
        min(2000, len(subset)),
        random_state=42
    )

    plt.scatter(
        sample["snr_db"],
        sample["actual_ber"],
        alpha=0.35,
        label=label
    )

# -------------------- FEATURE RELATIONSHIPS ----------------

print("\n4. FEATURE RELATIONSHIPS")
print("-" * 50)

print(
    "\nAverage measurements by channel quality:"
)

grouped = df.groupby("quality_label")[
    [
        "snr_db",
        "pilot_gain_db",
        "estimated_snr_db",
        "actual_ber"
    ]
].mean()

print(grouped.round(5).to_string())

print("\nCorrelation with actual BER:")

ber_correlation = (
    df.select_dtypes(include=[np.number])
    .corr()["actual_ber"]
    .sort_values(ascending=False)
)

print(ber_correlation.round(4).to_string())

# -------------------- REDUNDANCY CHECK --------------------

print("\n5. FEATURE REDUNDANCY CHECK")
print("-" * 50)

expected_noise = 10.0 ** (-df["snr_db"] / 10.0)

noise_difference = np.abs(
    df["noise_variance"] - expected_noise
).max()

expected_estimated_snr = (
    df["pilot_gain_db"] + df["snr_db"]
)

estimated_snr_difference = np.abs(
    df["estimated_snr_db"] - expected_estimated_snr
).max()

print(
    "Maximum noise-variance formula difference:",
    f"{noise_difference:.8e}"
)

print(
    "Maximum estimated-SNR formula difference:",
    f"{estimated_snr_difference:.8e}"
)

print(
    "\nThese columns are mathematically related."
)

# -------------------- FEATURE ENGINEERING ------------------

print("\n6. FEATURE ENGINEERING")
print("-" * 50)

engineered = df.copy()

# Convert pilot phase into circular coordinates.
# This avoids treating -pi and +pi as distant values.
engineered["pilot_phase_sin"] = np.sin(
    engineered["pilot_phase_rad"]
)

engineered["pilot_phase_cos"] = np.cos(
    engineered["pilot_phase_rad"]
)

# Convert channel gain from dB into linear power.
engineered["channel_gain_linear"] = (
    10.0 ** (engineered["pilot_gain_db"] / 10.0)
)

# Convert SNR from dB into linear scale.
engineered["snr_linear"] = (
    10.0 ** (engineered["snr_db"] / 10.0)
)

# Encode target class for numerical analysis.
engineered["quality_code"] = (
    engineered["quality_label"]
    .map({
        "Good": 0,
        "Moderate": 1,
        "Poor": 2
    })
)

# Keep the original CSV untouched.
# Actual BER and quality label are targets, not input features.

engineered_path = os.path.join(
    OUTPUT_DIR,
    "wireless_channel_engineered.csv"
)

engineered.to_csv(
    engineered_path,
    index=False
)

print("New features created:")
print("- pilot_phase_sin")
print("- pilot_phase_cos")
print("- channel_gain_linear")
print("- snr_linear")
print("- quality_code")

print("\nEngineered dataset saved:")
print(engineered_path)

# -------------------- VISUALIZATION 1 ----------------------

print("\n7. GENERATING VISUALIZATIONS")
print("-" * 50)

fig, axes = plt.subplots(
    2,
    2,
    figsize=(13, 9)
)

axes[0, 0].hist(
    df["snr_db"],
    bins=40,
    edgecolor="black"
)
axes[0, 0].set_title("SNR Distribution")
axes[0, 0].set_xlabel("SNR (dB)")
axes[0, 0].set_ylabel("Samples")

axes[0, 1].hist(
    df["pilot_gain_db"],
    bins=40,
    edgecolor="black"
)
axes[0, 1].set_title("Pilot Channel Gain Distribution")
axes[0, 1].set_xlabel("Channel Gain (dB)")
axes[0, 1].set_ylabel("Samples")

axes[1, 0].hist(
    df["actual_ber"],
    bins=50,
    edgecolor="black"
)
axes[1, 0].set_title("Packet BER Distribution")
axes[1, 0].set_xlabel("Actual BER")
axes[1, 0].set_ylabel("Samples")

axes[1, 1].hist(
    df["estimated_snr_db"],
    bins=40,
    edgecolor="black"
)
axes[1, 1].set_title("Estimated SNR Distribution")
axes[1, 1].set_xlabel("Estimated SNR (dB)")
axes[1, 1].set_ylabel("Samples")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/dataset_feature_distributions.png",
    dpi=200
)

plt.close()

# -------------------- VISUALIZATION 2 ----------------------

plt.figure(figsize=(9, 6))

for label in ["Good", "Moderate", "Poor"]:

    subset = df[df["quality_label"] == label]

    plt.scatter(
        subset["snr_db"].sample(
            min(2000, len(subset)),
            random_state=42
        ),
        subset["actual_ber"].sample(
            min(2000, len(subset)),
            random_state=42
        ),
        alpha=0.35,
        label=label
    )

plt.xlabel("SNR (dB)")
plt.ylabel("Actual Packet BER")
plt.title("SNR vs Packet BER by Channel Quality")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/dataset_snr_vs_ber.png",
    dpi=200
)

plt.close()

# -------------------- VISUALIZATION 3 ----------------------

correlation_columns = [
    "snr_db",
    "noise_variance",
    "pilot_gain_db",
    "pilot_phase_rad",
    "estimated_snr_db",
    "actual_ber",
    "quality_code",
    "channel_gain_linear",
    "snr_linear"
]

correlation_matrix = engineered[
    correlation_columns
].corr()

plt.figure(figsize=(11, 8))

image = plt.imshow(
    correlation_matrix,
    interpolation="nearest",
    aspect="auto",
    vmin=-1,
    vmax=1
)

plt.colorbar(image, label="Correlation")

plt.xticks(
    range(len(correlation_columns)),
    correlation_columns,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(correlation_columns)),
    correlation_columns
)

plt.title("Wireless Dataset Feature Correlation")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/dataset_correlation_heatmap.png",
    dpi=200
)

plt.close()

# -------------------- VISUALIZATION 4 ----------------------

plt.figure(figsize=(9, 6))

labels = ["Good", "Moderate", "Poor"]

ber_groups = [
    df.loc[
        df["quality_label"] == label,
        "actual_ber"
    ].values
    for label in labels
]

plt.boxplot(
    ber_groups,
    tick_labels=labels,
    showfliers=False
)

plt.xlabel("Channel Quality")
plt.ylabel("Actual Packet BER")
plt.title("BER Distribution by Quality Class")
plt.grid(True, axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/dataset_ber_by_class.png",
    dpi=200
)

plt.close()

# -------------------- FINAL SUMMARY -----------------------

print("\n" + "=" * 68)
print("EXPERIMENT 17 COMPLETED")
print("=" * 68)

print("\nGenerated files:")

print("1. outputs/wireless_channel_engineered.csv")
print("2. outputs/dataset_feature_distributions.png")
print("3. outputs/dataset_snr_vs_ber.png")
print("4. outputs/dataset_correlation_heatmap.png")
print("5. outputs/dataset_ber_by_class.png")

print("\nRemember:")
print("- actual_ber is a target, not an input feature.")
print("- quality_label is a target, not an input feature.")
print("- noise_variance is derived from snr_db.")
print("- estimated_snr_db overlaps with snr_db and pilot_gain_db.")
print("- Use phase sine/cosine instead of raw phase when modelling.")

print("\nREADY FOR EXPERIMENT 18: MACHINE LEARNING")
