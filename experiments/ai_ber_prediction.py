
"""
======================================================================
NVIDIA_SONA
EXPERIMENT 24: AI-BASED BER PREDICTION AND ADAPTIVE MODULATION
======================================================================

Objective:
    Train machine-learning models to predict actual BER for:
        - BPSK
        - QPSK
        - 16-QAM

Models:
    1. Random Forest Regressor
    2. XGBoost Regressor

Simulation:
    - Single-tap Rayleigh fading
    - Noisy pilot-based channel estimation
    - Complex AWGN
    - Bayesian MMSE equalization
    - Actual packet BER measurement

Dataset:
    5,000 independent channel realizations.
    Three modulation observations per channel.
    2,048 bits per packet.

Methodology:
    - Split by channel group to prevent channel leakage.
    - Train on training groups.
    - Calibrate conservative BER estimates on validation groups.
    - Evaluate on unseen test groups.
    - Select the fastest modulation predicted to meet BER <= 1%.

Target:
    Actual BER <= 1%.

Important:
    The calibration is an empirical one-sided validation adjustment.
    It is not a formal guarantee of reliability under distribution shift.

======================================================================
"""

from pathlib import Path
import csv
import math
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor


# ================================================================
# 1. CONFIGURATION
# ================================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH = OUTPUT_DIR / "ai_ber_training_dataset.csv"

NUM_CHANNELS = 5000
BITS_PER_PACKET = 2048
BATCH_SIZE = 250

SNR_MIN = -2.0
SNR_MAX = 26.0

TARGET_BER = 0.01
CALIBRATION_QUANTILE = 0.90

RANDOM_SEED = 2026

MODULATIONS = ["BPSK", "QPSK", "16QAM"]

BITS_PER_SYMBOL = {
    "BPSK": 1,
    "QPSK": 2,
    "16QAM": 4
}

MODULATION_ORDER = {
    "BPSK": 0,
    "QPSK": 1,
    "16QAM": 2
}

rng = np.random.default_rng(RANDOM_SEED)


# ================================================================
# 2. DEVICE AND SYSTEM INFORMATION
# ================================================================

try:
    import torch

    DEVICE = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("\nSYSTEM INFORMATION")
    print("-" * 70)
    print("PyTorch device:", DEVICE)

    if DEVICE == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

except ImportError:
    DEVICE = "CPU"

    print("PyTorch not installed; NumPy simulation will use CPU.")


print("\n" + "=" * 75)
print("EXPERIMENT 24: AI-BASED BER PREDICTION")
print("=" * 75)

print("Independent channels :", NUM_CHANNELS)
print("Modulations          :", MODULATIONS)
print("Bits per packet      :", BITS_PER_PACKET)
print("SNR range            :", SNR_MIN, "to", SNR_MAX, "dB")
print("Reliability target   :", TARGET_BER)
print("Calibration quantile :", CALIBRATION_QUANTILE)


# ================================================================
# 3. CONSTELLATIONS
# ================================================================

def create_constellation(modulation):

    if modulation == "BPSK":

        points = np.array(
            [1 + 0j, -1 + 0j],
            dtype=np.complex128
        )

        labels = np.array(
            [[0], [1]],
            dtype=np.int64
        )

    elif modulation == "QPSK":

        points = np.array(
            [
                (1 + 1j) / np.sqrt(2),
                (1 - 1j) / np.sqrt(2),
                (-1 + 1j) / np.sqrt(2),
                (-1 - 1j) / np.sqrt(2)
            ],
            dtype=np.complex128
        )

        labels = np.array(
            [
                [0, 0],
                [0, 1],
                [1, 0],
                [1, 1]
            ],
            dtype=np.int64
        )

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

            points.append(
                complex(i_value, q_value) / np.sqrt(10)
            )

            labels.append(bits)

        points = np.asarray(
            points,
            dtype=np.complex128
        )

        labels = np.asarray(
            labels,
            dtype=np.int64
        )

    else:

        raise ValueError("Unknown modulation")

    return points, labels


CONSTELLATIONS = {
    modulation: create_constellation(modulation)
    for modulation in MODULATIONS
}


# ================================================================
# 4. COMPLEX GAUSSIAN GENERATOR
# ================================================================

def complex_gaussian(shape):

    real = rng.normal(
        0.0,
        1.0,
        shape
    )

    imag = rng.normal(
        0.0,
        1.0,
        shape
    )

    return (
        real + 1j * imag
    ) / np.sqrt(2.0)


# ================================================================
# 5. MODULATION
# ================================================================

def modulate(bits, modulation):

    k = BITS_PER_SYMBOL[modulation]

    points, _ = CONSTELLATIONS[modulation]

    grouped = bits.reshape(
        bits.shape[0],
        -1,
        k
    )

    weights = (
        2 ** np.arange(k - 1, -1, -1)
    )

    indices = np.sum(
        grouped * weights,
        axis=-1
    )

    return points[indices]


# ================================================================
# 6. DEMODULATION
# ================================================================

def demodulate(received, modulation):

    points, labels = CONSTELLATIONS[modulation]

    # Process in manageable batches to avoid large allocations.
    output = []

    for start in range(0, received.shape[0], 64):

        chunk = received[start:start + 64]

        distances = np.abs(
            chunk[:, :, None] - points[None, None, :]
        ) ** 2

        detected_indices = np.argmin(
            distances,
            axis=-1
        )

        detected_bits = labels[detected_indices]

        output.append(
            detected_bits.reshape(
                chunk.shape[0],
                -1
            )
        )

    return np.concatenate(
        output,
        axis=0
    )


# ================================================================
# 7. CHANNEL AND PILOT MODEL
# ================================================================

def generate_channel_observations(
    num_channels,
    snr_db
):

    """
    h ~ CN(0,1)

    Pilot:
        x_p = 1

    Pilot observation:
        y_p = h + n_p

    Noise variance:
        N0 = 1/gamma

    gamma = Es/N0
    """

    gamma = 10.0 ** (snr_db / 10.0)

    noise_variance = 1.0 / gamma

    channel = complex_gaussian(
        (num_channels,)
    )

    pilot_noise = complex_gaussian(
        (num_channels,)
    ) * np.sqrt(noise_variance)

    channel_estimate = (
        channel + pilot_noise
    )

    # Bayesian posterior for prior h ~ CN(0,1).
    posterior_mean = (
        gamma / (gamma + 1.0)
    ) * channel_estimate

    posterior_variance = (
        1.0 / (gamma + 1.0)
    )

    return (
        channel,
        channel_estimate,
        posterior_mean,
        posterior_variance,
        noise_variance
    )


# ================================================================
# 8. FEATURE ENGINEERING
# ================================================================

FEATURE_NAMES = [
    "snr_db",
    "pilot_gain_db",
    "pilot_phase_sin",
    "pilot_phase_cos",
    "posterior_gain_db",
    "posterior_phase_sin",
    "posterior_phase_cos",
    "posterior_variance",
    "effective_snr_db",
    "is_bpsk",
    "is_qpsk",
    "is_16qam"
]


def build_features(
    snr_db,
    channel_estimate,
    posterior_mean,
    posterior_variance,
    noise_variance,
    modulation
):

    pilot_gain_db = (
        20.0
        * np.log10(
            np.maximum(
                np.abs(channel_estimate),
                1e-12
            )
        )
    )

    pilot_phase = np.angle(
        channel_estimate
    )

    posterior_gain_db = (
        20.0
        * np.log10(
            np.maximum(
                np.abs(posterior_mean),
                1e-12
            )
        )
    )

    posterior_phase = np.angle(
        posterior_mean
    )

    effective_snr = (
        np.abs(posterior_mean) ** 2
        / (
            posterior_variance
            + noise_variance
        )
    )

    effective_snr_db = (
        10.0
        * np.log10(
            np.maximum(
                effective_snr,
                1e-12
            )
        )
    )

    count = len(channel_estimate)

    features = np.column_stack(
        [
            np.full(count, snr_db),

            pilot_gain_db,

            np.sin(pilot_phase),
            np.cos(pilot_phase),

            posterior_gain_db,

            np.sin(posterior_phase),
            np.cos(posterior_phase),

            np.full(
                count,
                posterior_variance
            ),

            effective_snr_db,

            np.full(
                count,
                int(modulation == "BPSK")
            ),

            np.full(
                count,
                int(modulation == "QPSK")
            ),

            np.full(
                count,
                int(modulation == "16QAM")
            )
        ]
    )

    return features


# ================================================================
# 9. SIMULATE ONE MODULATION
# ================================================================

def simulate_modulation(
    channel,
    channel_estimate,
    posterior_mean,
    posterior_variance,
    noise_variance,
    modulation
):

    """
    Same channel and pilot observations are used
    across the three modulation candidates.

    Independent payload bits and data noise are generated
    for each candidate.
    """

    num_channels = len(channel)

    k = BITS_PER_SYMBOL[modulation]

    errors = np.zeros(
        num_channels,
        dtype=np.int64
    )

    packet_errors = np.zeros(
        num_channels,
        dtype=np.int64
    )

    symbols_per_packet = (
        BITS_PER_PACKET // k
    )

    for start in range(
        0,
        num_channels,
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            num_channels
        )

        batch_size = end - start

        h = channel[start:end]

        h_mean = posterior_mean[start:end]

        bits = rng.integers(
            0,
            2,
            (
                batch_size,
                BITS_PER_PACKET
            ),
            dtype=np.int64
        )

        transmitted = modulate(
            bits,
            modulation
        )

        data_noise = complex_gaussian(
            (
                batch_size,
                symbols_per_packet
            )
        ) * np.sqrt(noise_variance)

        received = (
            h[:, None] * transmitted
            + data_noise
        )

        # Bayesian MMSE equalization.
        effective_noise = (
            noise_variance
            + posterior_variance
        )

        equalized = (
            received * np.conj(h_mean[:, None])
        ) / (
            np.abs(h_mean[:, None]) ** 2
            + effective_noise
        )

        decoded = demodulate(
            equalized,
            modulation
        )

        batch_errors = np.sum(
            decoded != bits,
            axis=1
        )

        errors[start:end] = batch_errors

        packet_errors[start:end] = (
            batch_errors > 0
        ).astype(np.int64)

    # Jeffreys-smoothed BER avoids exact zeros
    # in finite-length training samples.
    measured_ber = (
        errors + 0.5
    ) / (
        BITS_PER_PACKET + 1.0
    )

    return (
        measured_ber,
        errors,
        packet_errors,
        symbols_per_packet
    )


# ================================================================
# 10. GENERATE TRAINING DATASET
# ================================================================

def generate_dataset():

    print("\n" + "=" * 75)
    print("GENERATING WIRELESS BER DATASET")
    print("=" * 75)

    rows = []

    for channel_id in range(NUM_CHANNELS):

        if (channel_id + 1) % 500 == 0:

            print(
                f"Generated channel groups: "
                f"{channel_id + 1}/{NUM_CHANNELS}"
            )

        snr_db = float(
            rng.uniform(
                SNR_MIN,
                SNR_MAX
            )
        )

        (
            channel,
            channel_estimate,
            posterior_mean,
            posterior_variance,
            noise_variance
        ) = generate_channel_observations(
            1,
            snr_db
        )

        for modulation in MODULATIONS:

            features = build_features(
                snr_db,
                channel_estimate,
                posterior_mean,
                posterior_variance,
                noise_variance,
                modulation
            )

            (
                measured_ber,
                errors,
                packet_errors,
                symbols_per_packet
            ) = simulate_modulation(
                channel,
                channel_estimate,
                posterior_mean,
                posterior_variance,
                noise_variance,
                modulation
            )

            actual_ber = float(
                errors[0] / BITS_PER_PACKET
            )

            smoothed_ber = float(
                measured_ber[0]
            )

            throughput = (
                BITS_PER_PACKET - errors[0]
            ) / symbols_per_packet

            row = {
                "channel_id": channel_id,
                "snr_db": snr_db,
                "modulation": modulation,

                "actual_ber": actual_ber,
                "smoothed_ber": smoothed_ber,

                "log_ber": math.log10(
                    smoothed_ber
                ),

                "packet_error": int(
                    packet_errors[0]
                ),

                "throughput": throughput
            }

            for index, name in enumerate(FEATURE_NAMES):

                row[name] = float(
                    features[0, index]
                )

            rows.append(row)

    dataframe = pd.DataFrame(rows)

    dataframe.to_csv(
        DATASET_PATH,
        index=False
    )

    print("\nDATASET GENERATED")

    print("Rows:", len(dataframe))
    print("Channel groups:", NUM_CHANNELS)
    print("Modulation observations:", len(MODULATIONS))
    print("Dataset shape:", dataframe.shape)

    print("\nACTUAL BER DISTRIBUTION")

    print(
        dataframe.groupby("modulation")["actual_ber"]
        .describe()
    )

    print("\nSaved:", DATASET_PATH)

    return dataframe


# ================================================================
# 11. GROUP-BASED TRAIN / VALIDATION / TEST SPLIT
# ================================================================

def split_dataset(dataframe):

    """
    Keep every modulation observation from one channel
    in the same split.

    This prevents the same channel realization from
    appearing in training and test datasets.
    """

    groups = dataframe["channel_id"].values

    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=RANDOM_SEED
    )

    train_val_indices, test_indices = next(
        first_split.split(
            dataframe,
            groups=groups
        )
    )

    train_val = dataframe.iloc[
        train_val_indices
    ].copy()

    test = dataframe.iloc[
        test_indices
    ].copy()

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.1765,
        random_state=RANDOM_SEED + 1
    )

    train_indices, val_indices = next(
        second_split.split(
            train_val,
            groups=train_val["channel_id"].values
        )
    )

    train = train_val.iloc[
        train_indices
    ].copy()

    validation = train_val.iloc[
        val_indices
    ].copy()

    print("\nDATASET SPLIT")
    print("-" * 70)

    print(
        "Training rows   :",
        len(train)
    )

    print(
        "Validation rows :",
        len(validation)
    )

    print(
        "Testing rows    :",
        len(test)
    )

    print(
        "Training groups :",
        train["channel_id"].nunique()
    )

    print(
        "Validation groups:",
        validation["channel_id"].nunique()
    )

    print(
        "Testing groups  :",
        test["channel_id"].nunique()
    )

    return train, validation, test


# ================================================================
# 12. TRAINING FEATURES
# ================================================================

def get_training_arrays(dataframe):

    X = dataframe[
        FEATURE_NAMES
    ].values

    y = dataframe[
        "log_ber"
    ].values

    groups = dataframe[
        "channel_id"
    ].values

    return X, y, groups


# ================================================================
# 13. TRAIN RANDOM FOREST
# ================================================================

def train_random_forest(
    X_train,
    y_train
):

    print("\nTRAINING RANDOM FOREST")
    print("-" * 70)

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=18,
        min_samples_leaf=3,
        max_features=0.9,
        n_jobs=-1,
        random_state=RANDOM_SEED
    )

    model.fit(
        X_train,
        y_train
    )

    print("Random Forest training complete.")

    return model


# ================================================================
# 14. TRAIN XGBOOST
# ================================================================

def train_xgboost(
    X_train,
    y_train
):

    print("\nTRAINING XGBOOST")
    print("-" * 70)

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=400,
        max_depth=6,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.90,
        reg_lambda=2.0,
        n_jobs=4,
        random_state=RANDOM_SEED,
        verbosity=0
    )

    model.fit(
        X_train,
        y_train
    )

    print("XGBoost training complete.")

    return model


# ================================================================
# 15. VALIDATION CALIBRATION
# ================================================================

def calibrate_model(
    model,
    X_validation,
    y_validation
):

    """
    Model predicts log10(smoothed BER).

    Residual:
        actual log BER - predicted log BER

    Use the 90th percentile of validation residuals
    as a one-sided empirical upward adjustment.

    Upper prediction:
        predicted log BER + calibration offset

    This is an empirical calibration adjustment,
    not a distribution-free guarantee.
    """

    predicted = model.predict(
        X_validation
    )

    residuals = (
        y_validation - predicted
    )

    offset = float(
        np.quantile(
            residuals,
            CALIBRATION_QUANTILE
        )
    )

    print(
        f"Calibration offset "
        f"({CALIBRATION_QUANTILE:.0%}): {offset:.4f}"
    )

    return offset


# ================================================================
# 16. MODEL EVALUATION
# ================================================================

def evaluate_model(
    name,
    model,
    offset,
    test
):

    X_test = test[
        FEATURE_NAMES
    ].values

    y_test = test[
        "log_ber"
    ].values

    prediction = model.predict(
        X_test
    )

    upper_prediction = (
        prediction + offset
    )

    mae = mean_absolute_error(
        y_test,
        prediction
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            prediction
        )
    )

    r2 = r2_score(
        y_test,
        prediction
    )

    # Evaluate empirical coverage of the calibrated
    # upper prediction on unseen test data.
    coverage = np.mean(
        y_test <= upper_prediction
    )

    print("\n" + "=" * 75)
    print(name, "TEST PERFORMANCE")
    print("=" * 75)

    print(f"Log-BER MAE       : {mae:.5f}")
    print(f"Log-BER RMSE      : {rmse:.5f}")
    print(f"R-squared         : {r2:.5f}")
    print(f"Upper-bound coverage: {coverage:.4f}")

    return {
        "model": name,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "coverage": coverage
    }


# ================================================================
# 17. ADAPTIVE MODULATION EVALUATION
# ================================================================

def evaluate_adaptive_controller(
    name,
    model,
    calibration_offset,
    test
):

    """
    For each unseen channel group:

        1. Predict BER for BPSK.
        2. Predict BER for QPSK.
        3. Predict BER for 16-QAM.
        4. Apply calibration offset.
        5. Select the highest-rate modulation whose
           conservative predicted BER <= target.

    If none pass, use BPSK as a fallback.

    The fallback does not guarantee target compliance.
    """

    data = test.copy()

    X = data[
        FEATURE_NAMES
    ].values

    predicted_log_ber = model.predict(
        X
    )

    data["predicted_log_ber"] = predicted_log_ber

    data["upper_predicted_ber"] = np.clip(
        10.0 ** (
            predicted_log_ber + calibration_offset
        ),
        0.0,
        1.0
    )

    chosen_rows = []

    # Highest throughput first.
    candidate_order = [
        "16QAM",
        "QPSK",
        "BPSK"
    ]

    for channel_id, group in data.groupby(
        "channel_id",
        sort=False
    ):

        selected_row = None

        for modulation in candidate_order:

            candidate = group[
                group["modulation"] == modulation
            ]

            if candidate.empty:
                continue

            candidate = candidate.iloc[0]

            if (
                candidate["upper_predicted_ber"]
                <= TARGET_BER
            ):

                selected_row = candidate
                break

        # BPSK fallback.
        if selected_row is None:

            selected_row = group[
                group["modulation"] == "BPSK"
            ].iloc[0]

        chosen_rows.append(
            selected_row
        )

    chosen = pd.DataFrame(
        chosen_rows
    )

    actual_ber = float(
        chosen["actual_ber"].mean()
    )

    actual_packet_error_rate = float(
        chosen["packet_error"].mean()
    )

    throughput = float(
        chosen["throughput"].mean()
    )

    target_met = (
        actual_ber <= TARGET_BER
    )

    counts = (
        chosen["modulation"]
        .value_counts()
        .to_dict()
    )

    print("\n" + "=" * 75)
    print(name, "ADAPTIVE CONTROLLER")
    print("=" * 75)

    print("Test channels:", len(chosen))

    print(f"Actual BER     : {actual_ber:.6e}")

    print(
        f"Packet error rate: "
        f"{actual_packet_error_rate:.4f}"
    )

    print(
        f"Throughput     : {throughput:.4f} bits/channel use"
    )

    print(
        "Reliability target:",
        "MET" if target_met else "NOT MET"
    )

    print("\nMODULATION SELECTION")

    for modulation in MODULATIONS:

        print(
            f"{modulation:8s}: "
            f"{counts.get(modulation, 0)}"
        )

    summary = {
        "controller": name,
        "actual_ber": actual_ber,
        "packet_error_rate": actual_packet_error_rate,
        "throughput": throughput,
        "target_met": target_met,
        "bpsk_selected": counts.get("BPSK", 0),
        "qpsk_selected": counts.get("QPSK", 0),
        "qam16_selected": counts.get("16QAM", 0)
    }

    return summary, chosen


# ================================================================
# 18. FIXED MODULATION BASELINES
# ================================================================

def evaluate_fixed_modulations(test):

    rows = []

    print("\nFIXED MODULATION TEST BASELINES")
    print("-" * 75)

    for modulation in MODULATIONS:

        subset = test[
            test["modulation"] == modulation
        ]

        ber = float(
            subset["actual_ber"].mean()
        )

        per = float(
            subset["packet_error"].mean()
        )

        throughput = float(
            subset["throughput"].mean()
        )

        target_met = (
            ber <= TARGET_BER
        )

        print(
            f"{modulation:8s} | "
            f"BER {ber:.6e} | "
            f"PER {per:.4f} | "
            f"Throughput {throughput:.4f} | "
            f"{'MET' if target_met else 'MISSED'}"
        )

        rows.append({
            "controller": f"Fixed {modulation}",
            "actual_ber": ber,
            "packet_error_rate": per,
            "throughput": throughput,
            "target_met": target_met
        })

    return rows


# ================================================================
# 19. FEATURE IMPORTANCE
# ================================================================

def plot_feature_importance(
    rf_model,
    xgb_model
):

    rf_importance = rf_model.feature_importances_

    xgb_importance = xgb_model.feature_importances_

    positions = np.arange(
        len(FEATURE_NAMES)
    )

    plt.figure(figsize=(12, 7))

    width = 0.38

    plt.barh(
        positions - width / 2,
        rf_importance,
        height=width,
        label="Random Forest"
    )

    plt.barh(
        positions + width / 2,
        xgb_importance,
        height=width,
        label="XGBoost"
    )

    plt.yticks(
        positions,
        FEATURE_NAMES
    )

    plt.xlabel("Feature Importance")
    plt.title("Experiment 24: Feature Importance")

    plt.legend()
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "ai_ber_feature_importance.png",
        dpi=200
    )

    plt.close()


# ================================================================
# 20. MODEL COMPARISON GRAPH
# ================================================================

def plot_model_comparison(metrics):

    names = [
        item["model"]
        for item in metrics
    ]

    mae = [
        item["mae"]
        for item in metrics
    ]

    plt.figure(figsize=(8, 5))

    plt.bar(
        names,
        mae
    )

    plt.ylabel("Log-BER Mean Absolute Error")
    plt.title("Experiment 24: Model Prediction Error")

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "ai_ber_model_comparison.png",
        dpi=200
    )

    plt.close()


# ================================================================
# 21. ADAPTIVE CONTROLLER GRAPH
# ================================================================

def plot_controller_comparison(summaries):

    names = [
        item["controller"]
        for item in summaries
    ]

    ber = [
        max(item["actual_ber"], 1e-7)
        for item in summaries
    ]

    throughput = [
        item["throughput"]
        for item in summaries
    ]

    plt.figure(figsize=(11, 6))

    positions = np.arange(
        len(names)
    )

    plt.bar(
        positions,
        ber
    )

    plt.axhline(
        TARGET_BER,
        linestyle="--",
        label="BER target (1%)"
    )

    plt.xticks(
        positions,
        names,
        rotation=25,
        ha="right"
    )

    plt.yscale("log")

    plt.ylabel("Actual BER")
    plt.title("Experiment 24: Reliability Comparison")

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "ai_ber_controller_ber.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(11, 6))

    plt.bar(
        positions,
        throughput
    )

    plt.xticks(
        positions,
        names,
        rotation=25,
        ha="right"
    )

    plt.ylabel("Effective Throughput (bits/channel use)")
    plt.title("Experiment 24: Throughput Comparison")

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "ai_ber_controller_throughput.png",
        dpi=200
    )

    plt.close()


# ================================================================
# 22. SAVE SUMMARY
# ================================================================

def save_summary(
    model_metrics,
    controller_summaries
):

    pd.DataFrame(
        model_metrics
    ).to_csv(
        OUTPUT_DIR / "ai_ber_model_metrics.csv",
        index=False
    )

    pd.DataFrame(
        controller_summaries
    ).to_csv(
        OUTPUT_DIR / "ai_ber_controller_summary.csv",
        index=False
    )


# ================================================================
# 23. MAIN
# ================================================================

def main():

    # ------------------------------------------------------------
    # Dataset generation.
    # ------------------------------------------------------------

    dataframe = generate_dataset()

    # ------------------------------------------------------------
    # Split data by channel realization.
    # ------------------------------------------------------------

    train, validation, test = split_dataset(
        dataframe
    )

    X_train, y_train, _ = get_training_arrays(
        train
    )

    X_validation, y_validation, _ = get_training_arrays(
        validation
    )

    X_test, y_test, _ = get_training_arrays(
        test
    )

    # ------------------------------------------------------------
    # Train models.
    # ------------------------------------------------------------

    rf_model = train_random_forest(
        X_train,
        y_train
    )

    xgb_model = train_xgboost(
        X_train,
        y_train
    )

    # ------------------------------------------------------------
    # Calibrate using validation data.
    # ------------------------------------------------------------

    print("\n" + "=" * 75)
    print("CALIBRATING BER PREDICTIONS")
    print("=" * 75)

    rf_offset = calibrate_model(
        rf_model,
        X_validation,
        y_validation
    )

    xgb_offset = calibrate_model(
        xgb_model,
        X_validation,
        y_validation
    )

    # ------------------------------------------------------------
    # Test model predictions.
    # ------------------------------------------------------------

    rf_metrics = evaluate_model(
        "Random Forest",
        rf_model,
        rf_offset,
        test
    )

    xgb_metrics = evaluate_model(
        "XGBoost",
        xgb_model,
        xgb_offset,
        test
    )

    model_metrics = [
        rf_metrics,
        xgb_metrics
    ]

    # ------------------------------------------------------------
    # Save trained models.
    # ------------------------------------------------------------

    joblib.dump(
        rf_model,
        OUTPUT_DIR / "ai_ber_random_forest.joblib"
    )

    joblib.dump(
        xgb_model,
        OUTPUT_DIR / "ai_ber_xgboost.joblib"
    )

    joblib.dump(
        {
            "rf_offset": rf_offset,
            "xgb_offset": xgb_offset,
            "feature_names": FEATURE_NAMES,
            "target_ber": TARGET_BER
        },
        OUTPUT_DIR / "ai_ber_calibration.joblib"
    )

    # ------------------------------------------------------------
    # Fixed modulation baselines.
    # ------------------------------------------------------------

    fixed_summaries = evaluate_fixed_modulations(
        test
    )

    # ------------------------------------------------------------
    # Adaptive controllers.
    # ------------------------------------------------------------

    rf_summary, rf_choices = evaluate_adaptive_controller(
        "Random Forest",
        rf_model,
        rf_offset,
        test
    )

    xgb_summary, xgb_choices = evaluate_adaptive_controller(
        "XGBoost",
        xgb_model,
        xgb_offset,
        test
    )

    controller_summaries = (
        fixed_summaries
        + [
            rf_summary,
            xgb_summary
        ]
    )

    # ------------------------------------------------------------
    # Save chosen test decisions.
    # ------------------------------------------------------------

    rf_choices.assign(
        controller="Random Forest"
    ).to_csv(
        OUTPUT_DIR / "ai_ber_rf_test_decisions.csv",
        index=False
    )

    xgb_choices.assign(
        controller="XGBoost"
    ).to_csv(
        OUTPUT_DIR / "ai_ber_xgb_test_decisions.csv",
        index=False
    )

    # ------------------------------------------------------------
    # Generate graphs.
    # ------------------------------------------------------------

    plot_feature_importance(
        rf_model,
        xgb_model
    )

    plot_model_comparison(
        model_metrics
    )

    plot_controller_comparison(
        controller_summaries
    )

    save_summary(
        model_metrics,
        controller_summaries
    )

    # ------------------------------------------------------------
    # Final summary.
    # ------------------------------------------------------------

    print("\n" + "=" * 100)
    print("EXPERIMENT 24 COMPLETED")
    print("=" * 100)

    print(
        f"{'Controller':20s}"
        f"{'BER':>14s}"
        f"{'PER':>12s}"
        f"{'Throughput':>15s}"
        f"{'Target':>12s}"
    )

    print("-" * 100)

    for item in controller_summaries:

        print(
            f"{item['controller']:20s}"
            f"{item['actual_ber']:>14.6e}"
            f"{item['packet_error_rate']:>12.4f}"
            f"{item['throughput']:>15.4f}"
            f"{'MET' if item['target_met'] else 'MISSED':>12s}"
        )

    print("\nGENERATED FILES")

    output_files = [
        "ai_ber_training_dataset.csv",
        "ai_ber_model_metrics.csv",
        "ai_ber_controller_summary.csv",
        "ai_ber_random_forest.joblib",
        "ai_ber_xgboost.joblib",
        "ai_ber_calibration.joblib",
        "ai_ber_rf_test_decisions.csv",
        "ai_ber_xgb_test_decisions.csv",
        "ai_ber_feature_importance.png",
        "ai_ber_model_comparison.png",
        "ai_ber_controller_ber.png",
        "ai_ber_controller_throughput.png"
    ]

    for filename in output_files:

        print(" -", filename)

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nEXPERIMENT 24 FINISHED SUCCESSFULLY")


if __name__ == "__main__":

    main()
