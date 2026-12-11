"""\
NVIDIA_SONA — Experiment 26
Jointly calibrated, outage-aware AI link adaptation.

Uses the Experiment 24 dataset to train one BER regressor per modulation,
then generates independent calibration and test channel realizations.

Simulation assumptions:
- Single-tap Rayleigh block fading, constant over one channel group.
- One known unit-energy pilot per channel group.
- Complex AWGN with Es/N0 convention and unit-energy constellations.
- Bayesian MMSE channel estimate and linear MMSE equalizer.
- BPSK, Gray-coded QPSK and Gray-coded square 16-QAM.
- Repeated independent payload packets per channel group.

The controller chooses the highest-rate modulation whose joint-calibrated
upper BER estimate is <= TARGET_BER. If none qualifies, it declares OUTAGE.
An outage has no measured BER/PER because no payload was transmitted; its
goodput contribution is zero.

NumPy and scikit-learn run on CPU. This script does not use CUDA.
This is an educational simulator, not a 3GPP-compliant NR implementation.
"""

from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(parents=True, exist_ok=True)
TRAIN_DATASET = OUTPUT / "ai_ber_training_dataset.csv"

MODULATIONS = ("BPSK", "QPSK", "16QAM")
BITS_PER_SYMBOL = {"BPSK": 1, "QPSK": 2, "16QAM": 4}
FEATURES = [
    "snr_db",
    "pilot_gain_db",
    "pilot_phase_sin",
    "pilot_phase_cos",
    "posterior_gain_db",
    "posterior_phase_sin",
    "posterior_phase_cos",
    "posterior_variance",
    "effective_snr_db",
]

TARGET_BER = 0.01
CALIBRATION_ALPHA = 0.05
NUM_CALIBRATION_CHANNELS = 600
NUM_TEST_CHANNELS = 1200
REPEATS_PER_CHANNEL = 12
BITS_PER_PACKET = 2048
BOOTSTRAP_REPLICATES = 1000
SNR_MIN_DB = -2.0
SNR_MAX_DB = 26.0
SEED = 2601

SNR_BANDS = {
    "Low": (-np.inf, 8.0),
    "Medium": (8.0, 17.0),
    "High": (17.0, np.inf),
}


# ---------------------------------------------------------------------
# 2. Constellations and general helpers
# ---------------------------------------------------------------------

def create_constellations() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return unit-average-energy constellations and bit labels."""
    constellations: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # BPSK: 0 -> +1, 1 -> -1.
    constellations["BPSK"] = (
        np.array([1 + 0j, -1 + 0j], dtype=np.complex128),
        np.array([[0], [1]], dtype=np.int8),
    )

    # Gray-coded QPSK: adjacent points differ by one bit.
    qpsk_points = np.array(
        [
            (1 + 1j) / np.sqrt(2),
            (1 - 1j) / np.sqrt(2),
            (-1 + 1j) / np.sqrt(2),
            (-1 - 1j) / np.sqrt(2),
        ],
        dtype=np.complex128,
    )
    qpsk_labels = np.array(
        [[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int8
    )
    constellations["QPSK"] = (qpsk_points, qpsk_labels)

    # Gray-coded 4-PAM on I and Q axes; normalization gives Es = 1.
    gray_to_level = {
        (0, 0): -3,
        (0, 1): -1,
        (1, 1): 1,
        (1, 0): 3,
    }
    qam_points: list[complex] = []
    qam_labels: list[list[int]] = []
    for index in range(16):
        bits = [
            (index >> 3) & 1,
            (index >> 2) & 1,
            (index >> 1) & 1,
            index & 1,
        ]
        i_value = gray_to_level[tuple(bits[:2])]
        q_value = gray_to_level[tuple(bits[2:])]
        qam_points.append(complex(i_value, q_value) / np.sqrt(10.0))
        qam_labels.append(bits)
    constellations["16QAM"] = (
        np.asarray(qam_points, dtype=np.complex128),
        np.asarray(qam_labels, dtype=np.int8),
    )
    return constellations


CONSTELLATIONS = create_constellations()


def complex_gaussian(rng: np.random.Generator, shape: int | tuple[int, ...]) -> np.ndarray:
    """CN(0,1), with E[|z|^2] = 1."""
    real = rng.normal(size=shape)
    imag = rng.normal(size=shape)
    return (real + 1j * imag) / np.sqrt(2.0)


def normalize_modulation(value: object) -> str:
    normalized = re.sub(r"[^a-z0-9]", "", str(value).lower())
    aliases = {
        "bpsk": "BPSK",
        "modbpsk": "BPSK",
        "qpsk": "QPSK",
        "modqpsk": "QPSK",
        "16qam": "16QAM",
        "qam16": "16QAM",
        "mod16qam": "16QAM",
        "modqam16": "16QAM",
    }
    if normalized not in aliases:
        raise ValueError(f"Unrecognized modulation label {value!r}.")
    return aliases[normalized]


def find_modulation_column(df: pd.DataFrame) -> pd.Series:
    """Read a categorical modulation column or common one-hot encodings."""
    if "modulation" in df.columns:
        return df["modulation"].map(normalize_modulation)

    normalized_columns = {
        re.sub(r"[^a-z0-9]", "", str(column).lower()): column
        for column in df.columns
    }
    candidate_names = {
        "BPSK": ("bpsk", "modbpsk", "is_bpsk", "isbpsk"),
        "QPSK": ("qpsk", "modqpsk", "is_qpsk", "isqpsk"),
        "16QAM": ("16qam", "qam16", "mod16qam", "modqam16", "is16qam"),
    }
    selected_columns: dict[str, str] = {}
    for modulation, aliases in candidate_names.items():
        for alias in aliases:
            key = re.sub(r"[^a-z0-9]", "", alias.lower())
            if key in normalized_columns:
                selected_columns[modulation] = normalized_columns[key]
                break

    if len(selected_columns) == 3:
        one_hot = df[[selected_columns[m] for m in MODULATIONS]].to_numpy(dtype=float)
        if not np.isfinite(one_hot).all():
            raise ValueError("Modulation one-hot columns contain missing/non-finite values.")
        if not np.allclose(one_hot.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError("Modulation one-hot columns must have exactly one active class per row.")
        labels = np.asarray(MODULATIONS, dtype=object)[np.argmax(one_hot, axis=1)]
        return pd.Series(labels, index=df.index)

    raise ValueError(
        "Could not identify modulation labels. Expected a 'modulation' column "
        "or one-hot columns such as mod_BPSK, mod_QPSK, mod_16QAM.\n"
        f"Columns found: {list(df.columns)}"
    )


def get_snr_band(snr_db: float) -> str:
    for name, (lower, upper) in SNR_BANDS.items():
        if lower <= snr_db < upper:
            return name
    raise ValueError(f"SNR value outside defined regions: {snr_db}")


def percentile_ci(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


# ---------------------------------------------------------------------
# 3. Dataset loading and training
# ---------------------------------------------------------------------

def load_training_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Experiment 24 dataset not found: {path}\n"
            "Run experiments/ai_ber_prediction.py first, and check that it "
            "created outputs/ai_ber_training_dataset.csv."
        )

    df = pd.read_csv(path)
    missing_features = [column for column in FEATURES if column not in df.columns]
    if missing_features:
        raise ValueError(
            "The Experiment 24 CSV is missing required model features: "
            f"{missing_features}\nAvailable columns: {list(df.columns)}"
        )

    df["modulation_label"] = find_modulation_column(df)

    if "log_ber" not in df.columns:
        if "actual_ber" not in df.columns:
            raise ValueError(
                "The training CSV must contain 'log_ber' or 'actual_ber'. "
                f"Available columns: {list(df.columns)}"
            )
        # Reconstruct a finite target from packet BER using the known
        # Experiment 24 payload length and Jeffreys-style smoothing.
        errors = np.rint(
            df["actual_ber"].astype(float).clip(0, 1) * BITS_PER_PACKET
        )
        df["log_ber"] = np.log10((errors + 0.5) / (BITS_PER_PACKET + 1.0))

    numeric_columns = FEATURES + ["log_ber"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=numeric_columns + ["modulation_label"]).copy()

    if df.empty:
        raise ValueError("No valid training rows remain after removing missing values.")

    return df


def train_models(training_df: pd.DataFrame) -> dict[str, RandomForestRegressor]:
    print("\nTRAINING MODULATION-SPECIFIC BER MODELS")
    print("-" * 72)
    models: dict[str, RandomForestRegressor] = {}

    for modulation in MODULATIONS:
        subset = training_df[training_df["modulation_label"] == modulation]
        if len(subset) < 100:
            raise ValueError(
                f"Only {len(subset)} training rows for {modulation}; "
                "at least 100 are required. Check modulation labels in the CSV."
            )

        model = RandomForestRegressor(
            n_estimators=350,
            max_depth=18,
            min_samples_leaf=3,
            max_features=0.9,
            n_jobs=-1,
            random_state=SEED,
        )
        model.fit(subset[FEATURES], subset["log_ber"])
        models[modulation] = model
        train_r2 = r2_score(
            subset["log_ber"], model.predict(subset[FEATURES])
        )
        print(
            f"{modulation:6s} | rows={len(subset):6d} | "
            f"in-sample R2={train_r2:.4f}"
        )

    print("Note: in-sample R2 is descriptive, not independent test performance.")
    return models


def predict_all(models: dict[str, RandomForestRegressor], features: pd.DataFrame) -> np.ndarray:
    x = features[FEATURES]
    return np.column_stack([models[m].predict(x) for m in MODULATIONS])


# ---------------------------------------------------------------------
# 4. Create fresh simulated channel groups and model features
# ---------------------------------------------------------------------

def build_features(
    snr_db: np.ndarray,
    pilot_received: np.ndarray,
    posterior_mean: np.ndarray,
    posterior_variance: np.ndarray,
    noise_variance: np.ndarray,
) -> pd.DataFrame:
    pilot_gain_db = 20.0 * np.log10(np.maximum(np.abs(pilot_received), 1e-12))
    pilot_phase = np.angle(pilot_received)
    posterior_gain_db = 20.0 * np.log10(np.maximum(np.abs(posterior_mean), 1e-12))
    posterior_phase = np.angle(posterior_mean)
    effective_snr = np.abs(posterior_mean) ** 2 / np.maximum(
        posterior_variance + noise_variance, 1e-15
    )
    effective_snr_db = 10.0 * np.log10(np.maximum(effective_snr, 1e-12))

    return pd.DataFrame(
        {
            "snr_db": snr_db,
            "pilot_gain_db": pilot_gain_db,
            "pilot_phase_sin": np.sin(pilot_phase),
            "pilot_phase_cos": np.cos(pilot_phase),
            "posterior_gain_db": posterior_gain_db,
            "posterior_phase_sin": np.sin(posterior_phase),
            "posterior_phase_cos": np.cos(posterior_phase),
            "posterior_variance": posterior_variance,
            "effective_snr_db": effective_snr_db,
        }
    )[FEATURES]


def generate_channels(number_of_channels: int, seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    snr_db = rng.uniform(SNR_MIN_DB, SNR_MAX_DB, size=number_of_channels)
    gamma = 10.0 ** (snr_db / 10.0)  # Es/N0, since Es=1.
    noise_variance = 1.0 / gamma
    true_channel = complex_gaussian(rng, number_of_channels)  # h ~ CN(0,1)
    pilot_noise = complex_gaussian(rng, number_of_channels) * np.sqrt(noise_variance)
    pilot_received = true_channel + pilot_noise  # Unit-energy pilot.

    # h|y_p ~ CN(mu, v), with prior h~CN(0,1) and pilot noise CN(0,N0).
    posterior_mean = (gamma / (gamma + 1.0)) * pilot_received
    posterior_variance = 1.0 / (gamma + 1.0)
    features = build_features(
        snr_db, pilot_received, posterior_mean,
        posterior_variance, noise_variance
    )
    return {
        "snr_db": snr_db,
        "gamma": gamma,
        "noise_variance": noise_variance,
        "true_channel": true_channel,
        "pilot_received": pilot_received,
        "posterior_mean": posterior_mean,
        "posterior_variance": posterior_variance,
        "features": features,
    }


# ---------------------------------------------------------------------
# 5. Packet-level simulation
# ---------------------------------------------------------------------

def simulate_repeated_packets(
    true_channel: complex,
    snr_db: float,
    posterior_mean: complex,
    posterior_variance: float,
    modulation: str,
    rng: np.random.Generator,
) -> dict[str, float | int]:
    constellation, bit_labels = CONSTELLATIONS[modulation]
    bits_per_symbol = BITS_PER_SYMBOL[modulation]
    if BITS_PER_PACKET % bits_per_symbol != 0:
        raise ValueError("BITS_PER_PACKET must be divisible by bits per symbol.")

    symbols_per_packet = BITS_PER_PACKET // bits_per_symbol
    total_symbols = REPEATS_PER_CHANNEL * symbols_per_packet
    bits = rng.integers(
        0, 2,
        size=(REPEATS_PER_CHANNEL, symbols_per_packet, bits_per_symbol),
        dtype=np.int8,
    )
    weights = 2 ** np.arange(bits_per_symbol - 1, -1, -1)
    symbol_indices = np.sum(bits * weights, axis=-1)
    transmitted_symbols = constellation[symbol_indices].reshape(-1)

    gamma = 10.0 ** (snr_db / 10.0)
    noise_variance = 1.0 / gamma
    noise = complex_gaussian(rng, total_symbols) * np.sqrt(noise_variance)
    received = true_channel * transmitted_symbols + noise

    # Linear MMSE equalizer with channel-estimation uncertainty.
    denominator = (
        abs(posterior_mean) ** 2 + posterior_variance + noise_variance
    )
    equalized = np.conj(posterior_mean) * received / denominator

    # Minimum Euclidean-distance symbol detector.
    distances = np.abs(equalized[:, None] - constellation[None, :]) ** 2
    detected_indices = np.argmin(distances, axis=1)
    detected_bits = bit_labels[detected_indices].reshape(bits.shape)

    errors_per_packet = np.sum(bits != detected_bits, axis=(1, 2))
    total_errors = int(errors_per_packet.sum())
    total_bits = int(REPEATS_PER_CHANNEL * BITS_PER_PACKET)
    packet_errors = int(np.sum(errors_per_packet > 0))

    # Smoothing only for log-target stability; raw BER/PER remain unsmoothed.
    smoothed_ber = (total_errors + 0.5) / (total_bits + 1.0)
    return {
        "errors": total_errors,
        "bits": total_bits,
        "packet_errors": packet_errors,
        "packets": REPEATS_PER_CHANNEL,
        "ber": total_errors / total_bits,
        "per": packet_errors / REPEATS_PER_CHANNEL,
        "smoothed_ber": smoothed_ber,
        "log_ber": float(np.log10(smoothed_ber)),
    }


def simulate_candidate_set(
    channels: dict[str, object],
    number_of_channels: int,
    seed: int,
    progress_label: str,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Simulate every candidate modulation for each independent channel."""
    rng = np.random.default_rng(seed)
    actual_log_ber = np.zeros((number_of_channels, len(MODULATIONS)), dtype=float)
    all_results: list[dict[str, object]] = []

    for channel_index in range(number_of_channels):
        for modulation_index, modulation in enumerate(MODULATIONS):
            result = simulate_repeated_packets(
                true_channel=channels["true_channel"][channel_index],
                snr_db=float(channels["snr_db"][channel_index]),
                posterior_mean=channels["posterior_mean"][channel_index],
                posterior_variance=float(channels["posterior_variance"][channel_index]),
                modulation=modulation,
                rng=rng,
            )
            actual_log_ber[channel_index, modulation_index] = result["log_ber"]
            all_results.append(
                {
                    "channel_id": channel_index,
                    "snr_db": float(channels["snr_db"][channel_index]),
                    "modulation": modulation,
                    **result,
                }
            )

        completed = channel_index + 1
        if completed % 100 == 0 or completed == number_of_channels:
            print(f"{progress_label}: {completed}/{number_of_channels} channels")

    return actual_log_ber, all_results


# ---------------------------------------------------------------------
# 6. Joint one-sided split-conformal calibration
# ---------------------------------------------------------------------

def joint_conformal_offset(
    calibration_actual: np.ndarray,
    calibration_predicted: np.ndarray,
    alpha: float,
) -> tuple[float, np.ndarray, int]:
    """Calibrate max_m(actual_logBER - predicted_logBER) per channel."""
    scores = np.max(calibration_actual - calibration_predicted, axis=1)
    n = len(scores)
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        # Finite-sample conformal convention: an infinite bound is needed
        # for requested coverage above n/(n+1). This branch is not reached
        # for the configured n=600 and alpha=0.05.
        return float("inf"), scores, rank
    offset = float(np.sort(scores)[rank - 1])
    return offset, scores, rank


# ---------------------------------------------------------------------
# 7. Bootstrap intervals with channel groups as resampling units
# ---------------------------------------------------------------------

def bootstrap_results(
    fixed: dict[str, dict[str, np.ndarray]],
    selected_index: np.ndarray,
    adaptive_errors: np.ndarray,
    adaptive_bits: np.ndarray,
    adaptive_packet_errors: np.ndarray,
    adaptive_packets: np.ndarray,
    adaptive_goodput_by_channel: np.ndarray,
    transmitted_mask: np.ndarray,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(transmitted_mask)
    rows: list[dict[str, object]] = []

    for strategy in (*MODULATIONS, "AI_ADAPTIVE"):
        samples: dict[str, list[float]] = {
            "ber": [], "per": [], "goodput": [], "outage": [], "target_success": []
        }
        for _ in range(replicates):
            idx = rng.integers(0, n, size=n)
            if strategy == "AI_ADAPTIVE":
                sent = transmitted_mask[idx]
                outage = 1.0 - float(np.mean(sent))
                samples["outage"].append(outage)
                samples["goodput"].append(float(np.mean(adaptive_goodput_by_channel[idx])))
                sent_idx = idx[sent]
                if sent_idx.size:
                    samples["ber"].append(
                        float(adaptive_errors[sent_idx].sum() / adaptive_bits[sent_idx].sum())
                    )
                    samples["per"].append(
                        float(
                            adaptive_packet_errors[sent_idx].sum()
                            / adaptive_packets[sent_idx].sum()
                        )
                    )
                    selected_ber = (
                        adaptive_errors[sent_idx] / adaptive_bits[sent_idx]
                    )
                    samples["target_success"].append(
                        float(np.mean(selected_ber <= TARGET_BER))
                    )
            else:
                data = fixed[strategy]
                samples["ber"].append(
                    float(data["errors"][idx].sum() / data["bits"][idx].sum())
                )
                samples["per"].append(
                    float(data["packet_errors"][idx].sum() / data["packets"][idx].sum())
                )
                samples["goodput"].append(float(data["goodput"][idx].mean()))
                samples["outage"].append(0.0)
                samples["target_success"].append(
                    float(np.mean(data["channel_ber"][idx] <= TARGET_BER))
                )

        row: dict[str, object] = {"strategy": strategy}
        for metric, values in samples.items():
            low, high = percentile_ci(np.asarray(values, dtype=float))
            row[f"{metric}_ci95_low"] = low
            row[f"{metric}_ci95_high"] = high
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# 8. Main experiment
# ---------------------------------------------------------------------

def main() -> None:
    start_time = time.time()
    print("\n" + "=" * 78)
    print("EXPERIMENT 26 — JOINTLY CALIBRATED, OUTAGE-AWARE AI LINK ADAPTATION")
    print("=" * 78)
    print(f"Project root: {ROOT}")
    print(f"Training data: {TRAIN_DATASET}")
    print(f"Calibration channels: {NUM_CALIBRATION_CHANNELS}")
    print(f"Test channels: {NUM_TEST_CHANNELS}")
    print(f"Packets/channel/modulation: {REPEATS_PER_CHANNEL}")
    print(f"Bits/packet: {BITS_PER_PACKET}")
    print(f"Target BER: {TARGET_BER:.2%}")
    print(f"Requested conformal coverage: {1 - CALIBRATION_ALPHA:.1%}")
    print("Backend: NumPy + scikit-learn on CPU; CUDA is not used.")

    # Step 1: existing dataset and model training.
    training_df = load_training_data(TRAIN_DATASET)
    print(f"\nLoaded {len(training_df):,} valid training rows.")
    models = train_models(training_df)

    # Step 2: independent calibration channels.
    print("\nGENERATING FRESH CALIBRATION CHANNELS")
    calibration_channels = generate_channels(NUM_CALIBRATION_CHANNELS, SEED + 1)
    calibration_predicted = predict_all(models, calibration_channels["features"])
    calibration_actual, calibration_records = simulate_candidate_set(
        calibration_channels,
        NUM_CALIBRATION_CHANNELS,
        SEED + 2,
        "Calibration",
    )
    pd.DataFrame(calibration_records).to_csv(
        OUTPUT / "experiment26_calibration_results.csv", index=False
    )

    offset, calibration_scores, conformal_rank = joint_conformal_offset(
        calibration_actual, calibration_predicted, CALIBRATION_ALPHA
    )
    calibration_upper = calibration_predicted + offset
    calibration_joint_coverage = float(
        np.mean(np.all(calibration_actual <= calibration_upper, axis=1))
    )
    print("\nJOINT CONFORMAL CALIBRATION")
    print(f"Calibration groups: {NUM_CALIBRATION_CHANNELS}")
    print(f"Finite-sample order statistic rank: {conformal_rank}")
    print(f"Joint log10(BER) offset: {offset:.6f}")
    print(f"Observed calibration joint coverage: {calibration_joint_coverage:.2%}")

    # Step 3: completely separate test channels.
    print("\nGENERATING INDEPENDENT TEST CHANNELS")
    test_channels = generate_channels(NUM_TEST_CHANNELS, SEED + 3)
    test_predicted = predict_all(models, test_channels["features"])
    test_upper_log_ber = test_predicted + offset
    test_upper_ber = np.clip(10.0 ** test_upper_log_ber, 0.0, 1.0)

    # Step 4: choose modulation based only on model predictions + calibration.
    selected_index = np.full(NUM_TEST_CHANNELS, -1, dtype=int)
    selected_names: list[str] = []
    for channel_index in range(NUM_TEST_CHANNELS):
        eligible = [
            modulation_index
            for modulation_index in range(len(MODULATIONS))
            if test_upper_ber[channel_index, modulation_index] <= TARGET_BER
        ]
        if not eligible:
            selected_names.append("OUTAGE")
            continue
        best = max(eligible, key=lambda index: BITS_PER_SYMBOL[MODULATIONS[index]])
        selected_index[channel_index] = best
        selected_names.append(MODULATIONS[best])

    transmitted_mask = selected_index >= 0
    outage_probability = float(1.0 - transmitted_mask.mean())
    print("\nADAPTIVE DECISIONS")
    for modulation in (*MODULATIONS, "OUTAGE"):
        print(f"{modulation:8s}: {selected_names.count(modulation):5d}")
    print(f"Outage probability: {outage_probability:.2%}")

    # Step 5: evaluate every modulation on the same test channel groups.
    print("\nSIMULATING TEST PACKETS FOR ALL MODULATIONS")
    test_actual, test_records = simulate_candidate_set(
        test_channels,
        NUM_TEST_CHANNELS,
        SEED + 4,
        "Test",
    )
    test_results_df = pd.DataFrame(test_records)
    test_results_df.to_csv(OUTPUT / "experiment26_all_test_candidates.csv", index=False)

    # Candidate results in test_records are channel-major, modulation-minor.
    candidate_lookup: dict[str, list[dict[str, object]]] = {
        modulation: [] for modulation in MODULATIONS
    }
    for record in test_records:
        candidate_lookup[str(record["modulation"])].append(record)

    # Step 6: independent test coverage.
    test_upper_joint_coverage = float(
        np.mean(np.all(test_actual <= test_upper_log_ber, axis=1))
    )
    individual_coverages = {
        modulation: float(
            np.mean(test_actual[:, index] <= test_upper_log_ber[:, index])
        )
        for index, modulation in enumerate(MODULATIONS)
    }
    print("\nINDEPENDENT TEST COVERAGE")
    print(f"Joint coverage (all 3 candidates): {test_upper_joint_coverage:.2%}")
    for modulation, coverage in individual_coverages.items():
        print(f"{modulation:8s} coverage: {coverage:.2%}")

    # Step 7: aggregate fixed baselines by channel.
    fixed: dict[str, dict[str, np.ndarray]] = {}
    for modulation in MODULATIONS:
        rows = candidate_lookup[modulation]
        errors = np.asarray([int(row["errors"]) for row in rows], dtype=np.int64)
        bits = np.asarray([int(row["bits"]) for row in rows], dtype=np.int64)
        packet_errors = np.asarray(
            [int(row["packet_errors"]) for row in rows], dtype=np.int64
        )
        packets = np.asarray([int(row["packets"]) for row in rows], dtype=np.int64)
        channel_ber = errors / bits
        channel_per = packet_errors / packets
        goodput = BITS_PER_SYMBOL[modulation] * (1.0 - channel_per)
        fixed[modulation] = {
            "errors": errors,
            "bits": bits,
            "packet_errors": packet_errors,
            "packets": packets,
            "channel_ber": channel_ber,
            "channel_per": channel_per,
            "goodput": goodput,
        }

    # Step 8: adaptive metrics. Outage has no BER/PER observation.
    adaptive_errors = np.zeros(NUM_TEST_CHANNELS, dtype=np.int64)
    adaptive_bits = np.zeros(NUM_TEST_CHANNELS, dtype=np.int64)
    adaptive_packet_errors = np.zeros(NUM_TEST_CHANNELS, dtype=np.int64)
    adaptive_packets = np.zeros(NUM_TEST_CHANNELS, dtype=np.int64)
    adaptive_channel_ber = np.full(NUM_TEST_CHANNELS, np.nan)
    adaptive_channel_per = np.full(NUM_TEST_CHANNELS, np.nan)
    adaptive_goodput_by_channel = np.zeros(NUM_TEST_CHANNELS, dtype=float)

    for channel_index, modulation_index in enumerate(selected_index):
        if modulation_index < 0:
            continue  # Outage: no transmission, hence no measured BER/PER.
        modulation = MODULATIONS[modulation_index]
        result = candidate_lookup[modulation][channel_index]
        adaptive_errors[channel_index] = int(result["errors"])
        adaptive_bits[channel_index] = int(result["bits"])
        adaptive_packet_errors[channel_index] = int(result["packet_errors"])
        adaptive_packets[channel_index] = int(result["packets"])
        adaptive_channel_ber[channel_index] = float(result["ber"])
        adaptive_channel_per[channel_index] = float(result["per"])
        adaptive_goodput_by_channel[channel_index] = (
            BITS_PER_SYMBOL[modulation] * (1.0 - float(result["per"]))
        )

    sent_bits = int(adaptive_bits.sum())
    sent_packets = int(adaptive_packets.sum())
    conditional_ber = (
        float(adaptive_errors.sum() / sent_bits) if sent_bits else float("nan")
    )
    conditional_per = (
        float(adaptive_packet_errors.sum() / sent_packets)
        if sent_packets else float("nan")
    )
    adaptive_goodput = float(adaptive_goodput_by_channel.mean())
    target_success_fraction = (
        float(np.mean(adaptive_channel_ber[transmitted_mask] <= TARGET_BER))
        if transmitted_mask.any() else float("nan")
    )

    # Step 9: summaries and confidence intervals.
    summary_rows: list[dict[str, object]] = []
    for modulation in MODULATIONS:
        data = fixed[modulation]
        summary_rows.append(
            {
                "strategy": f"Fixed {modulation}",
                "transmitted_channels": NUM_TEST_CHANNELS,
                "outage_probability": 0.0,
                "conditional_ber": float(data["errors"].sum() / data["bits"].sum()),
                "conditional_per": float(
                    data["packet_errors"].sum() / data["packets"].sum()
                ),
                "average_goodput_bpshz": float(data["goodput"].mean()),
            }
        )
    summary_rows.append(
        {
            "strategy": "Jointly calibrated AI with outage",
            "transmitted_channels": int(transmitted_mask.sum()),
            "outage_probability": outage_probability,
            "conditional_ber": conditional_ber,
            "conditional_per": conditional_per,
            "average_goodput_bpshz": adaptive_goodput,
        }
    )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUTPUT / "experiment26_controller_summary.csv", index=False)

    bootstrap_df = bootstrap_results(
        fixed=fixed,
        selected_index=selected_index,
        adaptive_errors=adaptive_errors,
        adaptive_bits=adaptive_bits,
        adaptive_packet_errors=adaptive_packet_errors,
        adaptive_packets=adaptive_packets,
        adaptive_goodput_by_channel=adaptive_goodput_by_channel,
        transmitted_mask=transmitted_mask,
        replicates=BOOTSTRAP_REPLICATES,
        seed=SEED + 5,
    )
    bootstrap_df.to_csv(OUTPUT / "experiment26_bootstrap_intervals.csv", index=False)

    # Step 10: decision audit table. Actual BER is evaluation-only, not input.
    decision_df = pd.DataFrame(
        {
            "channel_id": np.arange(NUM_TEST_CHANNELS),
            "snr_db": test_channels["snr_db"],
            "snr_band": [get_snr_band(float(x)) for x in test_channels["snr_db"]],
            "selected_modulation": selected_names,
            "transmitted": transmitted_mask,
            "selected_actual_ber": adaptive_channel_ber,
            "selected_actual_per": adaptive_channel_per,
            "selected_goodput_bpshz": adaptive_goodput_by_channel,
            "selected_target_met": np.where(
                transmitted_mask,
                adaptive_channel_ber <= TARGET_BER,
                np.nan,
            ),
        }
    )
    for index, modulation in enumerate(MODULATIONS):
        decision_df[f"{modulation}_predicted_ber"] = np.clip(
            10.0 ** test_predicted[:, index], 0.0, 1.0
        )
        decision_df[f"{modulation}_upper_ber"] = test_upper_ber[:, index]
        decision_df[f"{modulation}_actual_ber"] = fixed[modulation]["channel_ber"]
        decision_df[f"{modulation}_actual_per"] = fixed[modulation]["channel_per"]
    decision_df.to_csv(OUTPUT / "experiment26_adaptive_decisions.csv", index=False)

    # Step 11: SNR region analysis.
    region_rows: list[dict[str, object]] = []
    for band in SNR_BANDS:
        mask = decision_df["snr_band"].to_numpy() == band
        indices = np.flatnonzero(mask)
        sent = transmitted_mask[indices]
        sent_indices = indices[sent]
        if sent_indices.size:
            region_ber = float(
                adaptive_errors[sent_indices].sum() / adaptive_bits[sent_indices].sum()
            )
            region_per = float(
                adaptive_packet_errors[sent_indices].sum()
                / adaptive_packets[sent_indices].sum()
            )
            region_target_success = float(
                np.mean(adaptive_channel_ber[sent_indices] <= TARGET_BER)
            )
        else:
            region_ber = region_per = region_target_success = float("nan")
        region_rows.append(
            {
                "snr_band": band,
                "channels": len(indices),
                "outage_probability": float(1.0 - sent.mean()),
                "conditional_ber": region_ber,
                "conditional_per": region_per,
                "average_goodput_bpshz": float(
                    adaptive_goodput_by_channel[indices].mean()
                ),
                "target_success_fraction_transmitted": region_target_success,
            }
        )
    region_df = pd.DataFrame(region_rows)
    region_df.to_csv(OUTPUT / "experiment26_snr_region_summary.csv", index=False)

    # Save the fitted objects and calibration parameters.
    joblib.dump(models, OUTPUT / "experiment26_modulation_models.joblib")
    joblib.dump(
        {
            "joint_log10_ber_offset": offset,
            "alpha": CALIBRATION_ALPHA,
            "target_ber": TARGET_BER,
            "calibration_channels": NUM_CALIBRATION_CHANNELS,
            "features": FEATURES,
            "modulations": list(MODULATIONS),
            "bits_per_symbol": BITS_PER_SYMBOL,
            "snr_convention": "Es/N0 dB; unit-energy constellations",
        },
        OUTPUT / "experiment26_calibration_parameters.joblib",
    )

    # Step 12: graphs.
    labels = list(MODULATIONS) + ["AI adaptive"]
    fixed_ber = [
        float(fixed[m]["errors"].sum() / fixed[m]["bits"].sum())
        for m in MODULATIONS
    ]
    ber_values = fixed_ber + [conditional_ber]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    safe_ber_values = [max(value, 1e-8) if np.isfinite(value) else np.nan for value in ber_values]
    ax.bar(labels, safe_ber_values)
    ax.axhline(TARGET_BER, linestyle="--", label="1% BER target")
    ax.set_yscale("log")
    ax.set_ylabel("BER among transmitted packets")
    ax.set_title("Experiment 26 — Conditional BER")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "experiment26_ber_comparison.png", dpi=180)
    plt.close(fig)

    goodput_values = [float(fixed[m]["goodput"].mean()) for m in MODULATIONS]
    goodput_values.append(adaptive_goodput)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(labels, goodput_values)
    ax.set_ylabel("Average payload goodput (bit/s/Hz)")
    ax.set_title("Experiment 26 — Goodput Including Outages")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT / "experiment26_goodput_comparison.png", dpi=180)
    plt.close(fig)

    selection_counts = pd.Series(selected_names).value_counts()
    selection_labels = list(MODULATIONS) + ["OUTAGE"]
    selection_values = [int(selection_counts.get(label, 0)) for label in selection_labels]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(selection_labels, selection_values)
    ax.set_ylabel("Number of test channel groups")
    ax.set_title("Experiment 26 — Adaptive Controller Decisions")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT / "experiment26_selection.png", dpi=180)
    plt.close(fig)

    coverage_values = [individual_coverages[m] for m in MODULATIONS]
    coverage_values.append(test_upper_joint_coverage)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(list(MODULATIONS) + ["Joint"], coverage_values)
    ax.axhline(1.0 - CALIBRATION_ALPHA, linestyle="--", label="95% requested coverage")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Empirical coverage")
    ax.set_title("Experiment 26 — Independent Test Coverage")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "experiment26_conformal_coverage.png", dpi=180)
    plt.close(fig)

    # Step 13: final report.
    print("\n" + "=" * 78)
    print("EXPERIMENT 26 — FINAL RESULTS")
    print("=" * 78)
    print("\nFIXED MODULATIONS VS AI ADAPTATION")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\nADAPTIVE RELIABILITY")
    print(f"Test channel groups: {NUM_TEST_CHANNELS}")
    print(f"Transmitted groups: {int(transmitted_mask.sum())}")
    print(f"Outage groups: {int((~transmitted_mask).sum())}")
    print(f"Outage probability: {outage_probability:.2%}")
    print(f"Conditional BER: {conditional_ber:.6f}")
    print(f"Conditional PER: {conditional_per:.6f}")
    print(f"Goodput including outages: {adaptive_goodput:.6f} bit/s/Hz")
    print(f"Transmitted channels meeting measured BER <= 1%: {target_success_fraction:.2%}")

    print("\nSNR-REGION RESULTS")
    print(region_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\nCHANNEL-LEVEL BOOTSTRAP 95% INTERVALS")
    print(bootstrap_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\nIMPORTANT INTERPRETATION")
    print("- Conditional BER/PER include transmitted groups only.")
    print("- Outage groups have no BER/PER observation; their goodput is zero.")
    print("- Goodput excludes pilot/control overhead and retransmissions.")
    print("- Conformal coverage is marginal under exchangeability, not a per-channel guarantee.")
    print("- This simulation uses one-tap fading and is not a full 5G/6G PHY.")

    print("\nOUTPUTS")
    for filename in [
        "experiment26_calibration_results.csv",
        "experiment26_all_test_candidates.csv",
        "experiment26_controller_summary.csv",
        "experiment26_bootstrap_intervals.csv",
        "experiment26_adaptive_decisions.csv",
        "experiment26_snr_region_summary.csv",
        "experiment26_modulation_models.joblib",
        "experiment26_calibration_parameters.joblib",
        "experiment26_ber_comparison.png",
        "experiment26_goodput_comparison.png",
        "experiment26_selection.png",
        "experiment26_conformal_coverage.png",
    ]:
        print(OUTPUT / filename)

    print(f"\nElapsed time: {(time.time() - start_time) / 60.0:.2f} minutes")
    print("EXPERIMENT 26 COMPLETED")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExperiment interrupted by user.")
        sys.exit(130)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
