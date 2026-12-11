"""\
EXPERIMENT 27 — AI-BASED PER-AWARE LINK ADAPTATION

Purpose
-------
Train modulation-specific regressors to predict packet error rate (PER),
calibrate simultaneous upper predictions with split conformal prediction,
and choose the highest spectral-efficiency modulation meeting a PER target.
If no candidate qualifies, the controller declares an outage.

This is an educational, uncoded, single-tap Rayleigh block-fading simulator.
It is NOT a 3GPP-compliant NR physical-layer implementation. The 10% target
is inspired by a commonly used initial-transmission BLER operating point in
link-adaptation studies; it is not a universal 3GPP requirement.

Simulation backend: NumPy + scikit-learn on CPU. No CUDA claim is made.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ======================================================================
# 1. CONFIGURATION
# ======================================================================

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Independent channel groups. Each group is one independently drawn
# Rayleigh channel and one pilot observation. Its packet payloads/noise are
# independently generated for each candidate modulation.
N_TRAIN_GROUPS = 1600
N_CAL_GROUPS = 400
N_TEST_GROUPS = 800

PACKETS_PER_GROUP = 32
BITS_PER_PACKET = 1024

MODULATIONS = ("BPSK", "QPSK", "16QAM")
BITS_PER_SYMBOL = {"BPSK": 1, "QPSK": 2, "16QAM": 4}

TARGET_PER = 0.10
CONFORMAL_ALPHA = 0.05
BOOTSTRAP_REPLICATES = 1000

SNR_MIN_DB = -2.0
SNR_MAX_DB = 26.0
SEED = 2701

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

SNR_BANDS = {
    "Low": (-np.inf, 8.0),
    "Medium": (8.0, 17.0),
    "High": (17.0, np.inf),
}


# ======================================================================
# 2. CONSTELLATIONS AND BITS
# ======================================================================

def build_constellations():
    constellations = {}

    # BPSK: bit 0 -> +1, bit 1 -> -1.
    constellations["BPSK"] = (
        np.array([1.0 + 0.0j, -1.0 + 0.0j], dtype=np.complex128),
        np.array([[0], [1]], dtype=np.int8),
    )

    # Gray-coded QPSK, unit average symbol energy.
    qpsk_points = np.array(
        [
            (1 + 1j) / np.sqrt(2),
            (1 - 1j) / np.sqrt(2),
            (-1 + 1j) / np.sqrt(2),
            (-1 - 1j) / np.sqrt(2),
        ],
        dtype=np.complex128,
    )
    qpsk_bits = np.array(
        [[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int8
    )
    constellations["QPSK"] = (qpsk_points, qpsk_bits)

    # Gray-coded square 16-QAM. Each I/Q axis uses Gray levels
    # 00 -> -3, 01 -> -1, 11 -> +1, 10 -> +3.
    gray_level = {
        (0, 0): -3,
        (0, 1): -1,
        (1, 1): 1,
        (1, 0): 3,
    }
    qam_points = []
    qam_bits = []
    for integer in range(16):
        bits = [
            (integer >> 3) & 1,
            (integer >> 2) & 1,
            (integer >> 1) & 1,
            integer & 1,
        ]
        i_value = gray_level[tuple(bits[:2])]
        q_value = gray_level[tuple(bits[2:])]
        qam_points.append((i_value + 1j * q_value) / np.sqrt(10.0))
        qam_bits.append(bits)

    constellations["16QAM"] = (
        np.asarray(qam_points, dtype=np.complex128),
        np.asarray(qam_bits, dtype=np.int8),
    )

    # Verify unit average symbol energy for every constellation.
    for name, (points, _) in constellations.items():
        average_energy = float(np.mean(np.abs(points) ** 2))
        if not np.isclose(average_energy, 1.0, atol=1e-12):
            raise RuntimeError(
                f"{name} constellation energy is {average_energy}, expected 1."
            )

    return constellations


CONSTELLATIONS = build_constellations()


def complex_normal(rng: np.random.Generator, size):
    """Generate CN(0,1) samples (E[|z|^2] = 1)."""
    real = rng.normal(size=size)
    imag = rng.normal(size=size)
    return (real + 1j * imag) / np.sqrt(2.0)


def bits_to_indices(bits: np.ndarray) -> np.ndarray:
    width = bits.shape[-1]
    weights = (2 ** np.arange(width - 1, -1, -1)).astype(np.int64)
    return np.sum(bits.astype(np.int64) * weights, axis=-1)


# ======================================================================
# 3. CHANNEL AND FEATURES
# ======================================================================

def make_feature_frame(
    snr_db: np.ndarray,
    pilot_received: np.ndarray,
    posterior_mean: np.ndarray,
    posterior_variance: np.ndarray,
    noise_variance: np.ndarray,
) -> pd.DataFrame:
    pilot_phase = np.angle(pilot_received)
    posterior_phase = np.angle(posterior_mean)

    pilot_gain_db = 20.0 * np.log10(
        np.maximum(np.abs(pilot_received), 1e-12)
    )
    posterior_gain_db = 20.0 * np.log10(
        np.maximum(np.abs(posterior_mean), 1e-12)
    )

    effective_snr = np.abs(posterior_mean) ** 2 / (
        posterior_variance + noise_variance
    )
    effective_snr_db = 10.0 * np.log10(
        np.maximum(effective_snr, 1e-12)
    )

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
    )


def generate_channel_groups(
    n_groups: int,
    seed: int,
    split_name: str,
) -> dict:
    """Draw independent block-fading channels and one noisy pilot/group."""
    rng = np.random.default_rng(seed)

    snr_db = rng.uniform(SNR_MIN_DB, SNR_MAX_DB, size=n_groups)
    gamma = 10.0 ** (snr_db / 10.0)

    # Es/N0 = gamma; all three constellations have average Es = 1.
    noise_variance = 1.0 / gamma

    true_channel = complex_normal(rng, n_groups)  # h ~ CN(0,1)
    pilot_noise = complex_normal(rng, n_groups) * np.sqrt(noise_variance)
    pilot_received = true_channel + pilot_noise  # pilot Xp = 1

    # Bayesian MMSE estimate for h~CN(0,1), y=h+n, n~CN(0,N0).
    posterior_mean = (gamma / (gamma + 1.0)) * pilot_received
    posterior_variance = 1.0 / (gamma + 1.0)

    features = make_feature_frame(
        snr_db,
        pilot_received,
        posterior_mean,
        posterior_variance,
        noise_variance,
    )

    return {
        "split": split_name,
        "snr_db": snr_db,
        "gamma": gamma,
        "noise_variance": noise_variance,
        "true_channel": true_channel,
        "pilot_received": pilot_received,
        "posterior_mean": posterior_mean,
        "posterior_variance": posterior_variance,
        "features": features,
    }


# ======================================================================
# 4. PACKET-LEVEL LINK SIMULATION
# ======================================================================

def simulate_modulation_on_group(
    channel: complex,
    snr_db: float,
    posterior_mean: complex,
    posterior_variance: float,
    modulation: str,
    rng: np.random.Generator,
) -> dict:
    """Simulate independent payload packets through one fixed channel."""
    bits_per_symbol = BITS_PER_SYMBOL[modulation]
    if BITS_PER_PACKET % bits_per_symbol != 0:
        raise ValueError("BITS_PER_PACKET must divide evenly by each modulation.")

    constellation, constellation_bits = CONSTELLATIONS[modulation]
    symbols_per_packet = BITS_PER_PACKET // bits_per_symbol
    total_symbols = PACKETS_PER_GROUP * symbols_per_packet

    bits = rng.integers(
        0,
        2,
        size=(PACKETS_PER_GROUP, symbols_per_packet, bits_per_symbol),
        dtype=np.int8,
    )
    symbol_indices = bits_to_indices(bits)
    tx_symbols = constellation[symbol_indices].reshape(-1)

    gamma = 10.0 ** (snr_db / 10.0)
    n0 = 1.0 / gamma
    data_noise = complex_normal(rng, total_symbols) * np.sqrt(n0)
    received = channel * tx_symbols + data_noise

    # Bayesian linear MMSE equalizer. Posterior channel uncertainty is
    # included in the denominator instead of treating the estimate as exact.
    denominator = (
        abs(posterior_mean) ** 2 + posterior_variance + n0
    )
    equalized = np.conj(posterior_mean) * received / denominator

    # Minimum-distance hard detector.
    distances = np.abs(equalized[:, None] - constellation[None, :]) ** 2
    detected_indices = np.argmin(distances, axis=1)
    detected_bits = constellation_bits[detected_indices].reshape(bits.shape)

    bit_errors_by_packet = np.sum(bits != detected_bits, axis=(1, 2))
    packet_error_flags = bit_errors_by_packet > 0

    total_bit_errors = int(np.sum(bit_errors_by_packet))
    total_packets = PACKETS_PER_GROUP
    total_bits = PACKETS_PER_GROUP * BITS_PER_PACKET
    packet_errors = int(np.sum(packet_error_flags))

    raw_ber = total_bit_errors / total_bits
    raw_per = packet_errors / total_packets

    # Jeffreys-smoothed estimates avoid log10(0). The decision threshold
    # is transformed consistently below to the same smoothed-PER scale.
    smoothed_ber = (total_bit_errors + 0.5) / (total_bits + 1.0)
    smoothed_per = (packet_errors + 0.5) / (total_packets + 1.0)

    return {
        "packet_errors": packet_errors,
        "packets": total_packets,
        "bit_errors": total_bit_errors,
        "bits": total_bits,
        "ber": raw_ber,
        "per": raw_per,
        "smoothed_ber": smoothed_ber,
        "smoothed_per": smoothed_per,
        "log10_smoothed_per": float(np.log10(smoothed_per)),
    }


def simulate_split(
    channel_groups: dict,
    split_seed: int,
    progress_label: str,
) -> tuple[pd.DataFrame, dict]:
    """Simulate each channel with all candidate modulations."""
    n_groups = len(channel_groups["snr_db"])
    rng = np.random.default_rng(split_seed)

    rows = []
    measurements = {
        modulation: {
            "packet_errors": np.zeros(n_groups, dtype=np.int32),
            "packets": np.full(n_groups, PACKETS_PER_GROUP, dtype=np.int32),
            "bit_errors": np.zeros(n_groups, dtype=np.int64),
            "bits": np.full(
                n_groups, PACKETS_PER_GROUP * BITS_PER_PACKET, dtype=np.int64
            ),
            "per": np.zeros(n_groups, dtype=float),
            "ber": np.zeros(n_groups, dtype=float),
            "smoothed_per": np.zeros(n_groups, dtype=float),
            "log10_smoothed_per": np.zeros(n_groups, dtype=float),
        }
        for modulation in MODULATIONS
    }

    for group_index in range(n_groups):
        feature_values = channel_groups["features"].iloc[group_index].to_dict()
        for modulation in MODULATIONS:
            result = simulate_modulation_on_group(
                channel=channel_groups["true_channel"][group_index],
                snr_db=float(channel_groups["snr_db"][group_index]),
                posterior_mean=channel_groups["posterior_mean"][group_index],
                posterior_variance=float(
                    channel_groups["posterior_variance"][group_index]
                ),
                modulation=modulation,
                rng=rng,
            )

            for key in measurements[modulation]:
                measurements[modulation][key][group_index] = result[key]

            row = {
                "group_id": group_index,
                "split": channel_groups["split"],
                "modulation": modulation,
                **feature_values,
                "packet_errors": result["packet_errors"],
                "packets": result["packets"],
                "bit_errors": result["bit_errors"],
                "bits": result["bits"],
                "per": result["per"],
                "ber": result["ber"],
                "smoothed_per": result["smoothed_per"],
                "log10_smoothed_per": result["log10_smoothed_per"],
            }
            rows.append(row)

        if (group_index + 1) % 100 == 0 or group_index + 1 == n_groups:
            print(
                f"{progress_label}: {group_index + 1}/{n_groups} channel groups",
                flush=True,
            )

    return pd.DataFrame(rows), measurements


# ======================================================================
# 5. HELPERS: PREDICTIONS, METRICS, BOOTSTRAP
# ======================================================================

def make_prediction_matrix(models: dict, feature_frame: pd.DataFrame) -> np.ndarray:
    x = feature_frame[FEATURES].astype(float)
    return np.column_stack(
        [models[modulation].predict(x) for modulation in MODULATIONS]
    )


def region_for_snr(snr: float) -> str:
    for name, (low, high) in SNR_BANDS.items():
        if low <= snr < high:
            return name
    raise ValueError(f"SNR outside configured bands: {snr}")


def ratio_or_nan(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def bootstrap_interval(values, rng, n_boot=BOOTSTRAP_REPLICATES):
    values = np.asarray(values)
    estimates = np.empty(n_boot, dtype=float)
    n = len(values)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        estimates[i] = np.mean(values[idx])
    return float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))


def bootstrap_ratio_interval(numerators, denominators, rng, n_boot=BOOTSTRAP_REPLICATES):
    numerators = np.asarray(numerators, dtype=float)
    denominators = np.asarray(denominators, dtype=float)
    n = len(numerators)
    estimates = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        den = np.sum(denominators[idx])
        estimates[i] = np.sum(numerators[idx]) / den if den > 0 else np.nan
    finite = estimates[np.isfinite(estimates)]
    if len(finite) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))


# ======================================================================
# 6. MAIN EXPERIMENT
# ======================================================================

def main():
    start_time = time.time()

    print("\n" + "=" * 78)
    print("EXPERIMENT 27 — AI-BASED PER-AWARE LINK ADAPTATION")
    print("=" * 78)
    print(f"Project root: {ROOT}")
    print(f"Training groups: {N_TRAIN_GROUPS}")
    print(f"Calibration groups: {N_CAL_GROUPS}")
    print(f"Test groups: {N_TEST_GROUPS}")
    print(f"Packets/group/modulation: {PACKETS_PER_GROUP}")
    print(f"Bits/packet: {BITS_PER_PACKET}")
    print(f"Target PER: {TARGET_PER:.1%}")
    print(f"Conformal requested coverage: {1.0 - CONFORMAL_ALPHA:.1%}")
    print("Backend: NumPy + scikit-learn on CPU; CUDA is not used.")
    print("Channel: single-tap Rayleigh block fading with one noisy pilot.")
    print("Modulations: uncoded BPSK, QPSK and Gray-coded 16-QAM.")

    # --------------------------------------------------------------
    # Generate three independent sets (distinct channel seeds).
    # --------------------------------------------------------------
    print("\nGENERATING TRAINING PACKET DATA")
    train_channels = generate_channel_groups(
        N_TRAIN_GROUPS, SEED + 10, "train"
    )
    train_df, _ = simulate_split(
        train_channels, SEED + 11, "Training"
    )

    print("\nGENERATING CALIBRATION PACKET DATA")
    cal_channels = generate_channel_groups(
        N_CAL_GROUPS, SEED + 20, "calibration"
    )
    cal_df, cal_measurements = simulate_split(
        cal_channels, SEED + 21, "Calibration"
    )

    print("\nGENERATING INDEPENDENT TEST PACKET DATA")
    test_channels = generate_channel_groups(
        N_TEST_GROUPS, SEED + 30, "test"
    )
    test_df, test_measurements = simulate_split(
        test_channels, SEED + 31, "Test"
    )

    all_data = pd.concat([train_df, cal_df, test_df], ignore_index=True)
    dataset_path = OUTPUT / "experiment27_per_dataset.csv"
    all_data.to_csv(dataset_path, index=False)
    print(f"\nSaved packet-level dataset: {dataset_path}")

    # --------------------------------------------------------------
    # Train one regressor per modulation. Target is log10(smoothed PER).
    # --------------------------------------------------------------
    print("\nTRAINING MODULATION-SPECIFIC PER MODELS")
    models = {}
    model_diagnostics = []

    for modulation in MODULATIONS:
        subset = train_df[train_df["modulation"] == modulation]
        x_train = subset[FEATURES].astype(float)
        y_train = subset["log10_smoothed_per"].astype(float)

        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=16,
            min_samples_leaf=5,
            max_features=0.9,
            n_jobs=-1,
            random_state=SEED,
        )
        model.fit(x_train, y_train)
        models[modulation] = model

        train_pred = model.predict(x_train)
        train_r2 = r2_score(y_train, train_pred)
        train_mae = mean_absolute_error(y_train, train_pred)
        model_diagnostics.append(
            {
                "modulation": modulation,
                "train_rows": len(subset),
                "in_sample_r2": train_r2,
                "in_sample_log_per_mae": train_mae,
            }
        )
        print(
            f"{modulation:6s} | rows={len(subset):5d} | "
            f"in-sample R2={train_r2:.4f} | log-PER MAE={train_mae:.4f}"
        )

    pd.DataFrame(model_diagnostics).to_csv(
        OUTPUT / "experiment27_model_training_diagnostics.csv", index=False
    )
    print("Note: in-sample scores are descriptive, not independent test metrics.")

    # --------------------------------------------------------------
    # Joint split-conformal calibration over the three modulation outputs.
    # One score per independent channel group: worst optimistic residual.
    # --------------------------------------------------------------
    print("\nJOINT SPLIT-CONFORMAL PER CALIBRATION")
    cal_pred = np.zeros((N_CAL_GROUPS, len(MODULATIONS)), dtype=float)
    cal_actual = np.zeros_like(cal_pred)

    for j, modulation in enumerate(MODULATIONS):
        mask = cal_df["modulation"].to_numpy() == modulation
        subset = cal_df.loc[mask].sort_values("group_id")
        cal_pred[:, j] = models[modulation].predict(
            subset[FEATURES].astype(float)
        )
        cal_actual[:, j] = subset["log10_smoothed_per"].to_numpy()

    calibration_scores = np.max(cal_actual - cal_pred, axis=1)
    sorted_scores = np.sort(calibration_scores)
    conformal_rank = int(
        np.ceil((N_CAL_GROUPS + 1) * (1.0 - CONFORMAL_ALPHA))
    )
    conformal_rank = min(max(conformal_rank, 1), N_CAL_GROUPS)
    joint_offset = float(sorted_scores[conformal_rank - 1])

    cal_upper = cal_pred + joint_offset
    cal_joint_coverage = float(
        np.mean(np.all(cal_actual <= cal_upper, axis=1))
    )

    calibration_rows = []
    for group_index in range(N_CAL_GROUPS):
        row = {
            "group_id": group_index,
            "snr_db": cal_channels["snr_db"][group_index],
            "joint_nonconformity_score": calibration_scores[group_index],
        }
        for j, modulation in enumerate(MODULATIONS):
            row[f"{modulation}_predicted_per"] = float(
                np.clip(10.0 ** cal_pred[group_index, j], 0.0, 1.0)
            )
            row[f"{modulation}_upper_per"] = float(
                np.clip(10.0 ** cal_upper[group_index, j], 0.0, 1.0)
            )
            row[f"{modulation}_actual_per"] = float(
                cal_measurements[modulation]["per"][group_index]
            )
            row[f"{modulation}_actual_smoothed_per"] = float(
                cal_measurements[modulation]["smoothed_per"][group_index]
            )
        calibration_rows.append(row)

    pd.DataFrame(calibration_rows).to_csv(
        OUTPUT / "experiment27_calibration_results.csv", index=False
    )

    print(f"Calibration groups: {N_CAL_GROUPS}")
    print(f"Finite-sample rank: {conformal_rank}")
    print(f"Joint log10(smoothed PER) offset: {joint_offset:.6f}")
    print(f"Observed calibration joint coverage: {cal_joint_coverage:.2%}")

    # --------------------------------------------------------------
    # Independent test predictions and candidate decisions.
    # --------------------------------------------------------------
    print("\nPREDICTING PER FOR INDEPENDENT TEST CHANNELS")
    test_pred = np.zeros((N_TEST_GROUPS, len(MODULATIONS)), dtype=float)
    test_actual = np.zeros_like(test_pred)
    test_raw_per = np.zeros_like(test_pred)
    test_raw_ber = np.zeros_like(test_pred)

    for j, modulation in enumerate(MODULATIONS):
        mask = test_df["modulation"].to_numpy() == modulation
        subset = test_df.loc[mask].sort_values("group_id")
        test_pred[:, j] = models[modulation].predict(
            subset[FEATURES].astype(float)
        )
        test_actual[:, j] = subset["log10_smoothed_per"].to_numpy()
        test_raw_per[:, j] = subset["per"].to_numpy()
        test_raw_ber[:, j] = subset["ber"].to_numpy()

    test_upper_log = test_pred + joint_offset
    test_upper_smoothed_per = np.clip(10.0 ** test_upper_log, 0.0, 1.0)

    # Map the raw PER target to the same Jeffreys-smoothed PER scale used
    # for training/calibration. This avoids comparing incompatible targets.
    smoothed_per_threshold = (
        TARGET_PER * PACKETS_PER_GROUP + 0.5
    ) / (PACKETS_PER_GROUP + 1.0)

    eligible = test_upper_smoothed_per <= smoothed_per_threshold
    spectral_efficiency = np.array(
        [BITS_PER_SYMBOL[m] for m in MODULATIONS], dtype=int
    )

    selected_index = np.full(N_TEST_GROUPS, -1, dtype=int)
    for i in range(N_TEST_GROUPS):
        candidates = np.where(eligible[i])[0]
        if len(candidates):
            selected_index[i] = candidates[
                np.argmax(spectral_efficiency[candidates])
            ]

    transmitted = selected_index >= 0
    selected_names = np.array(
        [MODULATIONS[index] if index >= 0 else "OUTAGE" for index in selected_index]
    )
    outage_probability = float(np.mean(~transmitted))

    print("\nADAPTIVE DECISIONS")
    for modulation in MODULATIONS:
        count = int(np.sum(selected_names == modulation))
        print(f"{modulation:6s}: {count:5d}")
    print(f"OUTAGE : {int(np.sum(~transmitted)):5d}")
    print(f"Outage probability: {outage_probability:.2%}")

    # --------------------------------------------------------------
    # Test candidate coverage; test labels are used only for evaluation.
    # --------------------------------------------------------------
    print("\nINDEPENDENT TEST COVERAGE")
    test_joint_coverage = float(
        np.mean(np.all(test_actual <= test_upper_log, axis=1))
    )
    print(f"Joint coverage (all 3 candidates): {test_joint_coverage:.2%}")
    print(f"Requested coverage: {1.0 - CONFORMAL_ALPHA:.2%}")
    for j, modulation in enumerate(MODULATIONS):
        coverage = float(np.mean(test_actual[:, j] <= test_upper_log[:, j]))
        print(f"{modulation:6s} coverage: {coverage:.2%}")

    # --------------------------------------------------------------
    # Aggregate fixed-baseline metrics.
    # --------------------------------------------------------------
    metric_rows = []
    fixed_results = {}

    for j, modulation in enumerate(MODULATIONS):
        per = test_raw_per[:, j]
        ber = test_raw_ber[:, j]
        group_goodput = BITS_PER_SYMBOL[modulation] * (1.0 - per)
        fixed_results[modulation] = {
            "per": per,
            "ber": ber,
            "goodput": group_goodput,
        }
        metric_rows.append(
            {
                "strategy": f"Fixed {modulation}",
                "transmitted_groups": N_TEST_GROUPS,
                "outage_probability": 0.0,
                "conditional_ber": float(np.mean(ber)),
                "conditional_per": float(np.mean(per)),
                "average_goodput_bpshz": float(np.mean(group_goodput)),
            }
        )

    # Selected strategy: outage contributes zero goodput and has no BER/PER
    # observation. Never enter outage as a zero-error packet.
    chosen_per = np.full(N_TEST_GROUPS, np.nan)
    chosen_ber = np.full(N_TEST_GROUPS, np.nan)
    chosen_goodput = np.zeros(N_TEST_GROUPS, dtype=float)

    for i, j in enumerate(selected_index):
        if j >= 0:
            chosen_per[i] = test_raw_per[i, j]
            chosen_ber[i] = test_raw_ber[i, j]
            chosen_goodput[i] = spectral_efficiency[j] * (1.0 - chosen_per[i])

    if np.any(transmitted):
        adaptive_conditional_per = float(np.mean(chosen_per[transmitted]))
        adaptive_conditional_ber = float(np.mean(chosen_ber[transmitted]))
        target_success_fraction = float(
            np.mean(chosen_per[transmitted] <= TARGET_PER)
        )
    else:
        adaptive_conditional_per = float("nan")
        adaptive_conditional_ber = float("nan")
        target_success_fraction = float("nan")

    adaptive_goodput = float(np.mean(chosen_goodput))
    metric_rows.append(
        {
            "strategy": "AI PER-aware with outage",
            "transmitted_groups": int(np.sum(transmitted)),
            "outage_probability": outage_probability,
            "conditional_ber": adaptive_conditional_ber,
            "conditional_per": adaptive_conditional_per,
            "average_goodput_bpshz": adaptive_goodput,
        }
    )
    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUTPUT / "experiment27_controller_summary.csv", index=False)

    # --------------------------------------------------------------
    # Channel-level bootstrap CIs. Resampling unit is the channel group,
    # not individual packets, because packets share a fading channel.
    # --------------------------------------------------------------
    print("\nCALCULATING CHANNEL-LEVEL BOOTSTRAP INTERVALS")
    bootstrap_rng = np.random.default_rng(SEED + 99)
    bootstrap_rows = []

    for modulation in MODULATIONS:
        per = fixed_results[modulation]["per"]
        ber = fixed_results[modulation]["ber"]
        goodput = fixed_results[modulation]["goodput"]
        per_ci = bootstrap_interval(per, bootstrap_rng)
        ber_ci = bootstrap_interval(ber, bootstrap_rng)
        goodput_ci = bootstrap_interval(goodput, bootstrap_rng)
        target_ci = bootstrap_interval((per <= TARGET_PER).astype(float), bootstrap_rng)
        bootstrap_rows.append(
            {
                "strategy": f"Fixed {modulation}",
                "PER_CI_low": per_ci[0],
                "PER_CI_high": per_ci[1],
                "BER_CI_low": ber_ci[0],
                "BER_CI_high": ber_ci[1],
                "goodput_CI_low": goodput_ci[0],
                "goodput_CI_high": goodput_ci[1],
                "outage_CI_low": 0.0,
                "outage_CI_high": 0.0,
                "target_success_CI_low": target_ci[0],
                "target_success_CI_high": target_ci[1],
            }
        )

    per_ci = bootstrap_ratio_interval(
        np.where(transmitted, np.nan_to_num(chosen_per, nan=0.0), 0.0),
        transmitted.astype(float),
        bootstrap_rng,
    )
    ber_ci = bootstrap_ratio_interval(
        np.where(transmitted, np.nan_to_num(chosen_ber, nan=0.0), 0.0),
        transmitted.astype(float),
        bootstrap_rng,
    )
    goodput_ci = bootstrap_interval(chosen_goodput, bootstrap_rng)
    outage_ci = bootstrap_interval((~transmitted).astype(float), bootstrap_rng)
    target_success_ci = bootstrap_interval(
        (chosen_per[transmitted] <= TARGET_PER).astype(float),
        bootstrap_rng,
    ) if np.any(transmitted) else (float("nan"), float("nan"))

    bootstrap_rows.append(
        {
            "strategy": "AI PER-aware with outage",
            "PER_CI_low": per_ci[0],
            "PER_CI_high": per_ci[1],
            "BER_CI_low": ber_ci[0],
            "BER_CI_high": ber_ci[1],
            "goodput_CI_low": goodput_ci[0],
            "goodput_CI_high": goodput_ci[1],
            "outage_CI_low": outage_ci[0],
            "outage_CI_high": outage_ci[1],
            "target_success_CI_low": target_success_ci[0],
            "target_success_CI_high": target_success_ci[1],
        }
    )

    bootstrap_df = pd.DataFrame(bootstrap_rows)
    bootstrap_df.to_csv(
        OUTPUT / "experiment27_bootstrap_intervals.csv", index=False
    )

    # Paired channel-group bootstrap for goodput differences. Every strategy
    # is evaluated on the same test channel groups, so resample the group
    # differences rather than comparing two unrelated confidence intervals.
    paired_goodput_rows = []
    for modulation in MODULATIONS:
        fixed_goodput = fixed_results[modulation]["goodput"]
        difference = chosen_goodput - fixed_goodput
        delta_ci = bootstrap_interval(difference, bootstrap_rng)
        paired_goodput_rows.append(
            {
                "comparison": f"AI adaptive minus fixed {modulation}",
                "mean_goodput_difference_bpshz": float(np.mean(difference)),
                "paired_CI_low": delta_ci[0],
                "paired_CI_high": delta_ci[1],
                "CI_excludes_zero": bool(delta_ci[0] > 0.0 or delta_ci[1] < 0.0),
            }
        )

    paired_goodput_df = pd.DataFrame(paired_goodput_rows)
    paired_goodput_df.to_csv(
        OUTPUT / "experiment27_paired_goodput_comparison.csv", index=False
    )

    # --------------------------------------------------------------
    # Per-SNR-region controller assessment.
    # --------------------------------------------------------------
    region_rows = []
    test_regions = np.array(
        [region_for_snr(value) for value in test_channels["snr_db"]]
    )

    for region in SNR_BANDS:
        indices = np.where(test_regions == region)[0]
        region_sent = transmitted[indices]
        region_outage = float(np.mean(~region_sent))
        sent_indices = indices[region_sent]

        if len(sent_indices):
            region_per = float(np.mean(chosen_per[sent_indices]))
            region_ber = float(np.mean(chosen_ber[sent_indices]))
            region_target_success = float(
                np.mean(chosen_per[sent_indices] <= TARGET_PER)
            )
        else:
            region_per = float("nan")
            region_ber = float("nan")
            region_target_success = float("nan")

        region_goodput = float(np.mean(chosen_goodput[indices]))
        region_rows.append(
            {
                "snr_band": region,
                "channel_groups": len(indices),
                "outage_probability": region_outage,
                "conditional_per": region_per,
                "conditional_ber": region_ber,
                "goodput_bpshz": region_goodput,
                "target_success_fraction_transmitted": region_target_success,
            }
        )

    region_df = pd.DataFrame(region_rows)
    region_df.to_csv(
        OUTPUT / "experiment27_snr_region_summary.csv", index=False
    )

    # --------------------------------------------------------------
    # Save all candidate predictions and per-group decisions.
    # --------------------------------------------------------------
    all_candidates = pd.DataFrame(
        {
            "group_id": np.arange(N_TEST_GROUPS),
            "snr_db": test_channels["snr_db"],
            "snr_band": test_regions,
            "selected_modulation": selected_names,
            "transmitted": transmitted,
            "selected_actual_per": chosen_per,
            "selected_actual_ber": chosen_ber,
            "selected_goodput_bpshz": chosen_goodput,
        }
    )

    for j, modulation in enumerate(MODULATIONS):
        all_candidates[f"{modulation}_predicted_per"] = np.clip(
            10.0 ** test_pred[:, j], 0.0, 1.0
        )
        all_candidates[f"{modulation}_upper_per"] = test_upper_smoothed_per[:, j]
        all_candidates[f"{modulation}_actual_per"] = test_raw_per[:, j]
        all_candidates[f"{modulation}_actual_ber"] = test_raw_ber[:, j]
        all_candidates[f"{modulation}_eligible"] = eligible[:, j]

    all_candidates.to_csv(
        OUTPUT / "experiment27_test_decisions.csv", index=False
    )

    # --------------------------------------------------------------
    # Model validation metrics on independent test set.
    # --------------------------------------------------------------
    validation_rows = []
    for j, modulation in enumerate(MODULATIONS):
        y_true = test_actual[:, j]
        y_pred = test_pred[:, j]
        upper = test_upper_log[:, j]
        validation_rows.append(
            {
                "modulation": modulation,
                "log_smoothed_PER_MAE": mean_absolute_error(y_true, y_pred),
                "log_smoothed_PER_RMSE": math.sqrt(mean_squared_error(y_true, y_pred)),
                "log_smoothed_PER_R2": r2_score(y_true, y_pred),
                "marginal_upper_coverage": float(np.mean(y_true <= upper)),
            }
        )

    validation_df = pd.DataFrame(validation_rows)
    validation_df.to_csv(
        OUTPUT / "experiment27_test_model_metrics.csv", index=False
    )

    # --------------------------------------------------------------
    # Plots.
    # --------------------------------------------------------------
    strategy_names = [f"Fixed {m}" for m in MODULATIONS] + ["AI + outage"]
    per_values = [
        float(np.mean(fixed_results[m]["per"])) for m in MODULATIONS
    ] + [adaptive_conditional_per]
    goodput_values = [
        float(np.mean(fixed_results[m]["goodput"])) for m in MODULATIONS
    ] + [adaptive_goodput]
    outage_values = [0.0, 0.0, 0.0, outage_probability]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(strategy_names, per_values)
    ax.axhline(TARGET_PER, linestyle="--", label="10% PER target")
    ax.set_ylabel("Conditional PER (transmitted groups)")
    ax.set_title("Experiment 27 — PER comparison")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT / "experiment27_per_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(strategy_names, goodput_values)
    ax.set_ylabel("Average goodput (bit/s/Hz)")
    ax.set_title("Experiment 27 — Goodput including outages")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT / "experiment27_goodput_comparison.png", dpi=180)
    plt.close(fig)

    selection_labels = list(MODULATIONS) + ["OUTAGE"]
    selection_counts = [int(np.sum(selected_names == name)) for name in selection_labels]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(selection_labels, selection_counts)
    ax.set_ylabel("Test channel groups")
    ax.set_title("Experiment 27 — Adaptive controller decisions")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT / "experiment27_selection.png", dpi=180)
    plt.close(fig)

    coverage_values = [
        float(np.mean(test_actual[:, j] <= test_upper_log[:, j]))
        for j in range(len(MODULATIONS))
    ] + [test_joint_coverage]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(list(MODULATIONS) + ["Joint"], coverage_values)
    ax.axhline(1.0 - CONFORMAL_ALPHA, linestyle="--", label="95% requested")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Empirical upper-prediction coverage")
    ax.set_title("Experiment 27 — Independent test coverage")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT / "experiment27_conformal_coverage.png", dpi=180)
    plt.close(fig)

    # --------------------------------------------------------------
    # Persist models and calibration specification.
    # --------------------------------------------------------------
    joblib.dump(models, OUTPUT / "experiment27_per_models.joblib")
    joblib.dump(
        {
            "joint_log10_per_offset": joint_offset,
            "conformal_alpha": CONFORMAL_ALPHA,
            "target_raw_per": TARGET_PER,
            "smoothed_per_threshold": smoothed_per_threshold,
            "packets_per_group": PACKETS_PER_GROUP,
            "bits_per_packet": BITS_PER_PACKET,
            "features": FEATURES,
            "modulations": list(MODULATIONS),
            "bits_per_symbol": BITS_PER_SYMBOL,
            "snr_convention": "Es/N0 dB; unit-energy constellations",
            "channel_model": "single-tap CN(0,1) block Rayleigh",
        },
        OUTPUT / "experiment27_calibration_parameters.joblib",
    )

    # --------------------------------------------------------------
    # Final report.
    # --------------------------------------------------------------
    print("\n" + "=" * 78)
    print("EXPERIMENT 27 — FINAL RESULTS")
    print("=" * 78)
    print("\nFIXED MODULATIONS VS AI ADAPTATION")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\nINDEPENDENT TEST PREDICTION METRICS")
    print(validation_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\nRELIABILITY AND OUTAGE")
    print(f"Test channel groups: {N_TEST_GROUPS}")
    print(f"Transmitted groups: {int(np.sum(transmitted))}")
    print(f"Outage groups: {int(np.sum(~transmitted))}")
    print(f"Outage probability: {outage_probability:.2%}")
    print(f"Conditional PER: {adaptive_conditional_per:.6f}")
    print(f"Conditional BER: {adaptive_conditional_ber:.6f}")
    print(f"Average goodput including outages: {adaptive_goodput:.6f} bit/s/Hz")
    print(
        "Transmitted groups meeting measured PER <= target: "
        f"{target_success_fraction:.2%}"
    )
    print(f"Independent joint conformal test coverage: {test_joint_coverage:.2%}")

    print("\nSNR-REGION RESULTS")
    print(region_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\nCHANNEL-LEVEL BOOTSTRAP 95% INTERVALS")
    print(bootstrap_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\nPAIRED GOODPUT DIFFERENCES (AI MINUS FIXED BASELINE)")
    print(
        paired_goodput_df.to_string(
            index=False, float_format=lambda x: f"{x:.6f}"
        )
    )

    output_files = [
        "experiment27_per_dataset.csv",
        "experiment27_model_training_diagnostics.csv",
        "experiment27_calibration_results.csv",
        "experiment27_test_decisions.csv",
        "experiment27_controller_summary.csv",
        "experiment27_test_model_metrics.csv",
        "experiment27_snr_region_summary.csv",
        "experiment27_bootstrap_intervals.csv",
        "experiment27_paired_goodput_comparison.csv",
        "experiment27_per_models.joblib",
        "experiment27_calibration_parameters.joblib",
        "experiment27_per_comparison.png",
        "experiment27_goodput_comparison.png",
        "experiment27_selection.png",
        "experiment27_conformal_coverage.png",
    ]
    print("\nOUTPUT DIRECTORY:", OUTPUT)
    for filename in output_files:
        print(" -", OUTPUT / filename)

    print("\nMETHODOLOGY NOTES")
    print("- PER is measured directly from packet failures, not inferred from BER.")
    print("- Each channel group is independent across train/calibration/test splits.")
    print("- All three candidate modulations share the same channel and pilot per group.")
    print("- Conformal calibration is joint across the three candidate PER predictions.")
    print("- Outage groups have no BER/PER observation and contribute zero goodput.")
    print("- Goodput excludes pilot/control overhead, coding, scheduling and HARQ.")
    print("- This is uncoded, one-tap block fading; not a full 5G NR/6G PHY.")
    print(f"\nElapsed time: {(time.time() - start_time) / 60.0:.2f} minutes")
    print("EXPERIMENT 27 COMPLETED")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExperiment interrupted by user.")
        raise
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}")
        raise
