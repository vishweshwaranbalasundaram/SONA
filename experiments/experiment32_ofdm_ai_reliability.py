"""
Experiment 32 — OFDM AI Packet Reliability Prediction.

Uses Experiment 31's physical-layer functions and assumptions.
The AI receives pilot-derived features only; it never receives the
true channel taps. Targets are measured packet outcomes from the
Experiment 31 simulator.

Run from repository root:
  .\.venv\Scripts\python.exe .\experiments\experiment32_ofdm_ai_reliability.py --channels 300

This is a synthetic SISO OFDM research model, not a real 6G receiver.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    mean_absolute_error, mean_squared_error, roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
EXP31_PATH = ROOT / "experiments" / "experiment31_multimodulation_ofdm_benchmark.py"
OUT = ROOT / "outputs" / "experiment32"
MODULATIONS = ["BPSK", "QPSK", "16QAM"]
SNRS = [0, 4, 8, 12, 16, 20]
FEATURES = [
    "snr_ebn0_db",
    "pilot_mean_gain_db",
    "pilot_std_gain_db",
    "pilot_min_gain_db",
    "pilot_max_gain_db",
    "pilot_mean_phase_sin",
    "pilot_mean_phase_cos",
    "pilot_phase_coherence",
    "pilot_frequency_correlation",
    "pilot_gain_range_db",
]
SEED = 2032


def load_exp31():
    if not EXP31_PATH.exists():
        raise FileNotFoundError(f"Experiment 31 source not found: {EXP31_PATH}")
    spec = importlib.util.spec_from_file_location("experiment31_module", EXP31_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load Experiment 31 module.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pilot_features(exp, channel_taps, snr_db, rng):
    """
    One known-pilot OFDM sounding symbol using Experiment 31's NFFT,
    CP, pilot locations, channel convolution and LS interpolation.
    The feature engine sees only the noisy received pilot waveform.
    """
    gamma = 10.0 ** (float(snr_db) / 10.0)
    noise_variance = 1.0 / gamma

    grid = np.zeros(exp.NFFT, dtype=np.complex128)
    grid[exp.PILOT_SC] = 1.0 + 0j
    useful = np.fft.ifft(grid, norm="ortho")
    tx = np.concatenate([useful[-exp.CP_LEN:], useful])

    convolved = np.convolve(tx, channel_taps, mode="full")[:len(tx)]
    noise = exp.complex_gaussian(rng, convolved.shape) * np.sqrt(noise_variance)
    received = convolved + noise

    rx_useful = received[exp.CP_LEN:]
    Y = np.fft.fft(rx_useful, norm="ortho")[None, :]
    h_est = exp.estimate_frequency_response_ls(Y, scale=1.0)[0]
    pilot_est = Y[0, exp.PILOT_SC]

    magnitude = np.maximum(np.abs(pilot_est), 1e-12)
    gain_db = 20.0 * np.log10(magnitude)
    phase = np.angle(pilot_est)
    unit_phase = np.exp(1j * phase)

    if len(pilot_est) > 1:
        adjacent = np.mean(unit_phase[1:] * np.conj(unit_phase[:-1]))
        frequency_corr = float(np.abs(adjacent))
    else:
        frequency_corr = 0.0

    phase_mean = np.mean(unit_phase)
    # Include interpolated LS response statistics as channel-shape information.
    estimated_mag_db = 20.0 * np.log10(np.maximum(np.abs(h_est), 1e-12))

    return {
        "snr_ebn0_db": float(snr_db),
        "pilot_mean_gain_db": float(np.mean(gain_db)),
        "pilot_std_gain_db": float(np.std(gain_db)),
        "pilot_min_gain_db": float(np.min(gain_db)),
        "pilot_max_gain_db": float(np.max(gain_db)),
        "pilot_mean_phase_sin": float(np.mean(np.sin(phase))),
        "pilot_mean_phase_cos": float(np.mean(np.cos(phase))),
        "pilot_phase_coherence": float(np.abs(phase_mean)),
        "pilot_frequency_correlation": frequency_corr,
        "pilot_gain_range_db": float(np.percentile(estimated_mag_db, 90) -
                                     np.percentile(estimated_mag_db, 10)),
    }


def generate_dataset(exp, channels: int, packets_per_condition: int) -> pd.DataFrame:
    rows = []
    channel_rng = np.random.default_rng(SEED)
    payload_rng = np.random.default_rng(SEED + 1)

    # Every channel realization is shared across SNR and modulation candidates.
    channel_bank = [exp.generate_channel(channel_rng) for _ in range(channels)]
    payload_bank = payload_rng.integers(
        0, 2, size=(channels, packets_per_condition, exp.PAYLOAD_BITS), dtype=np.uint8
    )

    total = channels * len(SNRS) * len(MODULATIONS) * packets_per_condition
    done = 0
    for channel_id, taps in enumerate(channel_bank):
        for snr_index, snr_db in enumerate(SNRS):
            for mod_index, modulation in enumerate(MODULATIONS):
                for repeat in range(packets_per_condition):
                    # Separate, deterministic streams for pilot sounding and packet noise.
                    pilot_rng = np.random.default_rng(
                        SEED + 10_000_000 + channel_id * 1000 + snr_index * 100 + mod_index * 10 + repeat
                    )
                    packet_rng = np.random.default_rng(
                        SEED + 20_000_000 + channel_id * 1000 + snr_index * 100 + mod_index * 10 + repeat
                    )
                    features = pilot_features(exp, taps, snr_db, pilot_rng)
                    payload = payload_bank[channel_id, repeat]
                    outcome = exp.simulate_packet(
                        payload=payload,
                        channel_taps=taps,
                        snr_db=snr_db,
                        modulation=modulation,
                        csi_mode="LS",
                        rng=packet_rng,
                    )
                    row = {
                        "channel_id": channel_id,
                        "repeat_id": repeat,
                        "modulation": modulation,
                        **features,
                        "actual_ber": outcome["bit_errors"] / exp.PAYLOAD_BITS,
                        "packet_error": int(outcome["packet_error"]),
                        "packet_success": int(outcome["success"]),
                        "bit_errors": int(outcome["bit_errors"]),
                        "harq_attempts": int(outcome["attempts"]),
                        "channel_uses": int(outcome["channel_uses"]),
                        "goodput_bits_per_complex_channel_use": (
                            exp.PAYLOAD_BITS / outcome["channel_uses"]
                            if outcome["success"] and outcome["channel_uses"] else 0.0
                        ),
                    }
                    rows.append(row)
                    done += 1
                    if done % 250 == 0 or done == total:
                        print(f"\rDataset simulation: {done:,}/{total:,}", end="", flush=True)
    print()
    return pd.DataFrame(rows)


def grouped_split(df):
    # Split by channel_id, so no channel realization leaks across partitions.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_val_idx, test_idx = next(splitter.split(df, groups=df["channel_id"]))
    train_val = df.iloc[train_val_idx].copy()
    test = df.iloc[test_idx].copy()

    splitter2 = GroupShuffleSplit(n_splits=1, test_size=0.1875, random_state=SEED + 1)
    train_idx, val_idx = next(splitter2.split(train_val, groups=train_val["channel_id"]))
    train = train_val.iloc[train_idx].copy()
    val = train_val.iloc[val_idx].copy()

    assert set(train.channel_id).isdisjoint(set(val.channel_id))
    assert set(train.channel_id).isdisjoint(set(test.channel_id))
    assert set(val.channel_id).isdisjoint(set(test.channel_id))
    return train, val, test


def train_models(df):
    train, val, test = grouped_split(df)
    models = {}
    calibration = {}
    metric_rows = []

    for modulation in MODULATIONS:
        tr = train[train.modulation == modulation]
        va = val[val.modulation == modulation]
        te = test[test.modulation == modulation]

        Xtr = tr[FEATURES].to_numpy(dtype=float)
        Xva = va[FEATURES].to_numpy(dtype=float)
        Xte = te[FEATURES].to_numpy(dtype=float)
        ytr = tr["packet_error"].to_numpy(dtype=int)
        yva = va["packet_error"].to_numpy(dtype=int)
        yte = te["packet_error"].to_numpy(dtype=int)

        classifier = RandomForestClassifier(
            n_estimators=350, max_depth=18, min_samples_leaf=3,
            max_features=0.9, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED,
        )
        classifier.fit(Xtr, ytr)
        pval = classifier.predict_proba(Xva)[:, list(classifier.classes_).index(1)] \
            if 1 in classifier.classes_ else np.zeros(len(va))
        ptest = classifier.predict_proba(Xte)[:, list(classifier.classes_).index(1)] \
            if 1 in classifier.classes_ else np.zeros(len(te))

        # Conservative empirical probability adjustment from validation residuals.
        offset = float(np.quantile(yva - pval, 0.90))
        upper = np.clip(ptest + offset, 0.0, 1.0)
        pred_class = (ptest >= 0.5).astype(int)

        row = {
            "modulation": modulation,
            "train_rows": len(tr),
            "validation_rows": len(va),
            "test_rows": len(te),
            "test_channel_groups": int(te.channel_id.nunique()),
            "accuracy_at_0.5": float(accuracy_score(yte, pred_class)),
            "balanced_accuracy_at_0.5": float(balanced_accuracy_score(yte, pred_class)),
            "f1_packet_error": float(f1_score(yte, pred_class, zero_division=0)),
            "test_packet_error_rate": float(np.mean(yte)),
            "mean_predicted_packet_error_probability": float(np.mean(ptest)),
            "mean_calibrated_upper_probability": float(np.mean(upper)),
            "validation_residual_q90_offset": offset,
        }
        if len(np.unique(yte)) == 2:
            row["roc_auc"] = float(roc_auc_score(yte, ptest))
        else:
            row["roc_auc"] = None
        metric_rows.append(row)

        # Auxiliary BER regressor is evaluated separately; packet-error classifier
        # remains the primary reliability predictor.
        # Smooth BER so zero-error packets have a finite log target.
        ber_target = np.log10(np.maximum(tr["actual_ber"].to_numpy(dtype=float), 0.5 / 256))
        ber_model = RandomForestRegressor(
            n_estimators=250, max_depth=18, min_samples_leaf=3,
            max_features=0.9, n_jobs=-1, random_state=SEED + 7,
        )
        ber_model.fit(Xtr, ber_target)
        ber_test_actual = np.log10(np.maximum(te["actual_ber"].to_numpy(dtype=float), 0.5 / 256))
        ber_test_pred = ber_model.predict(Xte)
        row["log_ber_mae"] = float(mean_absolute_error(ber_test_actual, ber_test_pred))
        row["log_ber_rmse"] = float(np.sqrt(mean_squared_error(ber_test_actual, ber_test_pred)))

        models[modulation] = {
            "packet_error_classifier": classifier,
            "log_ber_regressor": ber_model,
            "features": FEATURES,
        }
        calibration[modulation] = offset

        print(
            f"{modulation:5s} | test PER={row['test_packet_error_rate']:.4f} "
            f"| balanced acc={row['balanced_accuracy_at_0.5']:.4f} "
            f"| F1={row['f1_packet_error']:.4f} "
            f"| BER-log MAE={row['log_ber_mae']:.4f}"
        )

    bundle = {
        "experiment": "Experiment 32 — OFDM AI Packet Reliability Prediction",
        "model_type": "modulation-specific RandomForestClassifier + auxiliary RandomForestRegressor",
        "models": models,
        "features": FEATURES,
        "modulations": MODULATIONS,
        "packet_error_probability_calibration_offsets": calibration,
        "calibration_quantile": 0.90,
        "snr_training_domain_db": [min(SNRS), max(SNRS)],
        "channel_model": "Experiment 31 three-tap quasi-static Rayleigh/AWGN OFDM, LS pilot estimation",
        "target_definition": "packet_error = 1 if any payload bit is incorrect after up to 3 HARQ attempts",
        "limitations": [
            "Synthetic SISO frequency-selective Rayleigh/AWGN simulation only.",
            "Empirical validation adjustment is not a formal probability guarantee.",
            "The pilot sounding feature observation is a dedicated known-pilot OFDM symbol.",
            "Performance outside the simulated SNR/channel distribution is unvalidated.",
            "Not 3GPP validated and not a real-world 6G radio implementation.",
        ],
    }
    return bundle, pd.DataFrame(metric_rows), train, val, test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", type=int, default=300,
                        help="Independent channel groups (default 300)")
    parser.add_argument("--packets-per-condition", type=int, default=1,
                        help="Payload repetitions per channel/SNR/modulation (default 1)")
    parser.add_argument("--skip-dataset", action="store_true",
                        help="Reuse outputs/experiment32/ofdm_training_dataset.csv")
    args = parser.parse_args()

    if args.channels < 30 and not args.skip_dataset:
        raise SystemExit("Use at least 30 channel groups; 300 or more is recommended.")
    if args.packets_per_condition < 1:
        raise SystemExit("--packets-per-condition must be >= 1")

    OUT.mkdir(parents=True, exist_ok=True)
    exp = load_exp31()
    print("Experiment 32 — OFDM AI Packet Reliability Prediction")
    print(f"Experiment 31 source: {EXP31_PATH}")
    print(f"Channel groups: {args.channels}; SNRs: {SNRS}; modulations: {MODULATIONS}")
    print("Primary target: packet_error after up to 3 HARQ attempts")
    print("AI inputs: pilot-derived features only; true channel taps are not model inputs.")

    if args.skip_dataset:
        dataset_path = OUT / "ofdm_training_dataset.csv"
        if not dataset_path.exists():
            raise SystemExit(f"Dataset not found: {dataset_path}")
        df = pd.read_csv(dataset_path)
    else:
        df = generate_dataset(exp, args.channels, args.packets_per_condition)
        dataset_path = OUT / "ofdm_training_dataset.csv"
        df.to_csv(dataset_path, index=False)

    required = {"channel_id", "modulation", "actual_ber", "packet_error", *FEATURES}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Dataset is missing required columns: {sorted(missing)}")
    if df[FEATURES].isna().any().any() or not np.isfinite(df[FEATURES].to_numpy()).all():
        raise SystemExit("Non-finite feature values found; refusing to train.")

    print(f"\nDataset saved: {dataset_path}")
    print(f"Rows: {len(df):,}; channel groups: {df.channel_id.nunique():,}")
    print("\nPacket error rate by modulation:")
    print(df.groupby("modulation")["packet_error"].mean().to_string())

    bundle, metrics, train, val, test = train_models(df)
    model_path = OUT / "experiment32_ofdm_reliability_models.joblib"
    metrics_path = OUT / "experiment32_model_metrics.csv"
    summary_path = OUT / "experiment32_summary.json"

    joblib.dump(bundle, model_path)
    metrics.to_csv(metrics_path, index=False)
    summary = {
        "experiment": "Experiment 32 — OFDM AI Packet Reliability Prediction",
        "dataset_rows": int(len(df)),
        "channel_groups": int(df.channel_id.nunique()),
        "train_channel_groups": int(train.channel_id.nunique()),
        "validation_channel_groups": int(val.channel_id.nunique()),
        "test_channel_groups": int(test.channel_id.nunique()),
        "feature_names": FEATURES,
        "snr_points_ebn0_db": SNRS,
        "modulations": MODULATIONS,
        "metrics": metrics.replace({np.nan: None}).to_dict(orient="records"),
        "model_path": str(model_path),
        "dataset_path": str(dataset_path),
        "note": "All splits are grouped by channel_id. Results are synthetic and empirical.",
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved:")
    print(f"  Dataset : {dataset_path}")
    print(f"  Models  : {model_path}")
    print(f"  Metrics : {metrics_path}")
    print(f"  Summary : {summary_path}")
    print("\nEXPERIMENT 32 TRAINING COMPLETED")


if __name__ == "__main__":
    main()
