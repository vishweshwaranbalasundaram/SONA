
"""
EXPERIMENT 25
RELIABILITY-CALIBRATED AI ADAPTIVE MODULATION

Improvements over Experiment 24:
1. Separate BER prediction models for each modulation.
2. Separate calibration by modulation and SNR region.
3. More conservative 95th-percentile residual calibration.
4. Group-based train / calibration / test separation.
5. SNR-region reliability evaluation.
6. Explicit fallback when no modulation qualifies.
7. Compare actual BER and throughput against fixed modulation.

Uses the existing Experiment 24 dataset.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import GroupShuffleSplit


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)

DATASET = OUTPUT / "ai_ber_training_dataset.csv"

MODULATIONS = ["BPSK", "QPSK", "16QAM"]

TARGET_BER = 0.01

CALIBRATION_QUANTILE = 0.95

# Three broad SNR regions.
SNR_BANDS = {
    "Low": (-np.inf, 8.0),
    "Medium": (8.0, 17.0),
    "High": (17.0, np.inf)
}

FEATURES = [
    "snr_db",
    "pilot_gain_db",
    "pilot_phase_sin",
    "pilot_phase_cos",
    "posterior_gain_db",
    "posterior_phase_sin",
    "posterior_phase_cos",
    "posterior_variance",
    "effective_snr_db"
]

SEED = 2026

print("=" * 75)
print("EXPERIMENT 25: RELIABILITY-CALIBRATED AI CONTROLLER")
print("=" * 75)


# ============================================================
# 2. LOAD DATASET
# ============================================================

if not DATASET.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET}\n"
        "Run Experiment 24 first."
    )

df = pd.read_csv(DATASET)

required = (
    FEATURES
    + [
        "channel_id",
        "snr_db",
        "modulation",
        "log_ber",
        "actual_ber",
        "packet_error",
        "throughput"
    ]
)

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Dataset is missing columns: {missing}"
    )

print("\nDATASET")
print("-" * 75)
print("Rows:", len(df))
print("Unique channel groups:", df["channel_id"].nunique())
print("Features:", len(FEATURES))


# ============================================================
# 3. CREATE SNR BANDS
# ============================================================

def get_snr_band(snr):

    for name, (lower, upper) in SNR_BANDS.items():

        if lower <= snr < upper:
            return name

    raise ValueError(f"Unexpected SNR: {snr}")


df["snr_band"] = df["snr_db"].apply(get_snr_band)

print("\nSNR REGION DISTRIBUTION")
print("-" * 75)

print(
    df.groupby(["snr_band", "modulation"], observed=True)
    .size()
    .unstack()
)


# ============================================================
# 4. GROUP-BASED DATA SPLIT
# ============================================================

# Every observation from a channel stays in the same split.

groups = df["channel_id"].values

split1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=SEED
)

train_val_idx, test_idx = next(
    split1.split(df, groups=groups)
)

train_val = df.iloc[train_val_idx].copy()
test = df.iloc[test_idx].copy()

split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.1765,
    random_state=SEED + 1
)

train_idx, calibration_idx = next(
    split2.split(
        train_val,
        groups=train_val["channel_id"].values
    )
)

train = train_val.iloc[train_idx].copy()
calibration = train_val.iloc[calibration_idx].copy()

print("\nGROUP SPLIT")
print("-" * 75)

for name, data in [
    ("Training", train),
    ("Calibration", calibration),
    ("Testing", test)
]:

    print(
        f"{name:12s}: "
        f"{len(data):5d} rows | "
        f"{data['channel_id'].nunique():4d} independent channels"
    )


# Confirm no channel group is shared.
train_groups = set(train.channel_id)
cal_groups = set(calibration.channel_id)
test_groups = set(test.channel_id)

assert train_groups.isdisjoint(cal_groups)
assert train_groups.isdisjoint(test_groups)
assert cal_groups.isdisjoint(test_groups)

print("\nChannel leakage check: PASSED")


# ============================================================
# 5. TRAIN SEPARATE MODELS
# ============================================================

models = {}

print("\nTRAINING MODULATION-SPECIFIC MODELS")
print("-" * 75)

for index, modulation in enumerate(MODULATIONS):

    train_mod = train[
        train["modulation"] == modulation
    ]

    X = train_mod[FEATURES].values
    y = train_mod["log_ber"].values

    model = RandomForestRegressor(
        n_estimators=350,
        max_depth=18,
        min_samples_leaf=3,
        max_features=0.9,
        n_jobs=-1,
        random_state=SEED + index
    )

    model.fit(X, y)

    models[modulation] = model

    print(
        f"{modulation:8s}: "
        f"{len(train_mod)} training samples"
    )


# ============================================================
# 6. CALIBRATE EACH MODULATION AND SNR REGION
# ============================================================

calibration_offsets = {}

print("\nSNR-AWARE CALIBRATION")
print("-" * 75)

for modulation in MODULATIONS:

    model = models[modulation]

    calibration_offsets[modulation] = {}

    for band in SNR_BANDS:

        subset = calibration[
            (calibration["modulation"] == modulation)
            & (calibration["snr_band"] == band)
        ].copy()

        if len(subset) < 40:

            raise RuntimeError(
                f"Insufficient calibration data for "
                f"{modulation}/{band}: {len(subset)} rows"
            )

        X = subset[FEATURES].values
        actual = subset["log_ber"].values

        predicted = model.predict(X)

        residuals = actual - predicted

        offset = float(
            np.quantile(
                residuals,
                CALIBRATION_QUANTILE
            )
        )

        calibration_offsets[modulation][band] = offset

        print(
            f"{modulation:8s} | "
            f"{band:7s} | "
            f"Samples {len(subset):3d} | "
            f"Offset {offset:+.4f}"
        )


# ============================================================
# 7. PREDICT TEST BER
# ============================================================

test = test.copy()

for modulation in MODULATIONS:

    model = models[modulation]

    mask = (
        test["modulation"] == modulation
    )

    subset = test.loc[mask]

    predictions = model.predict(
        subset[FEATURES].values
    )

    offsets = subset["snr_band"].map(
        calibration_offsets[modulation]
    ).values

    upper_log_ber = (
        predictions + offsets
    )

    test.loc[
        mask,
        "predicted_log_ber"
    ] = predictions

    test.loc[
        mask,
        "upper_predicted_ber"
    ] = np.clip(
        10.0 ** upper_log_ber,
        0.0,
        1.0
    )


# ============================================================
# 8. TEST PREDICTION QUALITY
# ============================================================

print("\nTEST PREDICTION QUALITY")
print("-" * 75)

model_metrics = []

for modulation in MODULATIONS:

    subset = test[
        test["modulation"] == modulation
    ]

    actual = subset["log_ber"].values
    predicted = subset["predicted_log_ber"].values

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    r2 = r2_score(
        actual,
        predicted
    )

    covered = (
        actual <=
        np.log10(
            np.maximum(
                subset["upper_predicted_ber"].values,
                1e-12
            )
        )
    )

    coverage = float(
        np.mean(covered)
    )

    model_metrics.append({
        "modulation": modulation,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "test_coverage": coverage
    })

    print(
        f"{modulation:8s} | "
        f"MAE {mae:.4f} | "
        f"RMSE {rmse:.4f} | "
        f"R2 {r2:.4f} | "
        f"Coverage {coverage:.3f}"
    )


# ============================================================
# 9. FIXED MODULATION BASELINES
# ============================================================

print("\nFIXED MODULATION BASELINES")
print("-" * 75)

fixed_results = []

for modulation in MODULATIONS:

    subset = test[
        test["modulation"] == modulation
    ]

    result = {
        "controller": f"Fixed {modulation}",
        "actual_ber": subset["actual_ber"].mean(),
        "packet_error_rate": subset["packet_error"].mean(),
        "throughput": subset["throughput"].mean()
    }

    fixed_results.append(result)

    print(
        f"{modulation:8s} | "
        f"BER {result['actual_ber']:.6e} | "
        f"PER {result['packet_error_rate']:.4f} | "
        f"Throughput {result['throughput']:.4f}"
    )


# ============================================================
# 10. RELIABILITY-AWARE ADAPTIVE CONTROLLER
# ============================================================

def choose_modulation(group):

    # Highest spectral efficiency first.
    candidates = [
        "16QAM",
        "QPSK",
        "BPSK"
    ]

    for modulation in candidates:

        row = group[
            group["modulation"] == modulation
        ].iloc[0]

        estimated_upper_ber = (
            row["upper_predicted_ber"]
        )

        if estimated_upper_ber <= TARGET_BER:

            return row

    # No modulation qualifies.
    # Use BPSK as a fallback, but mark it as
    # a reliability target failure.
    return group[
        group["modulation"] == "BPSK"
    ].iloc[0]


chosen_rows = []

for channel_id, group in test.groupby(
    "channel_id",
    sort=False
):

    chosen = choose_modulation(group)

    chosen_rows.append(chosen)

chosen = pd.DataFrame(
    chosen_rows
).copy()

chosen["target_qualified"] = (
    chosen["upper_predicted_ber"]
    <= TARGET_BER
)

chosen["actual_target_met"] = (
    chosen["actual_ber"]
    <= TARGET_BER
)


# ============================================================
# 11. OVERALL ADAPTIVE RESULTS
# ============================================================

def summarize_controller(name, data):

    return {
        "controller": name,
        "actual_ber": float(
            data["actual_ber"].mean()
        ),
        "packet_error_rate": float(
            data["packet_error"].mean()
        ),
        "throughput": float(
            data["throughput"].mean()
        ),
        "target_qualified_fraction": float(
            data["target_qualified"].mean()
        ) if "target_qualified" in data else np.nan,
        "actual_target_met_fraction": float(
            data["actual_target_met"].mean()
        ) if "actual_target_met" in data else np.nan
    }


adaptive_result = summarize_controller(
    "RF SNR-aware adaptive",
    chosen
)

print("\nADAPTIVE CONTROLLER RESULTS")
print("-" * 75)

for key, value in adaptive_result.items():

    print(f"{key:30s}: {value}")


# ============================================================
# 12. MODULATION SELECTION COUNTS
# ============================================================

print("\nMODULATION SELECTION")
print("-" * 75)

print(
    chosen["modulation"]
    .value_counts()
    .reindex(MODULATIONS, fill_value=0)
)


# ============================================================
# 13. SNR REGION RELIABILITY ANALYSIS
# ============================================================

print("\nRELIABILITY BY SNR REGION")
print("=" * 95)

region_results = []

for band in SNR_BANDS:

    subset = chosen[
        chosen["snr_band"] == band
    ]

    if subset.empty:
        continue

    result = {
        "snr_band": band,
        "channels": len(subset),
        "actual_ber": subset["actual_ber"].mean(),
        "packet_error_rate": subset["packet_error"].mean(),
        "throughput": subset["throughput"].mean(),
        "target_qualified_fraction": subset["target_qualified"].mean(),
        "actual_target_met_fraction": subset["actual_target_met"].mean()
    }

    region_results.append(result)

    print(
        f"{band:8s} | "
        f"Channels {len(subset):4d} | "
        f"BER {result['actual_ber']:.6e} | "
        f"PER {result['packet_error_rate']:.4f} | "
        f"TP {result['throughput']:.4f} | "
        f"Qualified {result['target_qualified_fraction']:.3f} | "
        f"Actually met {result['actual_target_met_fraction']:.3f}"
    )


# ============================================================
# 14. CHECK HOW OFTEN QUALIFIED DECISIONS WERE SUCCESSFUL
# ============================================================

qualified = chosen[
    chosen["target_qualified"]
]

print("\nQUALIFIED DECISION AUDIT")
print("-" * 75)

print("Qualified channels:", len(qualified))

if len(qualified) > 0:

    qualified_success = (
        qualified["actual_target_met"].mean()
    )

    print(
        "Fraction of qualified channels whose measured "
        "packet BER met the target:",
        f"{qualified_success:.4f}"
    )

    print(
        "Mean actual BER among qualified channels:",
        f"{qualified['actual_ber'].mean():.6e}"
    )

else:

    print(
        "No test channels passed the conservative "
        "predicted BER threshold."
    )


# ============================================================
# 15. SAVE RESULTS
# ============================================================

test.to_csv(
    OUTPUT / "experiment25_all_predictions.csv",
    index=False
)

chosen.to_csv(
    OUTPUT / "experiment25_adaptive_decisions.csv",
    index=False
)

pd.DataFrame(
    model_metrics
).to_csv(
    OUTPUT / "experiment25_model_metrics.csv",
    index=False
)

pd.DataFrame(
    region_results
).to_csv(
    OUTPUT / "experiment25_snr_region_results.csv",
    index=False
)

summary = (
    fixed_results
    + [adaptive_result]
)

pd.DataFrame(
    summary
).to_csv(
    OUTPUT / "experiment25_controller_summary.csv",
    index=False
)


# ============================================================
# 16. PLOT BER BY SNR REGION
# ============================================================

region_df = pd.DataFrame(region_results)

if not region_df.empty:

    plt.figure(figsize=(9, 5))

    plt.bar(
        region_df["snr_band"],
        region_df["actual_ber"]
    )

    plt.axhline(
        TARGET_BER,
        linestyle="--",
        label="1% target"
    )

    plt.yscale("log")

    plt.xlabel("SNR region")
    plt.ylabel("Actual BER")

    plt.title(
        "Experiment 25: Adaptive BER by SNR Region"
    )

    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "experiment25_snr_region_ber.png",
        dpi=200
    )

    plt.close()


# ============================================================
# 17. PLOT MODULATION SELECTION
# ============================================================

selection = (
    chosen["modulation"]
    .value_counts()
    .reindex(MODULATIONS, fill_value=0)
)

plt.figure(figsize=(8, 5))

plt.bar(
    selection.index,
    selection.values
)

plt.xlabel("Modulation")
plt.ylabel("Selected channels")

plt.title(
    "Experiment 25: AI Modulation Selection"
)

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT / "experiment25_modulation_selection.png",
    dpi=200
)

plt.close()


# ============================================================
# 18. FEATURE IMPORTANCE
# ============================================================

plt.figure(figsize=(10, 7))

for modulation in MODULATIONS:

    importance = models[
        modulation
    ].feature_importances_

    plt.plot(
        importance,
        label=modulation,
        marker="o"
    )

plt.xticks(
    range(len(FEATURES)),
    FEATURES,
    rotation=55,
    ha="right"
)

plt.ylabel("Feature importance")
plt.title(
    "Experiment 25: Feature Importance by Modulation"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT / "experiment25_feature_importance.png",
    dpi=200
)

plt.close()


# ============================================================
# 19. SAVE MODELS AND CALIBRATION
# ============================================================

import joblib

joblib.dump(
    {
        "models": models,
        "calibration_offsets": calibration_offsets,
        "features": FEATURES,
        "snr_bands": SNR_BANDS,
        "target_ber": TARGET_BER,
        "calibration_quantile": CALIBRATION_QUANTILE
    },
    OUTPUT / "experiment25_reliability_controller.joblib"
)


# ============================================================
# 20. FINAL REPORT
# ============================================================

print("\n" + "=" * 95)
print("EXPERIMENT 25 COMPLETED")
print("=" * 95)

print("\nFINAL COMPARISON")

print(
    f"{'Controller':25s}"
    f"{'BER':>14s}"
    f"{'PER':>12s}"
    f"{'Throughput':>14s}"
)

print("-" * 70)

for result in summary:

    print(
        f"{result['controller']:25s}"
        f"{result['actual_ber']:>14.6e}"
        f"{result['packet_error_rate']:>12.4f}"
        f"{result['throughput']:>14.4f}"
    )

print("\nOUTPUT FILES")
print("-" * 75)

for filename in [
    "experiment25_all_predictions.csv",
    "experiment25_adaptive_decisions.csv",
    "experiment25_model_metrics.csv",
    "experiment25_snr_region_results.csv",
    "experiment25_controller_summary.csv",
    "experiment25_snr_region_ber.png",
    "experiment25_modulation_selection.png",
    "experiment25_feature_importance.png",
    "experiment25_reliability_controller.joblib"
]:

    print(filename)

print("\nEXPERIMENT 25 FINISHED.")
