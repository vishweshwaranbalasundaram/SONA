"""
Experiment 35 — Prepare an unadjusted Random Forest bundle for controller testing.

Why:
- Experiment32's Random Forest models are retained unchanged.
- The old additive residual offsets are set to zero in a COPY of the bundle.
- The sigmoid-calibrated Experiment34 models are not used for this baseline.
- The source Experiment32 bundle is never overwritten.

Run from the NVIDIA_SONA project root:
  .\\.venv\\Scripts\\python.exe .\\experiments\\experiment35_prepare_raw_baseline_bundle.py

Then change Experiment33's model-bundle path to:
  outputs/experiment35/experiment35_raw_rf_no_offset_bundle.joblib

Leave Experiment33's target PER at 0.10 for the first comparison.
"""

from __future__ import annotations

import copy
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT
    / "outputs"
    / "experiment32"
    / "experiment32_ofdm_reliability_models.joblib"
)

OUTPUT_DIR = ROOT / "outputs" / "experiment35"
DESTINATION = OUTPUT_DIR / "experiment35_raw_rf_no_offset_bundle.joblib"

MODULATIONS = ("BPSK", "QPSK", "16QAM")


def main() -> None:
    print("=" * 76)
    print("EXPERIMENT 35 — PREPARE RAW RANDOM FOREST BASELINE")
    print("=" * 76)

    if not SOURCE.exists():
        raise FileNotFoundError(f"Original Experiment32 bundle not found: {SOURCE}")

    original = joblib.load(SOURCE)
    if not isinstance(original, dict):
        raise TypeError(
            f"Expected a dictionary model bundle, received {type(original).__name__}"
        )

    if not isinstance(original.get("models"), dict):
        raise ValueError(
            "Original bundle does not contain a 'models' dictionary. "
            f"Available keys: {list(original.keys())}"
        )

    missing_models = [m for m in MODULATIONS if m not in original["models"]]
    if missing_models:
        raise KeyError(
            f"Original bundle is missing models: {missing_models}. "
            f"Available models: {list(original['models'].keys())}"
        )

    # Deep copy so editing nested metadata cannot mutate the loaded source object.
    baseline = copy.deepcopy(original)

    old_offsets = baseline.get(
        "packet_error_probability_calibration_offsets", {}
    )
    print("\nOriginal additive offsets:")
    for modulation in MODULATIONS:
        print(f"  {modulation:6s}: {old_offsets.get(modulation, 'not present')}")

    # Preserve the exact trained Random Forest estimators. Only remove the
    # old additive probability correction.
    baseline["packet_error_probability_calibration_offsets"] = {
        modulation: 0.0 for modulation in MODULATIONS
    }
    baseline["probability_calibration_method"] = "none_raw_random_forest"
    baseline["calibration_note"] = (
        "Experiment35 controller baseline: original Experiment32 Random Forest "
        "classifiers are unchanged. Additive Experiment32 residual offsets have "
        "been set to zero. Use predict_proba output directly as the raw model "
        "probability; do not add another offset."
    )
    baseline["prepared_for_experiment"] = 35

    # Validate interface expected by Experiment33.
    for modulation in MODULATIONS:
        model_info = baseline["models"][modulation]
        if "packet_error_classifier" not in model_info:
            raise KeyError(
                f"{modulation} entry is missing packet_error_classifier. "
                f"Entry keys: {list(model_info.keys())}"
            )
        classifier = model_info["packet_error_classifier"]
        if not hasattr(classifier, "predict_proba"):
            raise TypeError(
                f"{modulation} classifier does not expose predict_proba()."
            )
        if not hasattr(classifier, "classes_"):
            raise TypeError(
                f"{modulation} classifier has not been fitted (classes_ missing)."
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(baseline, DESTINATION)

    # Reload from disk and verify the saved copy.
    saved = joblib.load(DESTINATION)
    saved_offsets = saved.get(
        "packet_error_probability_calibration_offsets", {}
    )
    for modulation in MODULATIONS:
        if float(saved_offsets.get(modulation, float("nan"))) != 0.0:
            raise RuntimeError(
                f"Saved offset for {modulation} is not zero: "
                f"{saved_offsets.get(modulation)}"
            )

    print("\nPrepared baseline:")
    print(f"  {DESTINATION.relative_to(ROOT)}")
    print("\nSaved additive offsets:")
    for modulation in MODULATIONS:
        print(f"  {modulation:6s}: {saved_offsets[modulation]:.1f}")

    print("\nModel types in saved bundle:")
    for modulation in MODULATIONS:
        model = saved["models"][modulation]["packet_error_classifier"]
        print(f"  {modulation:6s}: {type(model).__name__}")

    print("\nOriginal Experiment32 bundle was not changed.")
    print("\nNEXT:")
    print("1. In experiment33_ai_adaptive_modulation.py, find:")
    print("     experiment32_ofdm_reliability_models.joblib")
    print("2. Change only that model path to:")
    print("     outputs/experiment35/experiment35_raw_rf_no_offset_bundle.joblib")
    print("3. Keep target PER = 0.10.")
    print("4. Run Experiment33 on a larger test set, e.g. --channels 300.")
    print("\nEXPERIMENT 35 BUNDLE PREPARATION COMPLETE")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nEXPERIMENT 35 FAILED: {type(exc).__name__}: {exc}")
        raise
