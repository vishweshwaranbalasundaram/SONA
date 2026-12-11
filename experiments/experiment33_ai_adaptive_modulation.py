r"""
Experiment 33 — AI-Based Adaptive Modulation Controller for OFDM.

Loads the Experiment 32 OFDM reliability models, obtains pilot-derived
features on independent test channels, selects a modulation whose
predicted packet-error probability is below a target, and evaluates
the selected modulation using the Experiment 31 packet simulator.

Important:
- The test channel IDs are newly generated and are not Experiment 32 training IDs.
- The controller uses pilot-derived features only; it does not see true channel taps.
- Actual packet outcomes are measured by the Experiment 31 LS receiver.
- This is a synthetic SISO Rayleigh/AWGN research simulation, not a real 6G radio.

Run from repository root:
  .\.venv\Scripts\python.exe .\experiments\experiment33_ai_adaptive_modulation.py --channels 300
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP31_PATH = ROOT / "experiments" / "experiment31_multimodulation_ofdm_benchmark.py"
MODEL_PATH = ROOT / "outputs" / "experiment35" / "experiment35_raw_rf_no_offset_bundle.joblib"
OUT = ROOT / "outputs" / "experiment33"

MODULATIONS = ["BPSK", "QPSK", "16QAM"]
BITS_PER_SYMBOL = {"BPSK": 1, "QPSK": 2, "16QAM": 4}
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
SEED = 2033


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
    """Pilot-only sounding; features are calculated from the received pilots."""
    noise_variance = 10.0 ** (-float(snr_db) / 10.0)
    grid = np.zeros(exp.NFFT, dtype=np.complex128)
    grid[exp.PILOT_SC] = 1.0 + 0j
    useful = np.fft.ifft(grid, norm="ortho")
    tx = np.concatenate([useful[-exp.CP_LEN:], useful])
    convolved = np.convolve(tx, channel_taps, mode="full")[:len(tx)]
    received = convolved + exp.complex_gaussian(rng, convolved.shape) * np.sqrt(noise_variance)
    Y = np.fft.fft(received[exp.CP_LEN:], norm="ortho")[None, :]
    h_est = exp.estimate_frequency_response_ls(Y, scale=1.0)[0]
    pilot_est = Y[0, exp.PILOT_SC]

    mag_db = 20.0 * np.log10(np.maximum(np.abs(pilot_est), 1e-12))
    phase = np.angle(pilot_est)
    unit = np.exp(1j * phase)
    phase_mean = np.mean(unit)
    adjacent = np.mean(unit[1:] * np.conj(unit[:-1]))
    interpolated_db = 20.0 * np.log10(np.maximum(np.abs(h_est), 1e-12))

    return {
        "snr_ebn0_db": float(snr_db),
        "pilot_mean_gain_db": float(np.mean(mag_db)),
        "pilot_std_gain_db": float(np.std(mag_db)),
        "pilot_min_gain_db": float(np.min(mag_db)),
        "pilot_max_gain_db": float(np.max(mag_db)),
        "pilot_mean_phase_sin": float(np.mean(np.sin(phase))),
        "pilot_mean_phase_cos": float(np.mean(np.cos(phase))),
        "pilot_phase_coherence": float(np.abs(phase_mean)),
        "pilot_frequency_correlation": float(np.abs(adjacent)),
        "pilot_gain_range_db": float(np.percentile(interpolated_db, 90) -
                                     np.percentile(interpolated_db, 10)),
    }


def predict_failure(bundle, modulation, feature_row):
    model_info = bundle["models"][modulation]
    X = pd.DataFrame([feature_row])[FEATURES].to_numpy(dtype=float)
    classifier = model_info["packet_error_classifier"]
    if 1 in classifier.classes_:
        idx = list(classifier.classes_).index(1)
        raw_probability = float(classifier.predict_proba(X)[0, idx])
    else:
        raw_probability = 0.0

    # Experiment35 sets this additive offset to zero. The controller therefore
    # uses the original Random Forest probability directly for this baseline.
    # This prediction is not a formal reliability guarantee.
    offset = float(bundle["packet_error_probability_calibration_offsets"].get(modulation, 0.0))
    adjusted_probability = float(np.clip(raw_probability + offset, 0.0, 1.0))

    ber_model = model_info["log_ber_regressor"]
    predicted_log_ber = float(ber_model.predict(X)[0])
    predicted_ber = float(np.clip(10.0 ** predicted_log_ber, 0.0, 1.0))
    return adjusted_probability, raw_probability, predicted_ber


def choose_modulation(bundle, feature_row, per_target):
    """
    Choose the highest spectral-efficiency modulation predicted to meet
    the PER target. If none qualifies, declare outage (do not transmit).
    """
    decisions = {}
    for modulation in MODULATIONS:
        adjusted, raw, ber = predict_failure(bundle, modulation, feature_row)
        decisions[modulation] = {
            "predicted_per": adjusted,
            "raw_predicted_per": raw,
            "predicted_ber": ber,
            "qualified": adjusted <= per_target,
        }

    qualified = [m for m in MODULATIONS if decisions[m]["qualified"]]
    selected = max(qualified, key=lambda m: BITS_PER_SYMBOL[m]) if qualified else "OUTAGE"
    return selected, decisions


def simulate_test(exp, bundle, channels, per_target):
    rows = []
    payload_rng = np.random.default_rng(SEED + 1)
    payloads = payload_rng.integers(0, 2, (channels, exp.PAYLOAD_BITS), dtype=np.uint8)
    channel_rng = np.random.default_rng(SEED)
    channel_bank = [exp.generate_channel(channel_rng) for _ in range(channels)]

    total = channels * len(SNRS)
    done = 0
    for channel_id, taps in enumerate(channel_bank):
        for snr_index, snr_db in enumerate(SNRS):
            pilot_rng = np.random.default_rng(
                SEED + 10_000_000 + channel_id * 100 + snr_index
            )
            feature_row = pilot_features(exp, taps, snr_db, pilot_rng)
            selected, predictions = choose_modulation(bundle, feature_row, per_target)

            # Evaluate every fixed-modulation baseline on the same channel and payload.
            outcomes = {}
            for mod_index, modulation in enumerate(MODULATIONS):
                packet_rng = np.random.default_rng(
                    SEED + 20_000_000 + channel_id * 1000 + snr_index * 10 + mod_index
                )
                outcomes[modulation] = exp.simulate_packet(
                    payload=payloads[channel_id],
                    channel_taps=taps,
                    snr_db=snr_db,
                    modulation=modulation,
                    csi_mode="LS",
                    rng=packet_rng,
                )

            # Adaptive strategy transmits only the chosen modulation.
            # Reuse the same test channel/payload but a separate noise stream.
            if selected != "OUTAGE":
                adaptive_rng = np.random.default_rng(
                    SEED + 30_000_000 + channel_id * 100 + snr_index
                )
                adaptive_outcome = exp.simulate_packet(
                    payload=payloads[channel_id],
                    channel_taps=taps,
                    snr_db=snr_db,
                    modulation=selected,
                    csi_mode="LS",
                    rng=adaptive_rng,
                )
            else:
                adaptive_outcome = None

            base = {
                "channel_id": channel_id,
                **feature_row,
                "selected_modulation": selected,
                "outage": int(selected == "OUTAGE"),
                "per_target": per_target,
            }
            for modulation in MODULATIONS:
                base[f"predicted_per_{modulation}"] = predictions[modulation]["predicted_per"]
                base[f"predicted_ber_{modulation}"] = predictions[modulation]["predicted_ber"]
                result = outcomes[modulation]
                base[f"actual_per_{modulation}"] = int(result["packet_error"])
                base[f"actual_ber_{modulation}"] = result["bit_errors"] / exp.PAYLOAD_BITS
                base[f"success_{modulation}"] = int(result["success"])
                base[f"attempts_{modulation}"] = int(result["attempts"])
                base[f"channel_uses_{modulation}"] = int(result["channel_uses"])

            if adaptive_outcome is None:
                base.update({
                    "adaptive_packet_error": np.nan,
                    "adaptive_ber": np.nan,
                    "adaptive_success": 0,
                    "adaptive_attempts": 0,
                    "adaptive_channel_uses": 0,
                    "adaptive_goodput": 0.0,
                })
            else:
                base.update({
                    "adaptive_packet_error": int(adaptive_outcome["packet_error"]),
                    "adaptive_ber": adaptive_outcome["bit_errors"] / exp.PAYLOAD_BITS,
                    "adaptive_success": int(adaptive_outcome["success"]),
                    "adaptive_attempts": int(adaptive_outcome["attempts"]),
                    "adaptive_channel_uses": int(adaptive_outcome["channel_uses"]),
                    "adaptive_goodput": (
                        exp.PAYLOAD_BITS / adaptive_outcome["channel_uses"]
                        if adaptive_outcome["success"] and adaptive_outcome["channel_uses"] else 0.0
                    ),
                })
            rows.append(base)
            done += 1
            if done % 100 == 0 or done == total:
                print(f"\rIndependent test evaluation: {done:,}/{total:,}", end="", flush=True)
    print()
    return pd.DataFrame(rows)


def summarize(df):
    rows = []
    for modulation in MODULATIONS:
        per = df[f"actual_per_{modulation}"].to_numpy(dtype=float)
        success = df[f"success_{modulation}"].to_numpy(dtype=float)
        uses = df[f"channel_uses_{modulation}"].to_numpy(dtype=float)
        total_bits = len(df) * 256
        goodput = float(np.sum(success) * 256 / np.sum(uses)) if np.sum(uses) else 0.0
        rows.append({
            "strategy": f"Fixed {modulation}",
            "transmission_rate": 1.0,
            "outage_rate": 0.0,
            "packet_error_rate": float(np.mean(per)),
            "packet_success_rate": float(np.mean(success)),
            "goodput_bits_per_complex_channel_use": goodput,
            "mean_harq_attempts": float(np.mean(df[f"attempts_{modulation}"])),
        })

    tx = df[df["outage"] == 0]
    total_channel_uses = float(tx["adaptive_channel_uses"].sum())
    total_success = float(tx["adaptive_success"].sum())
    goodput = float(total_success * 256 / total_channel_uses) if total_channel_uses else 0.0
    rows.append({
        "strategy": "AI adaptive",
        "transmission_rate": float(1.0 - df["outage"].mean()),
        "outage_rate": float(df["outage"].mean()),
        "packet_error_rate": float(tx["adaptive_packet_error"].mean()) if len(tx) else np.nan,
        "packet_success_rate": float(tx["adaptive_success"].mean()) if len(tx) else np.nan,
        "goodput_bits_per_complex_channel_use": goodput,
        "mean_harq_attempts": float(tx["adaptive_attempts"].mean()) if len(tx) else 0.0,
    })
    return pd.DataFrame(rows)


def save_plots(summary, df):
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(summary["strategy"], summary["goodput_bits_per_complex_channel_use"])
    ax.set_ylabel("Goodput (payload bits / complex channel use)")
    ax.set_title("Experiment 33 — Fixed vs AI Adaptive Modulation")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "experiment33_goodput_comparison.png", dpi=180)
    plt.close(fig)

    per_rows = []
    for snr in SNRS:
        subset = df[df["snr_ebn0_db"] == snr]
        item = {"snr_ebn0_db": snr}
        for mod in MODULATIONS:
            item[f"fixed_{mod}_per"] = subset[f"actual_per_{mod}"].mean()
        transmitted = subset[subset["outage"] == 0]
        item["adaptive_per"] = transmitted["adaptive_packet_error"].mean() if len(transmitted) else np.nan
        item["adaptive_outage"] = subset["outage"].mean()
        per_rows.append(item)
    per_df = pd.DataFrame(per_rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    for col in ["fixed_BPSK_per", "fixed_QPSK_per", "fixed_16QAM_per", "adaptive_per"]:
        ax.plot(per_df["snr_ebn0_db"], per_df[col], marker="o", label=col.replace("_per", ""))
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("Packet Error Rate")
    ax.set_title("Experiment 33 — Packet Error Rate vs Eb/N0")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "experiment33_per_vs_snr.png", dpi=180)
    plt.close(fig)
    per_df.to_csv(OUT / "experiment33_per_by_snr.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", type=int, default=300,
                        help="Independent unseen test channel groups (default 300)")
    parser.add_argument("--per-target", type=float, default=0.10,
                        help="Maximum predicted PER allowed for transmission (default 0.10)")
    args = parser.parse_args()
    if args.channels < 30:
        raise SystemExit("Use at least 30 independent test channels.")
    if not 0.0 < args.per_target < 1.0:
        raise SystemExit("--per-target must be between 0 and 1.")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Experiment35 raw Random Forest bundle not found: {MODEL_PATH}\n"
            "Run experiment35_prepare_raw_baseline_bundle.py first."
        )

    print("=" * 78)
    print("EXPERIMENT 33 — AI-BASED ADAPTIVE MODULATION CONTROLLER")
    print("=" * 78)
    print(f"Experiment 31 source : {EXP31_PATH}")
    print(f"Reliability model    : {MODEL_PATH}")
    print(f"Independent channels : {args.channels}")
    print(f"Eb/N0 points         : {SNRS}")
    print(f"Target predicted PER : {args.per_target:.1%}")
    print("Controller policy    : highest-rate modulation meeting predicted PER target; else outage")

    exp = load_exp31()
    bundle = joblib.load(MODEL_PATH)
    if bundle.get("features") != FEATURES:
        raise ValueError("Experiment 32 model feature schema does not match Experiment 33.")
    if set(bundle.get("modulations", [])) != set(MODULATIONS):
        raise ValueError("Experiment 32 model modulation set does not match.")

    df = simulate_test(exp, bundle, args.channels, args.per_target)
    summary = summarize(df)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "experiment33_test_decisions_and_outcomes.csv", index=False)
    summary.to_csv(OUT / "experiment33_strategy_comparison.csv", index=False)
    save_plots(summary, df)

    report = {
        "experiment": "Experiment 33 — AI-Based Adaptive Modulation Controller",
        "test_channel_groups": args.channels,
        "snr_points_ebn0_db": SNRS,
        "per_target": args.per_target,
        "controller": "Select highest bits-per-symbol modulation whose model-predicted PER is <= target; otherwise outage. Experiment35 additive offsets are zero.",
        "model_source": str(MODEL_PATH),
        "physical_layer": "Experiment 31 LS receiver, CRC-16, Hamming(7,4), up to 3 Chase-style HARQ attempts.",
        "summary": summary.replace({np.nan: None}).to_dict(orient="records"),
        "limitations": [
            "Independent synthetic test channels; not measured over-the-air data.",
            "The Experiment35 baseline uses raw Random Forest probabilities without additive offsets; these are predictions, not formal reliability guarantees.",
            "The test uses one packet per channel/SNR/modulation, so PER estimates have sampling uncertainty.",
            "Adaptive PER is conditional on the controller choosing to transmit; outage rate must be reported alongside it.",
            "Fixed baselines always transmit; their goodput and PER are not directly interchangeable with outage-aware adaptive service.",
            "Simplified SISO Rayleigh/AWGN simulation, not 3GPP-compliant or validated 6G performance.",
        ],
    }
    (OUT / "experiment33_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nSTRATEGY COMPARISON")
    print(summary.to_string(index=False))
    print("\nSelected modulation counts:")
    print(df["selected_modulation"].value_counts().to_string())
    print("\nSaved Experiment 33 outputs to:", OUT.resolve())
    print("EXPERIMENT 33 COMPLETED")


if __name__ == "__main__":
    main()
