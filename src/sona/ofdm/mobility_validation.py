"""Independent mobility/channel-prediction study for the SONA OFDM link."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .controller import OFDMRANControllerV2
from .features import features_from_channel_estimate
from .independent_validation import load_simulator
from .mobility import SPEED_OF_LIGHT_MPS, TimeVaryingRayleighChannel
from .reliability_model import OFDMReliabilityModel

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = ROOT / "outputs" / "sona" / "mobility"
DEFAULT_SEEDS = (7601, 7602, 7603)
DEFAULT_NORMALIZED_DOPPLERS = (0.0, 0.005, 0.02, 0.05, 0.10)
DEFAULT_SNRS = (0.0, 8.0, 16.0, 20.0)
PREDICTION_MODES = ("no_prediction", "current_csi", "persistence", "existing_predictor", "perfect_future_oracle")
MODULATIONS = ("BPSK", "QPSK", "16QAM")
PAYLOAD_BITS = 256


def _observe_channel(simulator, taps, snr_db, rng):
    """Noisy pilot observation available at the current packet time."""
    grid = np.zeros(simulator.NFFT, dtype=np.complex128)
    grid[simulator.PILOT_SC] = 1.0 + 0j
    useful = np.fft.ifft(grid, norm="ortho")
    tx = np.concatenate([useful[-simulator.CP_LEN:], useful])
    convolved = np.convolve(tx, taps, mode="full")[:len(tx)]
    noise = simulator.complex_gaussian(rng, convolved.shape) * np.sqrt(10 ** (-snr_db / 10))
    received = convolved + noise
    y = np.fft.fft(received[simulator.CP_LEN:], norm="ortho")[None, :]
    response = simulator.estimate_frequency_response_ls(y, scale=1.0)[0]
    taps_estimate = np.fft.ifft(response)[:len(taps)]
    return response, taps_estimate


def _channel_mse(prediction, actual):
    error = np.asarray(prediction) - np.asarray(actual)
    mse = float(np.mean(np.abs(error) ** 2))
    power = float(np.mean(np.abs(actual) ** 2))
    return mse, mse / power if power > 0 else float("nan")


def _temporal_correlation(previous, current):
    previous = np.asarray(previous)
    current = np.asarray(current)
    denominator = np.linalg.norm(previous) * np.linalg.norm(current)
    return float(np.real(np.vdot(previous, current)) / denominator) if denominator else float("nan")


def _metrics(group):
    n = len(group)
    tx = group[group.transmitted == 1]
    count = len(tx)
    errors = int(tx.actual_packet_error.sum()) if count else 0
    successes = int(tx.actual_success.sum()) if count else 0
    uses = int(tx.channel_uses.sum()) if count else 0
    delivered = successes * PAYLOAD_BITS
    result = {
        "opportunities": n, "transmissions": count,
        "transmission_availability": count / n if n else 0.0,
        "outage_count": n - count, "outage_rate": (n - count) / n if n else 0.0,
        "packet_error_count": errors,
        "packet_error_rate": errors / count if count else float("nan"),
        "packet_success_count": successes,
        "packet_success_rate": successes / count if count else 0.0,
        "delivered_bits_per_opportunity": delivered / n if n else 0.0,
        "goodput_bits_per_channel_use": delivered / uses if uses else 0.0,
        "mean_harq_attempts": float(tx.harq_attempts.mean()) if count else 0.0,
    }
    for modulation in MODULATIONS:
        result[f"selected_{modulation}"] = int((group.selected_modulation == modulation).sum())
    result["selected_OUTAGE"] = int((group.selected_modulation == "OUTAGE").sum())
    return result


def _bootstrap_ci(group, reps, seed):
    if reps <= 0:
        return {}
    clusters = [g for _, g in group.groupby(["random_seed", "channel_id"], sort=False)]
    if len(clusters) < 2:
        return {}
    rng = np.random.default_rng(seed)
    metrics = ("packet_error_rate", "packet_success_rate", "outage_rate",
               "transmission_availability", "delivered_bits_per_opportunity",
               "goodput_bits_per_channel_use")
    values = {name: [] for name in metrics}
    for _ in range(reps):
        selection = rng.integers(0, len(clusters), len(clusters))
        sample = pd.concat([clusters[i] for i in selection], ignore_index=True)
        row = _metrics(sample)
        for name in metrics:
            if np.isfinite(row[name]):
                values[name].append(row[name])
    result = {}
    for name, observations in values.items():
        if observations:
            result[f"{name}_ci_low"], result[f"{name}_ci_high"] = np.quantile(observations, [.025, .975]).tolist()
        else:
            result[f"{name}_ci_low"] = result[f"{name}_ci_high"] = float("nan")
    return result


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    return value


def run_mobility_validation(
    seeds=DEFAULT_SEEDS,
    channels: int = 4,
    steps: int = 6,
    normalized_dopplers=DEFAULT_NORMALIZED_DOPPLERS,
    snrs=DEFAULT_SNRS,
    target_per: float = 0.10,
    carrier_frequency_hz: float = 3.5e9,
    packet_interval_s: float = 1e-3,
    bootstrap_replicates: int = 200,
    output_dir: str | Path = OUTPUT_DIR,
):
    seeds = [int(seed) for seed in seeds]
    normalized_dopplers = [float(value) for value in normalized_dopplers]
    snrs = [float(value) for value in snrs]
    if len(set(seeds)) != len(seeds) or not seeds or min(seeds) < 0:
        raise ValueError("seeds must be unique, nonnegative, and nonempty.")
    if channels < 1 or steps < 2:
        raise ValueError("channels must be positive and steps at least two.")
    if not normalized_dopplers or any(v < 0 or not np.isfinite(v) for v in normalized_dopplers):
        raise ValueError("normalized_dopplers must be finite, nonnegative, and nonempty.")
    if not snrs or not np.isfinite(snrs).all():
        raise ValueError("snrs must be finite and nonempty.")
    if carrier_frequency_hz <= 0 or packet_interval_s <= 0:
        raise ValueError("carrier frequency and packet interval must be positive.")

    simulator = load_simulator()
    reliability_model = OFDMReliabilityModel()
    controller = OFDMRANControllerV2(target_per=target_per, policy="existing_sona")
    decisions, prediction_rows, channel_rows = [], [], []
    for seed_index, seed in enumerate(seeds):
        for channel_id in range(channels):
            for doppler_index, normalized_doppler in enumerate(normalized_dopplers):
                speed = normalized_doppler * SPEED_OF_LIGHT_MPS / (carrier_frequency_hz * packet_interval_s)
                channel_rng = np.random.default_rng(seed + 900001 + channel_id * 1009 + doppler_index * 31)
                channel = TimeVaryingRayleighChannel(
                    channel_rng, speed, carrier_frequency_hz, packet_interval_s,
                    simulator.TAP_POWERS,
                )
                states = []
                for step in range(steps):
                    if step:
                        channel.advance()
                    states.append(channel.channel_taps)
                expected_corr = channel.correlation
                observed_corr = float(np.mean([
                    _temporal_correlation(states[i - 1], states[i])
                    for i in range(1, len(states))
                ]))
                channel_rows.append({
                    "random_seed": seed, "channel_id": channel_id,
                    "normalized_doppler": normalized_doppler,
                    "speed_mps": speed, "doppler_hz": channel.doppler_hz,
                    "theoretical_one_step_correlation": expected_corr,
                    "observed_temporal_correlation": observed_corr,
                    "mean_channel_power": float(np.mean([np.sum(np.abs(s) ** 2) for s in states])),
                })

                # Observations are generated only from the current/past channel state.
                for snr_index, snr_db in enumerate(snrs):
                    estimates = []
                    for step, actual_taps in enumerate(states):
                        rng = np.random.default_rng(seed + 1_000_003 + channel_id * 10007 + doppler_index * 1009 + snr_index * 101 + step * 7)
                        _, estimate = _observe_channel(simulator, actual_taps, snr_db, rng)
                        estimates.append(estimate)

                    payload_rng = np.random.default_rng(seed + 2_000_003 + channel_id * 10007 + doppler_index * 1009 + snr_index * 101)
                    for step in range(1, steps):
                        actual_taps = states[step]
                        current_estimate = estimates[step]
                        previous_estimate = estimates[step - 1]
                        predictions = {
                            "no_prediction": np.zeros_like(actual_taps),
                            "current_csi": current_estimate,
                            "persistence": previous_estimate,
                            "existing_predictor": channel.correlation * previous_estimate,
                            "perfect_future_oracle": actual_taps,
                        }
                        payload = payload_rng.integers(0, 2, simulator.PAYLOAD_BITS, dtype=np.uint8)
                        outcomes = {}
                        for modulation_index, modulation in enumerate(MODULATIONS):
                            packet_rng = np.random.default_rng(
                                seed + 3_000_001 + channel_id * 10007 + doppler_index * 1009
                                + snr_index * 101 + step * 17 + modulation_index * 3
                            )
                            outcomes[modulation] = simulator.simulate_packet(
                                payload=payload, channel_taps=actual_taps,
                                snr_db=snr_db, modulation=modulation,
                                csi_mode="LS", rng=packet_rng,
                            )
                        for mode, predicted_taps in predictions.items():
                            mse, nmse = _channel_mse(predicted_taps, actual_taps)
                            prediction_rows.append({
                                "random_seed": seed, "channel_id": channel_id,
                                "step": step, "normalized_doppler": normalized_doppler,
                                "snr_ebn0_db": snr_db, "prediction_mode": mode,
                                "channel_mse": mse, "channel_nmse": nmse,
                            })
                            response = np.fft.fft(predicted_taps, n=simulator.NFFT)
                            features = features_from_channel_estimate(simulator, response, snr_db)
                            predicted_per = reliability_model.predict_per(features)
                            decision = controller.decide(predicted_per)
                            selected = decision["selected_modulation"]
                            outcome = outcomes.get(selected) if selected else None
                            decisions.append({
                                "random_seed": seed, "channel_id": channel_id,
                                "step": step, "snr_ebn0_db": snr_db,
                                "normalized_doppler": normalized_doppler,
                                "speed_mps": speed, "mobility_mode": mode,
                                "prediction_deployable": mode != "perfect_future_oracle",
                                "target_per": target_per,
                                **features,
                                **{f"predicted_per_{m}": predicted_per[m] for m in MODULATIONS},
                                "selected_modulation": selected or "OUTAGE",
                                "selected_predicted_per": predicted_per[selected] if selected else np.nan,
                                "decision_reason": decision["decision_reason"],
                                "outage_reason": decision["outage_reason"],
                                "actual_packet_error": int(outcome["packet_error"]) if outcome else np.nan,
                                "actual_success": int(outcome["success"]) if outcome else np.nan,
                                "actual_bit_errors": int(outcome["bit_errors"]) if outcome else np.nan,
                                "harq_attempts": int(outcome["attempts"]) if outcome else 0,
                                "channel_uses": int(outcome["channel_uses"]) if outcome else 0,
                                "transmitted": int(outcome is not None),
                            })
        print(f"Completed mobility seed {seed_index + 1}/{len(seeds)} ({seed})")

    decision_df = pd.DataFrame(decisions)
    prediction_df = pd.DataFrame(prediction_rows)
    channel_df = pd.DataFrame(channel_rows)

    summary_rows, snr_rows, seed_rows = [], [], []
    for (mode, doppler), group in decision_df.groupby(["mobility_mode", "normalized_doppler"], sort=True):
        summary_rows.append({"mobility_mode": mode, "normalized_doppler": doppler,
                             **_metrics(group), **_bootstrap_ci(group, bootstrap_replicates, 3301)})
    summary = pd.DataFrame(summary_rows)
    for (mode, doppler, snr), group in decision_df.groupby(["mobility_mode", "normalized_doppler", "snr_ebn0_db"], sort=True):
        snr_rows.append({"mobility_mode": mode, "normalized_doppler": doppler,
                         "snr_ebn0_db": snr, **_metrics(group),
                         **_bootstrap_ci(group, bootstrap_replicates, 4409 + int(snr * 10))})
    by_snr = pd.DataFrame(snr_rows)
    for (mode, doppler, seed), group in decision_df.groupby(["mobility_mode", "normalized_doppler", "random_seed"], sort=True):
        seed_rows.append({"mobility_mode": mode, "normalized_doppler": doppler,
                          "random_seed": seed, **_metrics(group)})
    by_seed = pd.DataFrame(seed_rows)

    prediction_summary = prediction_df.groupby(
        ["prediction_mode", "normalized_doppler", "snr_ebn0_db"], as_index=False
    ).agg(samples=("channel_nmse", "size"), channel_mse=("channel_mse", "mean"),
          channel_nmse=("channel_nmse", "mean"))
    prediction_ci = []
    for (mode, doppler, snr), group in prediction_df.groupby(["prediction_mode", "normalized_doppler", "snr_ebn0_db"], sort=True):
        clusters = [g for _, g in group.groupby(["random_seed", "channel_id"], sort=False)]
        rng = np.random.default_rng(5101 + int(round(doppler * 10000)) + int(snr * 10))
        mse_vals, nmse_vals = [], []
        for _ in range(bootstrap_replicates):
            if len(clusters) < 2:
                break
            selected = rng.integers(0, len(clusters), len(clusters))
            sample = pd.concat([clusters[i] for i in selected], ignore_index=True)
            mse_vals.append(sample.channel_mse.mean())
            nmse_vals.append(sample.channel_nmse.mean())
        prediction_ci.append({
            "prediction_mode": mode, "normalized_doppler": doppler, "snr_ebn0_db": snr,
            "channel_nmse_ci_low": float(np.quantile(nmse_vals, .025)) if nmse_vals else np.nan,
            "channel_nmse_ci_high": float(np.quantile(nmse_vals, .975)) if nmse_vals else np.nan,
            "channel_mse_ci_low": float(np.quantile(mse_vals, .025)) if mse_vals else np.nan,
            "channel_mse_ci_high": float(np.quantile(mse_vals, .975)) if mse_vals else np.nan,
        })
    prediction_summary = prediction_summary.merge(pd.DataFrame(prediction_ci), on=["prediction_mode", "normalized_doppler", "snr_ebn0_db"])

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "decisions": output / "ofdm_mobility_decisions.csv",
        "summary": output / "ofdm_mobility_summary.csv",
        "by_snr": output / "ofdm_mobility_by_snr.csv",
        "by_seed": output / "ofdm_mobility_by_seed.csv",
        "prediction_metrics": output / "ofdm_channel_prediction_metrics.csv",
        "channel_statistics": output / "ofdm_mobility_channel_statistics.csv",
    }
    decision_df.to_csv(paths["decisions"], index=False)
    summary.to_csv(paths["summary"], index=False)
    by_snr.to_csv(paths["by_snr"], index=False)
    by_seed.to_csv(paths["by_seed"], index=False)
    prediction_summary.to_csv(paths["prediction_metrics"], index=False)
    channel_df.to_csv(paths["channel_statistics"], index=False)
    report = {
        "analysis": "Independent mobility and channel prediction validation",
        "seeds": seeds, "channel_realizations_per_seed": channels, "steps_per_realization": steps,
        "normalized_dopplers_fD_times_packet_interval": normalized_dopplers,
        "snr_points_ebn0_db": snrs, "target_per": target_per,
        "carrier_frequency_hz": carrier_frequency_hz,
        "packet_interval_s": packet_interval_s,
        "speed_mapping": "speed = normalized_doppler * c / (carrier_frequency * packet_interval)",
        "channel_model": "Complex circular-Gaussian taps with normalized powers [0.8, 0.4, 0.2]. One-step Gauss-Markov coefficient rho=J0(2*pi*fD*dt), innovation scale sqrt(1-|rho|^2). This matches Jakes only at one lag; multi-lag correlation is rho^k and is not a full Jakes fading simulator.",
        "prediction_availability": "Forecast methods use only a noisy LS pilot estimate from the previous packet. current_csi uses the current packet pilot reactively. perfect_future_oracle uses the actual target channel and is a non-deployable zero-error channel-estimation reference.",
        "modes": {
            "no_prediction": "zero-mean Rayleigh prior with no channel-specific information",
            "current_csi": "current packet pilot LS estimate, a reactive baseline",
            "persistence": "previous packet pilot estimate held constant for one step",
            "existing_predictor": "rho times the previous noisy pilot estimate (plug-in use of the process conditional mean; not the MMSE estimator of a noisy observation)",
            "perfect_future_oracle": "true target-time channel used as a zero channel-prediction-error upper-bound reference, not a deployable controller",
        },
        "paired_conditions": "All prediction modes use the same actual channel path, payload, and stored fixed-modulation packet outcomes for each target packet/SNR. Forecast mode changes only the feature vector used for the controller decision.",
        "per_definition": "Experiment 35 packet error is measured after up to three HARQ attempts; actual HARQ attempts/channel uses are measured from the Experiment 31 backend.",
        "confidence_intervals": f"Percentile 95% bootstrap with {bootstrap_replicates} resamples of seed/channel clusters, retaining all packet times and SNR rows in each cluster.",
        "oracle_warning": "perfect_future_oracle is not deployable and must not be compared as a realizable controller or interpreted as a guaranteed PER upper bound.",
        "limitations": ["First-order temporal correlation is an approximation.", "Packet fading is block-constant during each Experiment 31 packet and all its HARQ rounds.", "The predictor uses channel taps estimated from noisy pilot observations; the model receives forecast-derived features, not true future CSI except in the labeled oracle reference.", "Experiment 35 was trained on static/quasi-static SISO OFDM data; mobility covariate shift is not separately trained or calibrated."],
        "files": {name: str(path) for name, path in paths.items()},
    }
    report_path = output / "ofdm_mobility_report.json"
    report_path.write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False), encoding="utf-8")
    paths["report"] = report_path
    return {"decisions": decision_df, "summary": summary, "by_snr": by_snr,
            "by_seed": by_seed, "prediction_metrics": prediction_summary,
            "channel_statistics": channel_df, "paths": paths}


def main():
    parser = argparse.ArgumentParser(description="Independent SONA OFDM mobility/prediction evaluation.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--normalized-dopplers", type=float, nargs="+", default=list(DEFAULT_NORMALIZED_DOPPLERS))
    parser.add_argument("--snrs", type=float, nargs="+", default=list(DEFAULT_SNRS))
    parser.add_argument("--target-per", type=float, default=.10)
    parser.add_argument("--bootstrap-replicates", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    result = run_mobility_validation(
        seeds=args.seeds, channels=args.channels, steps=args.steps,
        normalized_dopplers=args.normalized_dopplers, snrs=args.snrs,
        target_per=args.target_per, bootstrap_replicates=args.bootstrap_replicates,
        output_dir=args.output_dir,
    )
    print("Saved mobility validation:", result["paths"]["report"])
    print(result["prediction_metrics"].to_string(index=False))
    print(result["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
