import numpy as np
import pandas as pd
import pytest

from sona.ofdm.controller import OFDMRANControllerV2
from sona.ofdm.controller_benchmark import _summarize


P = {"BPSK": 0.01, "QPSK": 0.05, "16QAM": 0.09}


def test_existing_policy_matches_legacy_highest_eligible():
    result = OFDMRANControllerV2(target_per=.1, policy="existing_sona").decide(P)
    assert result["selected_modulation"] == "16QAM"
    assert result["selected_policy"] == "existing_sona"


def test_reliability_first_prefers_lowest_per_and_tie_breaks_by_rate():
    result = OFDMRANControllerV2(target_per=.1, policy="reliability_first").decide(P)
    assert result["selected_modulation"] == "BPSK"
    tied = {"BPSK": .05, "QPSK": .05, "16QAM": .2}
    assert OFDMRANControllerV2(target_per=.1, policy="reliability_first").decide(tied)["selected_modulation"] == "QPSK"


def test_throughput_aware_selects_maximum_expected_efficiency():
    predictions = {"BPSK": .05, "QPSK": .01, "16QAM": .49}
    result = OFDMRANControllerV2(target_per=.5, policy="throughput_aware").decide(predictions)
    assert result["selected_modulation"] == "16QAM"
    assert result["predicted_utility_spectral_efficiency"] == pytest.approx(4 * .51)
    assert "not measured goodput" in result["decision_reason"]


def test_risk_aware_tradeoff_changes_with_failure_cost():
    predictions = {"BPSK": .02, "QPSK": .05, "16QAM": .09}
    high_throughput = OFDMRANControllerV2(target_per=.1, policy="risk_aware", failure_cost_efficiency=4).decide(predictions)
    high_reliability = OFDMRANControllerV2(target_per=.1, policy="risk_aware", failure_cost_efficiency=60).decide(predictions)
    assert high_throughput["selected_modulation"] == "16QAM"
    assert high_reliability["selected_modulation"] == "BPSK"
    assert "failure cost" in high_reliability["decision_reason"]


def test_per_constraint_and_outage_explanation():
    result = OFDMRANControllerV2(target_per=.05, policy="throughput_aware").decide(P)
    assert result["selected_modulation"] == "QPSK"
    outage = OFDMRANControllerV2(target_per=.005).decide(P)
    assert outage["outage"] and outage["selected_modulation"] is None
    assert "No modulation" in outage["outage_reason"]


@pytest.mark.parametrize("predictions", [None, {"BPSK": 0.1}, {"BPSK": 0, "QPSK": 0, "16QAM": np.nan}, {"BPSK": 0, "QPSK": 0, "16QAM": 1.1}])
def test_invalid_predictions_rejected(predictions):
    with pytest.raises((ValueError, TypeError)):
        OFDMRANControllerV2().decide(predictions)


def test_invalid_risk_parameters_rejected():
    with pytest.raises(ValueError):
        OFDMRANControllerV2(throughput_weight=0, reliability_weight=0)
    with pytest.raises(ValueError):
        OFDMRANControllerV2(failure_cost_efficiency=-1)


def test_metrics_include_realized_harq_cost_and_goodput():
    frame = pd.DataFrame([
        {"transmitted": 1, "actual_packet_error": 0, "actual_success": 1,
         "channel_uses": 200, "harq_attempts": 2, "selected_modulation": "QPSK"},
        {"transmitted": 1, "actual_packet_error": 1, "actual_success": 0,
         "channel_uses": 300, "harq_attempts": 3, "selected_modulation": "BPSK"},
        {"transmitted": 0, "actual_packet_error": 0, "actual_success": 0,
         "channel_uses": 0, "harq_attempts": 0, "selected_modulation": "OUTAGE"},
    ])
    result = _summarize(frame)
    assert result["packet_error_rate"] == .5
    assert result["outage_rate"] == pytest.approx(1 / 3)
    assert result["delivered_bits_per_opportunity"] == pytest.approx(256 / 3)
    assert result["goodput_bits_per_channel_use"] == pytest.approx(256 / 500)
    assert result["mean_harq_attempts"] == 2.5
    assert result["mean_extra_harq_rounds"] == 1.5


def test_pipeline_end_to_end_explainable_and_reproducible():
    from sona.ofdm.pipeline import OFDMIntelligencePipeline

    first = OFDMIntelligencePipeline(seed=701, target_per=.5, controller_policy="risk_aware")
    second = OFDMIntelligencePipeline(seed=701, target_per=.5, controller_policy="risk_aware")
    a = first.run_one(12.0)
    b = second.run_one(12.0)
    assert a["features"] == b["features"]
    assert a["selected_modulation"] == b["selected_modulation"]
    np.testing.assert_allclose(
        list(a["predicted_per"].values()), list(b["predicted_per"].values()), rtol=0, atol=1e-12
    )
    assert a["selected_policy"] == "risk_aware"
    assert a["selected_modulation"] == b["selected_modulation"]
    assert a["reliability_constraint"] == "predicted_per <= 0.5"
    if a["transmitted"]:
        assert a["harq_attempts"] == b["harq_attempts"]
        assert a["actual_packet_error"] == b["actual_packet_error"]
        assert a["channel_uses"] > 0
    else:
        assert a["outage_reason"]


def test_time_varying_channel_prediction_and_mobility_pipeline():
    from sona.ofdm.mobility import TimeVaryingRayleighChannel
    from sona.ofdm.pipeline import OFDMIntelligencePipeline

    slow_a = TimeVaryingRayleighChannel(np.random.default_rng(33), 0, 3.5e9, 1e-3)
    slow_b = TimeVaryingRayleighChannel(np.random.default_rng(33), 0, 3.5e9, 1e-3)
    np.testing.assert_array_equal(slow_a.channel_taps, slow_b.channel_taps)
    initial = slow_a.channel_taps
    np.testing.assert_array_equal(slow_a.advance(), initial)
    assert slow_a.state.doppler_hz == 0
    assert slow_a.next_prediction_error_variance() == 0

    first = OFDMIntelligencePipeline(seed=909, target_per=.5, mobility_speed_mps=30.0)
    second = OFDMIntelligencePipeline(seed=909, target_per=.5, mobility_speed_mps=30.0)
    first_0, second_0 = first.run_one(12), second.run_one(12)
    first_1, second_1 = first.run_one(12), second.run_one(12)
    assert first_0["mobility"]["packet_index"] == 0
    assert first_1["mobility"]["packet_index"] == 1
    assert first_0["mobility"]["doppler_hz"] > 0
    assert first_1["mobility"]["previous_one_step_prediction_nmse_actual"] is not None
    assert first_1["mobility"]["previous_one_step_prediction_nmse_actual"] >= 0
    assert first_0["features"] == second_0["features"]
    assert first_1["features"] == second_1["features"]
    assert first_0["features"] != first_1["features"]


def test_paired_benchmark_reproducibility_and_report_loading(tmp_path):
    from sona.ofdm.controller_benchmark import run_controller_benchmark
    from sona.ofdm.policy_sensitivity import load_controller_v2_results

    config = {"seeds": [801, 802, 803], "channels": 1, "snrs": [12.0],
              "target_per": .5, "bootstrap_replicates": 5}
    first = run_controller_benchmark(**config, output_dir=tmp_path / "one")
    second = run_controller_benchmark(**config, output_dir=tmp_path / "two")
    pd.testing.assert_frame_equal(first["decisions"], second["decisions"])
    loaded = load_controller_v2_results(tmp_path / "one")
    assert len(loaded["decisions"]) == 3 * 1 * 1 * 7
    assert set(loaded["decisions"].policy) == {
        "existing_sona", "reliability_first", "throughput_aware", "risk_aware",
        "fixed_BPSK", "fixed_QPSK", "fixed_16QAM",
    }
    assert {"pilot_mean_gain_db", "decision_reason", "actual_packet_error", "harq_attempts"} <= set(loaded["decisions"])
    assert loaded["report"]["per_definition"].startswith("Experiment 35 predicts packet error after up to three")
