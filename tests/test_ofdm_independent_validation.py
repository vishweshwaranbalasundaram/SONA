import pandas as pd

from sona.ofdm.independent_validation import (
    select_modulation,
    summarize_policy_decisions,
    wilson_interval,
)


def test_select_modulation_prefers_highest_rate_eligible():
    predictions = {"BPSK": 0.01, "QPSK": 0.08, "16QAM": 0.12}
    assert select_modulation(predictions, 0.10) == "QPSK"
    assert select_modulation(predictions, 0.05) == "BPSK"
    assert select_modulation({"BPSK": 0.5, "QPSK": 0.4, "16QAM": 0.3}, 0.2) is None


def test_policy_metrics_and_outage():
    frame = pd.DataFrame([
        {"random_seed": 1, "policy_threshold": 0.1, "channel_id": 0,
         "outage": 0, "success": 1, "actual_packet_error": 0,
         "attempts": 1, "channel_uses": 216},
        {"random_seed": 1, "policy_threshold": 0.1, "channel_id": 1,
         "outage": 1, "success": 0, "actual_packet_error": 0,
         "attempts": 0, "channel_uses": 0},
    ])
    summary = summarize_policy_decisions(frame, payload_bits=256).iloc[0]
    assert summary["transmission_rate"] == 0.5
    assert summary["outage_rate"] == 0.5
    assert summary["packet_error_rate"] == 0.0
    assert summary["delivered_bits"] == 256
    assert summary["delivered_bits_per_opportunity"] == 128
    assert summary["goodput_bits_per_channel_use"] == 256 / 216
    assert 0 <= summary["success_ci_low"] <= summary["success_ci_high"] <= 1


def test_wilson_interval_bounds():
    low, high = wilson_interval(0, 10)
    assert 0.0 <= low <= high <= 1.0
    assert low == 0.0


def test_independent_validation_is_reproducible(tmp_path):
    from sona.ofdm.independent_validation import run_validation

    first = tmp_path / "first"
    second = tmp_path / "second"

    decisions_first, _, _, _, _ = run_validation(
        seeds=[9911],
        channels=2,
        snrs=[8.0, 12.0],
        thresholds=[0.10, 0.30],
        output_dir=first,
    )
    decisions_second, _, _, _, _ = run_validation(
        seeds=[9911],
        channels=2,
        snrs=[8.0, 12.0],
        thresholds=[0.10, 0.30],
        output_dir=second,
    )

    pd.testing.assert_frame_equal(decisions_first, decisions_second)
    assert len(decisions_first) == 2 * 2 * 2
    assert set(decisions_first["policy_threshold"]) == {0.10, 0.30}
    assert {"selected_modulation", "actual_packet_error", "success", "attempts"} <= set(decisions_first)
    assert (first / "ofdm_independent_validation_report.json").is_file()
    assert (first / "ofdm_independent_validation_by_threshold.csv").is_file()
    assert (first / "ofdm_independent_validation_fixed_by_snr.csv").is_file()


def test_duplicate_seeds_rejected(tmp_path):
    import pytest
    from sona.ofdm.independent_validation import run_validation

    with pytest.raises(ValueError, match="unique"):
        run_validation(seeds=[7, 7], channels=1, snrs=[8.0], output_dir=tmp_path)
