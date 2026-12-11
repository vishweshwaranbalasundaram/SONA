import json

import numpy as np
import pytest
from scipy.special import j0

from sona.ofdm.mobility import TimeVaryingRayleighChannel, channel_nmse
from sona.ofdm.mobility_validation import run_mobility_validation
from sona.ofdm.policy_sensitivity import load_mobility_results


def _channel(seed, normalized_doppler):
    fc, interval = 3.5e9, 1e-3
    speed = normalized_doppler * 299_792_458.0 / (fc * interval)
    return TimeVaryingRayleighChannel(
        np.random.default_rng(seed), speed, fc, interval, (0.8, 0.4, 0.2)
    )


def test_zero_doppler_is_static_and_seeded():
    a, b = _channel(14, 0), _channel(14, 0)
    np.testing.assert_array_equal(a.channel_taps, b.channel_taps)
    initial = a.channel_taps
    for _ in range(20):
        np.testing.assert_array_equal(a.advance(), initial)
    assert a.state.normalized_doppler == 0
    assert a.state.correlation == 1


def test_doppler_correlation_matches_first_lag_jakes_formula():
    values = [_channel(10, nd).correlation for nd in (0.0, .005, .02, .05, .1)]
    expected = [j0(2 * np.pi * nd) for nd in (0.0, .005, .02, .05, .1)]
    np.testing.assert_allclose(values, expected)
    assert all(values[i] > values[i + 1] for i in range(len(values) - 1))


def test_stationary_complex_tap_power_remains_normalized():
    channel = _channel(71, .04)
    powers = [np.abs(channel.channel_taps) ** 2]
    for _ in range(12000):
        channel.advance()
        powers.append(np.abs(channel.channel_taps) ** 2)
    measured = np.mean(powers, axis=0)
    expected = np.array([.8, .4, .2]) / 1.4
    np.testing.assert_allclose(measured, expected, rtol=.08, atol=.02)
    assert np.iscomplexobj(channel.channel_taps)


def test_jakes_mmse_prediction_error_variance_matches_innovation():
    channel = _channel(91, .03)
    prediction = channel.predict_next()
    actual = channel.advance()
    measured_nmse = channel_nmse(prediction, actual)
    assert measured_nmse >= 0
    assert channel.next_prediction_error_variance() == pytest.approx(1 - channel.correlation ** 2)


def test_mobility_simulation_report_and_prediction_modes(tmp_path):
    result = run_mobility_validation(
        seeds=[91, 92, 93], channels=1, steps=2,
        normalized_dopplers=[0.0, .02], snrs=[12.0],
        bootstrap_replicates=3, output_dir=tmp_path,
    )
    assert len(result["decisions"]) == 3 * 1 * 1 * 2 * 1 * 5
    assert set(result["decisions"].mobility_mode) == {
        "no_prediction", "current_csi", "persistence", "existing_predictor", "perfect_future_oracle"
    }
    assert result["decisions"].groupby("mobility_mode").prediction_deployable.first().to_dict()["perfect_future_oracle"] is False
    report = json.loads(result["paths"]["report"].read_text())
    assert "multi-lag correlation is rho^k" in report["channel_model"]
    assert "previous packet" in report["prediction_availability"]
    assert (tmp_path / "ofdm_mobility_by_snr.csv").is_file()
    assert len(load_mobility_results(tmp_path)["summary"]) == 10


def test_mobility_parameters_validated():
    with pytest.raises(ValueError):
        _channel(1, -.01)
