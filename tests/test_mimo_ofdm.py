import numpy as np
import pytest

from sona.mimo.ofdm import (
    MIMOOFDMConfig,
    channel_frequency_response,
    generate_mimo_channel,
    qpsk_demodulate,
    qpsk_modulate,
    simulate_mimo_packet,
    simulate_siso_packet,
)


def test_mimo_channel_and_frequency_response_dimensions():
    config = MIMOOFDMConfig(nfft=16, cyclic_prefix=2, n_data_symbols=2)
    taps = generate_mimo_channel(np.random.default_rng(4), config)
    assert taps.shape == (3, 2, 2)
    assert np.iscomplexobj(taps)
    assert channel_frequency_response(taps, config.nfft).shape == (16, 2, 2)


def test_qpsk_round_trip():
    bits = np.random.default_rng(5).integers(0, 2, (2, 8, 2, 2), dtype=np.uint8)
    assert np.array_equal(qpsk_demodulate(qpsk_modulate(bits)), bits)


def test_pilot_ls_and_both_sionna_detectors_run_reproducibly():
    config = MIMOOFDMConfig(nfft=16, cyclic_prefix=2, n_data_symbols=2)
    taps = generate_mimo_channel(np.random.default_rng(6), config)
    payload = np.random.default_rng(7).integers(0, 2, (2, 16, 2, 2), dtype=np.uint8)
    first = simulate_mimo_packet(taps, 20, np.random.default_rng(8), config, payload)
    second = simulate_mimo_packet(taps, 20, np.random.default_rng(8), config, payload)
    assert set(first) == {"ZF", "MMSE"}
    for method in first:
        for metric in ("bit_errors", "ber", "packet_error", "channel_mse", "channel_nmse", "goodput_bits_per_channel_use"):
            assert first[method][metric] == pytest.approx(second[method][metric])
        assert 0 <= first[method]["ber"] <= 1
        assert first[method]["channel_uses"] > 0


def test_siso_uses_same_first_spatial_path_and_stream():
    config = MIMOOFDMConfig(nfft=16, cyclic_prefix=2, n_data_symbols=2)
    taps = generate_mimo_channel(np.random.default_rng(9), config)
    payload = np.random.default_rng(10).integers(0, 2, (2, 16, 2, 2), dtype=np.uint8)
    result = simulate_siso_packet(taps, 20, np.random.default_rng(11), config, payload)
    assert result["payload_bits"] == 2 * 16 * 2
    assert result["channel_uses"] == 3 * (16 + 2)


def test_mimo_config_checks_cp_and_spatial_dimensions():
    with pytest.raises(ValueError):
        MIMOOFDMConfig(nfft=16, cyclic_prefix=1).validate()
    with pytest.raises(ValueError):
        MIMOOFDMConfig(nfft=16, cyclic_prefix=2, n_tx=2, n_rx=1).validate()


def test_mimo_evaluation_reports_and_dashboard_loader(tmp_path):
    from sona.mimo.evaluation import run_mimo_evaluation
    from sona.ofdm.policy_sensitivity import load_mimo_results

    result = run_mimo_evaluation(
        seeds=[21, 22, 23], channels=1, snrs=[12.0],
        n_data_symbols=2, bootstrap_replicates=3, output_dir=tmp_path,
    )
    loaded = load_mimo_results(tmp_path)
    assert len(result["packets"]) == 9
    assert set(loaded["packets"].method) == {"SISO_MMSE", "MIMO_2x2_ZF", "MIMO_2x2_MMSE"}
    assert loaded["report"]["sionna_version"] == "2.2.1"
    assert {"ber", "packet_error_rate", "channel_nmse", "goodput_bits_per_channel_use"} <= set(loaded["summary"])
