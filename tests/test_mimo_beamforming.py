import numpy as np
import pytest

from sona.mimo.beamforming import simulate_svd_beamforming_packet
from sona.mimo.ofdm import MIMOOFDMConfig, generate_mimo_channel


def test_pilot_estimated_svd_beamforming_is_reproducible_and_streams_one_payload():
    config = MIMOOFDMConfig(nfft=16, cyclic_prefix=2, n_data_symbols=2)
    taps = generate_mimo_channel(np.random.default_rng(31), config)
    payload = np.random.default_rng(32).integers(0, 2, (2, 16, 2), dtype=np.uint8)
    first = simulate_svd_beamforming_packet(taps, 18., np.random.default_rng(33), config, payload)
    second = simulate_svd_beamforming_packet(taps, 18., np.random.default_rng(33), config, payload)
    for key in ("bit_errors", "ber", "packet_error", "channel_mse", "channel_nmse",
                "goodput_bits_per_channel_use", "delivered_bits", "channel_uses"):
        assert first[key] == pytest.approx(second[key])
    assert first["payload_bits"] == 2 * 16 * 2
    assert first["pilot_ofdm_symbols"] == 2
    assert first["transmitted_spatial_streams"] == 1
    assert first["channel_uses"] == (2 + 2) * (16 + 2)


def test_svd_beamforming_rejects_malformed_taps_and_non_mimo_configs():
    config = MIMOOFDMConfig(nfft=16, cyclic_prefix=2, n_data_symbols=1)
    taps = generate_mimo_channel(np.random.default_rng(34), config)
    with pytest.raises(ValueError, match="taps shape"):
        simulate_svd_beamforming_packet(taps[:2], 10., np.random.default_rng(35), config)
    siso = MIMOOFDMConfig(nfft=16, cyclic_prefix=2, n_data_symbols=1, n_tx=1, n_rx=1)
    with pytest.raises(ValueError, match="at least a 2x2"):
        simulate_svd_beamforming_packet(np.ones((3, 1, 1)), 10., np.random.default_rng(35), siso)


def test_beamforming_evaluation_writes_paired_seed_and_snr_reports(tmp_path):
    from sona.mimo.beamforming_evaluation import run_beamforming_evaluation
    from sona.ofdm.policy_sensitivity import load_beamforming_results

    result = run_beamforming_evaluation(
        seeds=[41, 42], channels=1, snrs=[8., 16.], n_data_symbols=1,
        bootstrap_replicates=5, output_dir=tmp_path,
    )
    loaded = load_beamforming_results(tmp_path)
    assert len(result["packets"]) == 2 * 1 * 2 * 4
    assert set(loaded["packets"].method) == {
        "SISO_MMSE", "MIMO_2x2_ZF", "MIMO_2x2_MMSE", "SVD_BEAMFORMING"
    }
    assert len(loaded["summary"]) == 4
    assert len(loaded["by_snr"]) == 8
    assert len(loaded["by_seed"]) == 8
    assert "pilot CSI" in loaded["report"]["beamforming"]
    assert "packet_error_rate_ci_low" in loaded["summary"]
    assert all(path.exists() for path in result["paths"].values())
