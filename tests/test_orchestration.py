import hashlib
import json

import pandas as pd
import pytest

from sona.orchestration import SONARunConfig, run_sona


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_all_published_mode_configs_load_and_validate():
    from pathlib import Path

    config_root = Path(__file__).resolve().parents[1] / "configs"
    expected = {
        "siso_baseline.json": "siso",
        "ofdm_ai_control.json": "ofdm",
        "mobility_validation.json": "mobility",
        "mimo_beamforming.json": "mimo_beamforming",
        "multiuser_ofdma.json": "multiuser_ofdma",
    }
    for filename, mode in expected.items():
        config = SONARunConfig.from_json(config_root / filename)
        assert config.mode == mode


def test_siso_end_to_end_serialization_reproducibility_and_model_protection(tmp_path):
    from sona.system import DEFAULT_ARTIFACT

    before = _sha(DEFAULT_ARTIFACT)
    config = SONARunConfig(mode="siso", seed=101, snr_db=12., payload_bits=128, num_packets=3)
    first = run_sona(config, tmp_path)
    second = run_sona(config, tmp_path)
    assert first["status"] == second["status"] == "complete"
    assert len(pd.read_csv(first["output_locations"]["packets"])) == 3
    assert json.loads(open(first["output_locations"]["summary"], encoding="utf-8").read())["scheduled_packet_opportunities"] == 3
    assert first["outcomes"] == second["outcomes"]
    assert first["protected_inputs"][0]["sha256_before"] == first["protected_inputs"][0]["sha256_after"] == before
    assert _sha(DEFAULT_ARTIFACT) == before


def test_ofdm_end_to_end_records_predictions_decisions_harq_and_protected_inputs(tmp_path):
    from sona.ofdm.reliability_model import DEFAULT_MODEL_PATH as EXP35_MODEL
    from sona.orchestration import PROJECT_ROOT

    exp31 = PROJECT_ROOT / "experiments" / "experiment31_multimodulation_ofdm_benchmark.py"
    model_before, exp31_before = _sha(EXP35_MODEL), _sha(exp31)
    config = SONARunConfig(mode="ofdm", seed=202, snr_db=16., num_packets=3,
                           target_per=.2, controller_policy="reliability_first")
    first = run_sona(config, tmp_path)
    second = run_sona(config, tmp_path)
    packets = pd.read_csv(first["output_locations"]["packets"])
    assert len(packets) == 3
    assert {"features", "predicted_per", "decision", "actual_packet_error", "harq_attempts"} <= set(packets)
    assert first["outcomes"] == second["outcomes"]
    assert first["controller_or_scheduler"].startswith("Configured OFDM")
    assert _sha(EXP35_MODEL) == model_before
    assert _sha(exp31) == exp31_before
    assert all(row["sha256_before"] == row["sha256_after"] for row in first["protected_inputs"])


def test_mobility_validation_end_to_end_keeps_summary_tables_separate(tmp_path):
    config = SONARunConfig(
        mode="mobility", seed=301, seeds=(301, 302), channels=1, steps=2,
        normalized_dopplers=(0.0,), snrs=(8.0,), bootstrap_replicates=0,
    )
    result = run_sona(config, tmp_path)
    assert result["status"] == "complete"
    assert "report" in result["output_locations"]
    assert len(result["outcomes"]["overall"]) > 0
    assert (tmp_path / result["run_id"] / "mobility" / "ofdm_mobility_decisions.csv").is_file()


def test_mimo_and_beamforming_end_to_end_are_reported_as_separate_backends(tmp_path):
    config = SONARunConfig(
        mode="mimo_beamforming", seed=401, seeds=(401, 402), channels=1,
        snrs=(16.0,), n_data_symbols=1, bootstrap_replicates=0,
    )
    result = run_sona(config, tmp_path)
    assert result["status"] == "complete"
    assert len(result["outcomes"]["mimo_2x2"]) == 3
    assert len(result["outcomes"]["svd_beamforming"]) == 4
    assert result["output_locations"]["mimo_2x2_report"] != result["output_locations"]["svd_beamforming_report"]
    assert "SVD beamformer" in result["backend"]


def test_multiuser_end_to_end_records_scheduler_decisions_and_packet_outcomes(tmp_path):
    config = SONARunConfig(
        mode="multiuser_ofdma", seed=501, seeds=(501, 502), slots=2, users=2,
        nfft=16, n_data_symbols=1, snrs=(8.0,), bootstrap_replicates=0,
    )
    result = run_sona(config, tmp_path)
    decision_path = result["output_locations"]["decisions"]
    packet_path = result["output_locations"]["packets"]
    decisions, packets = pd.read_csv(decision_path), pd.read_csv(packet_path)
    assert result["status"] == "complete"
    assert len(decisions) == 2 * 2 * 16 * 3
    assert len(packets) == 2 * 2 * 2 * 3
    assert {"candidate_estimated_snr_json", "candidate_utility_json", "selected_user"} <= set(decisions)
    assert {"packet_error", "outage", "delivered_bits", "user_id"} <= set(packets)


def test_invalid_mode_config_and_missing_model_artifact_fail_clearly(tmp_path):
    with pytest.raises(ValueError, match="mode must be one of"):
        SONARunConfig.from_mapping({"mode": "unknown"})
    with pytest.raises(ValueError, match="Unknown configuration field"):
        SONARunConfig.from_mapping({"mode": "siso", "snr": 12.})
    with pytest.raises(ValueError, match=r"outside \[-2,26\]"):
        SONARunConfig.from_mapping({"mode": "siso", "snr_db": 40.})
    with pytest.raises(ValueError, match="one snr_db and seed"):
        SONARunConfig.from_mapping({"mode": "siso", "seeds": [1, 2]})
    with pytest.raises(ValueError, match="must be integers"):
        SONARunConfig.from_mapping({"mode": "multiuser_ofdma", "channels": 1.5})
    with pytest.raises(ValueError, match="SNR values must be finite"):
        SONARunConfig.from_mapping({"mode": "mobility", "snrs": ["not-a-number"]})
    missing = tmp_path / "absent.joblib"
    config = SONARunConfig(mode="siso", model_artifact_path=str(missing))
    with pytest.raises(FileNotFoundError, match="Required model artifact"):
        run_sona(config, tmp_path / "runs")


def test_cli_config_and_help_are_executable():
    from sona.cli import main

    with pytest.raises(SystemExit) as help_result:
        main(["--help"])
    assert help_result.value.code == 0
