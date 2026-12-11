import pandas as pd
import pytest

from sona.ofdm.policy_sensitivity import load_ofdm_policy_results


def test_load_ofdm_policy_results(tmp_path):
    required = {
        "ofdm_policy_summary.csv": {"strategy": ["AI adaptive"]},
        "ofdm_policy_by_snr.csv": {"snr_ebn0_db": [0.0]},
        "ofdm_threshold_sensitivity_summary.csv": {"policy_threshold": [0.10]},
        "ofdm_threshold_sensitivity_by_snr.csv": {"snr_ebn0_db": [0.0]},
        "ofdm_threshold_sensitivity_decisions.csv": {"channel_id": [0]},
    }

    for filename, columns in required.items():
        pd.DataFrame(columns).to_csv(tmp_path / filename, index=False)

    results = load_ofdm_policy_results(tmp_path)

    assert set(results) == {
        "policy_summary",
        "policy_by_snr",
        "threshold_summary",
        "threshold_by_snr",
        "threshold_decisions",
    }
    assert results["policy_summary"]["strategy"].tolist() == ["AI adaptive"]


def test_load_ofdm_policy_results_reports_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing OFDM policy result"):
        load_ofdm_policy_results(tmp_path)
