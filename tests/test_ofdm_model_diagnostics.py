import json

import numpy as np
import pandas as pd
import pytest

from sona.ofdm.model_diagnostics import (
    MODULATIONS,
    calculate_metrics,
    extract_evaluation_dataset,
    run_diagnostics,
    seed_held_out_calibration,
    validate_probabilities,
)
from sona.ofdm.policy_sensitivity import load_ofdm_model_diagnostics


def _opportunities():
    rows = []
    for seed in (11, 12, 13):
        for channel in range(8):
            for snr in (0.0, 10.0, 20.0):
                index = channel + seed + int(snr)
                row = {"random_seed": seed, "channel_id": channel, "snr_ebn0_db": snr}
                for mod_index, modulation in enumerate(MODULATIONS):
                    label = int((index + mod_index) % 3 == 0)
                    row[f"actual_packet_error_{modulation}"] = label
                    row[f"predicted_per_{modulation}"] = float(np.clip(0.12 + 0.72 * label + 0.01 * (channel % 4), 0, 1))
                rows.append(row)
    return pd.DataFrame(rows)


def test_extraction_uses_one_opportunity_not_threshold_decision_rows():
    opportunities = _opportunities()
    decisions = pd.DataFrame({"random_seed": [11] * (len(opportunities) * 5),
                              "policy_threshold": np.tile([.05, .1, .15, .2, .3], len(opportunities))})
    extracted = extract_evaluation_dataset(opportunities)
    assert len(decisions) == len(opportunities) * 5
    assert len(extracted) == len(opportunities) * len(MODULATIONS)
    assert not extracted.duplicated(["random_seed", "channel_id", "snr_ebn0_db", "modulation"]).any()


def test_probability_validation():
    np.testing.assert_array_equal(validate_probabilities([0, .5, 1]), [0, .5, 1])
    for values in ([-.1], [1.1], [np.nan], []):
        with pytest.raises(ValueError):
            validate_probabilities(values)


def test_metric_calculation_and_confusion_threshold():
    result = calculate_metrics([0, 1, 0, 1], [.1, .8, .4, .6], threshold=.5)
    assert result["roc_auc"] == 1.0
    assert result["pr_auc_average_precision"] == 1.0
    assert result["brier_score"] == pytest.approx(.0925)
    assert result["precision"] == result["recall"] == result["f1"] == 1.0


def test_seed_held_out_calibration_does_not_fit_on_held_seed():
    data = extract_evaluation_dataset(_opportunities())
    first, folds = seed_held_out_calibration(data)
    assert len(folds) == 9
    fold = next(f for f in folds if f["modulation"] == "QPSK" and f["held_out_seed"] == 13)
    assert fold["train_seeds"] == [11, 12]
    changed = data.copy()
    target = (changed.modulation == "QPSK") & (changed.random_seed == 13)
    changed.loc[target, "actual_packet_error"] = 1 - changed.loc[target, "actual_packet_error"]
    second, _ = seed_held_out_calibration(changed)
    mask = (first.modulation == "QPSK") & (first.random_seed == 13)
    np.testing.assert_allclose(first.loc[mask, "platt_oof_per"], second.loc[mask, "platt_oof_per"])
    np.testing.assert_allclose(first.loc[mask, "isotonic_oof_per"], second.loc[mask, "isotonic_oof_per"])


def test_report_generation_and_dashboard_loading(tmp_path):
    source = tmp_path / "opportunities.csv"
    _opportunities().to_csv(source, index=False)
    result = run_diagnostics(source, tmp_path / "reports", bootstrap_replicates=3)
    loaded = load_ofdm_model_diagnostics(tmp_path / "reports")
    assert len(result["dataset"]) == 3 * 8 * 3 * 3
    assert len(loaded["metrics"]) == 9
    assert {"ROC", "PR"} == set(loaded["curves"].curve)
    assert (tmp_path / "reports/ofdm_per_diagnostics_bpsk.png").is_file()
    report = json.loads((tmp_path / "reports/ofdm_per_model_diagnostics_report.json").read_text())
    assert report["policy_threshold_decisions_used"] == 0
    assert report["unique_channel_clusters"] == 24
