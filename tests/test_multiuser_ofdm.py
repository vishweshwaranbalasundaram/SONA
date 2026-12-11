import numpy as np
import pytest

from sona.ofdm.multiuser import (
    POLICIES,
    MultiUserOFDMConfig,
    generate_user_channels,
    observe_slot,
    run_slot_policies,
    schedule_subcarriers,
)


def test_channel_generation_and_slot_observation_are_reproducible():
    config = MultiUserOFDMConfig(users=3, nfft=16, cyclic_prefix=2, n_data_symbols=2)
    taps1 = generate_user_channels(np.random.default_rng(51), config)
    taps2 = generate_user_channels(np.random.default_rng(51), config)
    assert taps1.shape == (3, 3)
    assert np.array_equal(taps1, taps2)
    first = observe_slot(taps1, 12., np.random.default_rng(52), config)
    second = observe_slot(taps2, 12., np.random.default_rng(52), config)
    for key in ("estimated_h", "estimated_snr", "payload_bits", "decoded_bits", "errors_per_re"):
        assert np.array_equal(first[key], second[key])


def test_round_robin_is_balanced_and_rotates_users():
    observation = {"predicted_good_bits_per_re": np.array([[1.] * 8, [1.] * 8, [1.] * 8])}
    average = np.ones(3)
    owners0, _, _ = schedule_subcarriers(observation, "ROUND_ROBIN", 0, average)
    owners1, _, _ = schedule_subcarriers(observation, "ROUND_ROBIN", 1, average)
    assert np.bincount(owners0, minlength=3).tolist() == [3, 3, 2]
    assert owners1.tolist() == [(owner + 1) % 3 for owner in owners0]


def test_max_rate_and_proportional_fair_have_documented_objectives():
    observation = {"predicted_good_bits_per_re": np.array([[1., 2.], [2., 1.]])}
    average = np.array([10., 1.])
    max_rate, _, _ = schedule_subcarriers(observation, "MAX_RATE", 0, average)
    proportional_fair, scores, _ = schedule_subcarriers(observation, "PROPORTIONAL_FAIR", 0, average)
    assert max_rate.tolist() == [1, 0]
    assert proportional_fair.tolist() == [1, 1]
    assert scores[1, 0] > scores[0, 0]


def test_policy_tie_breaking_is_deterministic_and_reproducible():
    observation = {"predicted_good_bits_per_re": np.ones((2, 5))}
    average = np.ones(2)
    first, _, _ = schedule_subcarriers(observation, "MAX_RATE", 1, average)
    second, _, _ = schedule_subcarriers(observation, "MAX_RATE", 1, average)
    assert np.array_equal(first, second)
    assert first.tolist() == [1, 0, 1, 0, 1]


def test_slot_records_allocations_outcomes_and_updates_proportional_fair_state():
    config = MultiUserOFDMConfig(users=2, nfft=16, cyclic_prefix=2, n_data_symbols=2)
    rng = np.random.default_rng(53)
    observation = observe_slot(generate_user_channels(rng, config), 20., rng, config)
    average = {policy: np.ones(config.users) for policy in POLICIES}
    decisions, packets, updated = run_slot_policies(observation, POLICIES, 0, average, config)
    assert len(decisions) == len(POLICIES) * config.nfft
    assert len(packets) == len(POLICIES) * config.users
    for policy in POLICIES:
        own_decisions = [row for row in decisions if row["policy"] == policy]
        own_packets = [row for row in packets if row["policy"] == policy]
        assert len({row["subcarrier"] for row in own_decisions}) == config.nfft
        assert sum(row["allocated_subcarriers"] for row in own_packets) == config.nfft
        assert all(row["packet_error"] in (0, 1) for row in own_packets)
    assert np.all(updated["PROPORTIONAL_FAIR"] > 0)


def test_invalid_scheduler_and_configuration_inputs_are_rejected():
    with pytest.raises(ValueError):
        MultiUserOFDMConfig(users=1).validate()
    with pytest.raises(ValueError):
        MultiUserOFDMConfig(users=4, nfft=3).validate()
    with pytest.raises(ValueError):
        MultiUserOFDMConfig(pf_average_alpha=1.).validate()
    with pytest.raises(ValueError, match="Unknown scheduler"):
        schedule_subcarriers({"predicted_good_bits_per_re": np.ones((2, 4))}, "OTHER", 0, np.ones(2))


def test_multiuser_evaluation_report_loader_and_metric_calculations(tmp_path):
    import pandas as pd

    from sona.ofdm.multiuser_evaluation import _metrics
    from sona.ofdm.multiuser import MultiUserOFDMConfig
    from sona.ofdm.multiuser_evaluation import run_multiuser_evaluation
    from sona.ofdm.policy_sensitivity import load_multiuser_results

    result = run_multiuser_evaluation(
        seeds=[61, 62], slots=3, users=2, snrs=[8.], nfft=16,
        n_data_symbols=2, bootstrap_replicates=20, output_dir=tmp_path,
    )
    loaded = load_multiuser_results(tmp_path)
    assert len(result["packets"]) == 2 * 3 * 1 * 2 * 3
    assert len(result["decisions"]) == 2 * 3 * 1 * 16 * 3
    assert set(loaded["summary"].policy) == set(POLICIES)
    assert len(loaded["by_snr"]) == 3
    assert len(loaded["by_seed"]) == 6
    assert len(loaded["by_user"]) == 6
    assert "packet_error_rate_ci_low" in loaded["summary"]
    assert (loaded["summary"].availability_rate.between(0, 1)).all()
    assert (loaded["summary"].outage_rate.between(0, 1)).all()
    assert (loaded["summary"].jain_fairness_index.between(0, 1)).all()
    assert "pilot noise" in loaded["report"]["pairing"]
    assert all(path.exists() for path in result["paths"].values())
    repeated = run_multiuser_evaluation(
        seeds=[61, 62], slots=3, users=2, snrs=[8.], nfft=16,
        n_data_symbols=2, bootstrap_replicates=20, output_dir=tmp_path / "repeat",
    )
    pd.testing.assert_frame_equal(result["decisions"], repeated["decisions"])
    pd.testing.assert_frame_equal(result["packets"], repeated["packets"])


def test_multiuser_metric_denominators_are_exact():
    import pandas as pd

    from sona.ofdm.multiuser_evaluation import _metrics
    config = MultiUserOFDMConfig(users=2, nfft=4, cyclic_prefix=2, n_data_symbols=1)
    outcomes = pd.DataFrame([
        {"user_id": 0, "transmission_available": 1, "outage": 0, "packet_error": 0,
         "packet_success": 1, "delivered_bits": 4, "allocated_subcarriers": 2},
        {"user_id": 1, "transmission_available": 0, "outage": 1, "packet_error": 0,
         "packet_success": 0, "delivered_bits": 0, "allocated_subcarriers": 0},
        {"user_id": 0, "transmission_available": 1, "outage": 0, "packet_error": 1,
         "packet_success": 0, "delivered_bits": 0, "allocated_subcarriers": 2},
        {"user_id": 1, "transmission_available": 1, "outage": 0, "packet_error": 0,
         "packet_success": 1, "delivered_bits": 4, "allocated_subcarriers": 2},
    ])
    metrics = _metrics(outcomes, config)
    assert metrics["packet_error_rate"] == pytest.approx(1 / 3)
    assert metrics["availability_rate"] == pytest.approx(3 / 4)
    assert metrics["outage_rate"] == pytest.approx(1 / 4)
    assert metrics["opportunity_success_rate"] == pytest.approx(1 / 2)
    assert metrics["goodput_bits_per_channel_use"] == pytest.approx(8 / (2 * config.slot_channel_uses))
    assert metrics["jain_fairness_index"] == pytest.approx(1.)
