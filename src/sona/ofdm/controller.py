"""
SONA OFDM Intelligent RAN Controller

Selects the highest-throughput modulation that satisfies
the configured predicted packet-error probability target.
"""

from collections.abc import Mapping
from math import isfinite


MODULATION_BITS = {
    "BPSK": 1,
    "QPSK": 2,
    "16QAM": 4,
}

PREFERENCE = ("BPSK", "QPSK", "16QAM")


POLICY_NAMES = (
    "existing_sona",
    "reliability_first",
    "throughput_aware",
    "risk_aware",
)


class OFDMRANController:

    def __init__(self, target_per: float = 0.10):
        if not isfinite(target_per) or not 0 < target_per < 1:
            raise ValueError("target_per must be between 0 and 1.")

        self.target_per = float(target_per)

    def decide(self, predicted_per: Mapping[str, float]) -> dict:
        """
        Choose the highest-bits-per-symbol modulation
        whose predicted PER does not exceed the target.

        These are model predictions, not guaranteed error rates.
        """

        if not isinstance(predicted_per, Mapping):
            raise TypeError("predicted_per must be a mapping.")

        missing = set(MODULATION_BITS) - predicted_per.keys()

        if missing:
            raise ValueError(
                f"Missing modulation predictions: {sorted(missing)}"
            )

        predictions = {}

        for modulation in MODULATION_BITS:
            try:
                value = float(predicted_per[modulation])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid PER prediction for {modulation}."
                ) from error

            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(
                    f"PER for {modulation} must be between 0 and 1."
                )

            predictions[modulation] = value

        eligible = [
            modulation
            for modulation in PREFERENCE
            if predictions[modulation] <= self.target_per
        ]

        if not eligible:
            return {
                "selected_modulation": None,
                "outage": True,
                "target_per": self.target_per,
                "predicted_per": predictions,
                "selected_predicted_per": None,
                "bits_per_symbol": 0,
                "reason": "OUTAGE: No modulation satisfies the PER target.",
            }

        selected = max(
            eligible,
            key=lambda modulation: MODULATION_BITS[modulation],
        )

        return {
            "selected_modulation": selected,
            "outage": False,
            "target_per": self.target_per,
            "predicted_per": predictions,
            "selected_predicted_per": predictions[selected],
            "bits_per_symbol": MODULATION_BITS[selected],
            "reason": (
                f"{selected} selected: highest bits per symbol "
                f"within the predicted PER target."
            ),
        }


class OFDMRANControllerV2:
    """Explainable OFDM policy alternatives using the Experiment 35 PER estimates.

    ``throughput_aware`` maximizes spectral-efficiency times predicted success
    probability. This is an expected spectral-efficiency proxy per opportunity,
    not predicted channel-use goodput because Experiment 35 has no HARQ attempt
    count model.

    ``risk_aware`` subtracts a configurable packet-failure cost, expressed in
    normalized spectral-efficiency units, from that expected efficiency proxy.
    It exposes separate nonnegative throughput and reliability weights to make
    the tradeoff explicit.
    Every policy first applies the same strict predicted-PER ceiling.
    """

    def __init__(
        self,
        target_per: float = 0.10,
        policy: str = "existing_sona",
        throughput_weight: float = 1.0,
        reliability_weight: float = 1.0,
        failure_cost_efficiency: float = 4.0,
    ):
        if not isfinite(target_per) or not 0 < target_per < 1:
            raise ValueError("target_per must be between 0 and 1.")
        if policy not in POLICY_NAMES:
            raise ValueError(f"policy must be one of {POLICY_NAMES}.")
        if not isfinite(throughput_weight) or throughput_weight < 0:
            raise ValueError("throughput_weight must be finite and nonnegative.")
        if not isfinite(reliability_weight) or reliability_weight < 0:
            raise ValueError("reliability_weight must be finite and nonnegative.")
        if throughput_weight == reliability_weight == 0:
            raise ValueError("At least one risk-aware weight must be positive.")
        if not isfinite(failure_cost_efficiency) or failure_cost_efficiency < 0:
            raise ValueError("failure_cost_efficiency must be finite and nonnegative.")
        self.target_per = float(target_per)
        self.policy = policy
        self.throughput_weight = float(throughput_weight)
        self.reliability_weight = float(reliability_weight)
        self.failure_cost_efficiency = float(failure_cost_efficiency)

    @staticmethod
    def _validate_predictions(predicted_per: Mapping[str, float]) -> dict[str, float]:
        if not isinstance(predicted_per, Mapping):
            raise TypeError("predicted_per must be a mapping.")
        missing = set(MODULATION_BITS) - predicted_per.keys()
        if missing:
            raise ValueError(f"Missing modulation predictions: {sorted(missing)}")
        predictions = {}
        for modulation in MODULATION_BITS:
            try:
                value = float(predicted_per[modulation])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid PER prediction for {modulation}.") from error
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"PER for {modulation} must be between 0 and 1.")
            predictions[modulation] = value
        return predictions

    def decide(self, predicted_per: Mapping[str, float]) -> dict:
        predictions = self._validate_predictions(predicted_per)
        eligible = [m for m in PREFERENCE if predictions[m] <= self.target_per]
        base = {
            "selected_policy": self.policy,
            "target_per": self.target_per,
            "reliability_constraint": f"predicted_per <= {self.target_per:.6g}",
            "predicted_per": predictions,
            "eligible_modulations": eligible,
            "throughput_weight": self.throughput_weight,
            "reliability_weight": self.reliability_weight,
            "failure_cost_efficiency": self.failure_cost_efficiency,
        }
        if not eligible:
            return {
                **base,
                "selected_modulation": None,
                "outage": True,
                "outage_reason": "No modulation has predicted PER at or below the configured target.",
                "selected_predicted_per": None,
                "bits_per_symbol": 0,
                "predicted_utility_spectral_efficiency": 0.0,
                "decision_reason": "Outage: all modulations violate the reliability constraint.",
                "reason": "OUTAGE: No modulation satisfies the PER target.",
            }

        utility = {
            m: MODULATION_BITS[m] * (1.0 - predictions[m])
            for m in eligible
        }
        if self.policy == "reliability_first":
            selected = min(eligible, key=lambda m: (predictions[m], -MODULATION_BITS[m], PREFERENCE.index(m)))
            rationale = "Selected the lowest predicted-PER eligible modulation; efficiency breaks PER ties."
            selected_utility = utility[selected]
        elif self.policy == "throughput_aware":
            selected = max(eligible, key=lambda m: (utility[m], MODULATION_BITS[m], -predictions[m]))
            rationale = "Selected the eligible modulation with the greatest expected spectral-efficiency proxy (bits per symbol times predicted success). This is not measured goodput."
            selected_utility = utility[selected]
        elif self.policy == "risk_aware":
            risk_utility = {
                m: self.throughput_weight * utility[m]
                - self.reliability_weight * self.failure_cost_efficiency * predictions[m]
                for m in eligible
            }
            selected = max(eligible, key=lambda m: (risk_utility[m], utility[m], -predictions[m]))
            rationale = (
                "Selected the eligible modulation maximizing weighted expected spectral efficiency "
                "minus weighted failure cost (failure_cost_efficiency times predicted PER)."
            )
            selected_utility = risk_utility[selected]
        else:
            selected = max(eligible, key=lambda m: MODULATION_BITS[m])
            rationale = "Existing SONA baseline: highest spectral efficiency satisfying the predicted-PER target."
            selected_utility = utility[selected]

        return {
            **base,
            "selected_modulation": selected,
            "outage": False,
            "outage_reason": None,
            "selected_predicted_per": predictions[selected],
            "bits_per_symbol": MODULATION_BITS[selected],
            "predicted_utility_spectral_efficiency": float(selected_utility),
            "candidate_expected_spectral_efficiency": utility,
            "decision_reason": rationale,
            "reason": rationale,
        }
