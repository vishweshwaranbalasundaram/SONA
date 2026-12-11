"""Paired multi-user OFDMA simulation with channel-aware schedulers.

The link uses one downlink transmit antenna and independent frequency-selective
channels for each user. Every OFDM slot contains one pilot symbol followed by
QPSK data symbols. Each subcarrier is assigned to exactly one user per slot.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erfc, sqrt

import numpy as np


@dataclass(frozen=True)
class MultiUserOFDMConfig:
    users: int = 4
    nfft: int = 64
    cyclic_prefix: int = 8
    n_data_symbols: int = 4
    tap_powers: tuple[float, ...] = (0.8, 0.4, 0.2)
    pf_average_alpha: float = 0.9

    def validate(self):
        if self.users < 2:
            raise ValueError("Multi-user OFDM requires at least two users.")
        if self.nfft < self.users or self.n_data_symbols < 1 or self.cyclic_prefix < 0:
            raise ValueError("Require nfft >= users, positive data symbols and nonnegative CP.")
        powers = np.asarray(self.tap_powers, dtype=float)
        if not powers.size or not np.isfinite(powers).all() or (powers < 0).any() or powers.sum() <= 0:
            raise ValueError("tap_powers must be finite, nonnegative and have positive sum.")
        if len(powers) - 1 > self.cyclic_prefix:
            raise ValueError("Cyclic prefix must cover the channel memory.")
        if not 0. <= self.pf_average_alpha < 1.:
            raise ValueError("pf_average_alpha must be in [0,1).")

    @property
    def slot_channel_uses(self):
        return (1 + self.n_data_symbols) * (self.nfft + self.cyclic_prefix)


POLICIES = ("ROUND_ROBIN", "MAX_RATE", "PROPORTIONAL_FAIR")


def complex_gaussian(rng: np.random.Generator, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.)


def generate_user_channels(rng: np.random.Generator, config: MultiUserOFDMConfig):
    """Generate independent normalized tap vectors with shape [user,tap]."""
    config.validate()
    powers = np.asarray(config.tap_powers, dtype=float)
    powers /= powers.sum()
    taps = complex_gaussian(rng, (config.users, len(powers)))
    return taps * np.sqrt(powers)[None, :]


def observe_slot(taps, snr_db, rng: np.random.Generator, config: MultiUserOFDMConfig):
    """Create pilot estimates and data outcomes for every user/subcarrier.

    All candidate users' link outcomes are generated before scheduling. This
    lets each policy consume the same channel, pilot noise, payload and data
    noise for a paired comparison.
    """
    config.validate()
    taps = np.asarray(taps, dtype=np.complex128)
    if taps.shape != (config.users, len(config.tap_powers)):
        raise ValueError("taps shape does not match user count and tap powers.")
    if not np.isfinite(snr_db):
        raise ValueError("snr_db must be finite.")
    true_h = np.fft.fft(taps, n=config.nfft, axis=-1)
    noise_variance = 10. ** (-float(snr_db) / 10.)
    pilot_noise = complex_gaussian(rng, (config.users, config.nfft)) * np.sqrt(noise_variance)
    estimated_h = true_h + pilot_noise
    payload_bits = rng.integers(
        0, 2, (config.users, config.n_data_symbols, config.nfft, 2), dtype=np.uint8
    )
    symbols = ((1 - 2 * payload_bits[..., 0].astype(float))
               + 1j * (1 - 2 * payload_bits[..., 1].astype(float))) / np.sqrt(2.)
    data_noise = complex_gaussian(rng, symbols.shape) * np.sqrt(noise_variance)
    received = true_h[:, None, :] * symbols + data_noise
    safe_h = np.where(np.abs(estimated_h) > 1e-12, estimated_h, 1e-12 + 0j)
    equalized = received / safe_h[:, None, :]
    decoded_bits = np.stack((equalized.real < 0, equalized.imag < 0), axis=-1).astype(np.uint8)
    errors_per_re = np.count_nonzero(decoded_bits != payload_bits, axis=-1).sum(axis=1)
    estimated_snr = np.abs(estimated_h) ** 2 / noise_variance
    # Uncoded Gray QPSK in complex AWGN: Pb=Q(sqrt(Es/N0)) and each RE
    # carries two bits. This predicts utility from pilot CSI; measured outcomes
    # below still come from the explicit channel/noise simulation.
    predicted_pb = np.fromiter(
        (0.5 * erfc(sqrt(max(float(value), 0.) / 2.)) for value in estimated_snr.ravel()),
        dtype=float, count=estimated_snr.size,
    ).reshape(estimated_snr.shape)
    predicted_good_bits_per_re = 2. * (1. - predicted_pb)
    return {
        "true_h": true_h,
        "estimated_h": estimated_h,
        "estimated_snr": estimated_snr,
        "predicted_good_bits_per_re": predicted_good_bits_per_re,
        "payload_bits": payload_bits,
        "decoded_bits": decoded_bits,
        "errors_per_re": errors_per_re,
        "noise_variance": noise_variance,
    }


def schedule_subcarriers(observation, policy, slot_index, average_user_rate):
    """Allocate all subcarriers and return owners, scores and predicted rates."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown scheduler {policy!r}; expected one of {POLICIES}.")
    rates = np.asarray(observation["predicted_good_bits_per_re"], dtype=float)
    users, nfft = rates.shape
    if average_user_rate.shape != (users,) or not np.isfinite(average_user_rate).all() or (average_user_rate <= 0).any():
        raise ValueError("average_user_rate must contain a positive finite value per user.")
    rotated = (np.arange(nfft) + slot_index) % users
    if policy == "ROUND_ROBIN":
        owners = rotated.astype(int)
        scores = np.ones((users, nfft), dtype=float)
    elif policy == "MAX_RATE":
        scores = rates
        owners = np.empty(nfft, dtype=int)
        for subcarrier in range(nfft):
            maximum = scores[:, subcarrier].max()
            tied = np.flatnonzero(np.isclose(scores[:, subcarrier], maximum, rtol=1e-12, atol=1e-14))
            order = [(int(rotated[subcarrier]) + offset) % users for offset in range(users)]
            owners[subcarrier] = next(user for user in order if user in tied)
    else:
        scores = rates / average_user_rate[:, None]
        owners = np.empty(nfft, dtype=int)
        for subcarrier in range(nfft):
            maximum = scores[:, subcarrier].max()
            tied = np.flatnonzero(np.isclose(scores[:, subcarrier], maximum, rtol=1e-12, atol=1e-14))
            order = [(int(rotated[subcarrier]) + offset) % users for offset in range(users)]
            owners[subcarrier] = next(user for user in order if user in tied)
    return owners, scores, rates


def _packet_outcomes(observation, owners, config: MultiUserOFDMConfig):
    rows = []
    for user in range(config.users):
        subcarriers = np.flatnonzero(owners == user)
        resource_elements = int(len(subcarriers) * config.n_data_symbols)
        payload_bits = int(resource_elements * 2)
        errors = int(observation["errors_per_re"][user, subcarriers].sum()) if len(subcarriers) else 0
        transmitted = int(resource_elements > 0)
        packet_error = int(transmitted and errors > 0)
        success = int(transmitted and not packet_error)
        rows.append({
            "user_id": user,
            "allocated_subcarriers": int(len(subcarriers)),
            "resource_elements": resource_elements,
            "transmission_available": transmitted,
            "outage": int(not transmitted),
            "packet_error": packet_error,
            "packet_success": success,
            "payload_bits": payload_bits,
            "bit_errors": errors,
            "delivered_bits": payload_bits if success else 0,
            "actual_delivered_bits_per_re": (payload_bits - errors) / resource_elements if resource_elements else 0.,
        })
    return rows


def run_slot_policies(observation, policies, slot_index, average_rates, config: MultiUserOFDMConfig):
    """Apply schedulers to a shared slot and return decisions and outcomes.

    `average_rates` maps policy names to per-user EWMA delivered bits per
    system-wide data resource element, used by proportional fairness.
    """
    decision_rows, outcome_rows, updated = [], [], {}
    for policy in policies:
        if policy not in POLICIES:
            raise ValueError(f"Unknown scheduler {policy}.")
        owners, scores, predicted_rates = schedule_subcarriers(
            observation, policy, slot_index, average_rates[policy]
        )
        outcomes = _packet_outcomes(observation, owners, config)
        for subcarrier, user in enumerate(owners):
            decision_rows.append({
                "policy": policy,
                "subcarrier": int(subcarrier),
                "selected_user": int(user),
                "candidate_estimated_snr_json": [float(x) for x in observation["estimated_snr"][:, subcarrier]],
                "candidate_predicted_goodput_json": [float(x) for x in predicted_rates[:, subcarrier]],
                "candidate_utility_json": [float(x) for x in scores[:, subcarrier]],
                "selected_estimated_snr": float(observation["estimated_snr"][user, subcarrier]),
                "selected_predicted_good_bits_per_re": float(predicted_rates[user, subcarrier]),
                "selected_utility": float(scores[user, subcarrier]),
                "actual_bit_errors": int(observation["errors_per_re"][user, subcarrier].sum()),
                "actual_payload_bits": int(config.n_data_symbols * 2),
            })
        for row in outcomes:
            outcome_rows.append({"policy": policy, **row})
        # PF state tracks estimated service from the selected pilot-CSI rates.
        # Packet ACK outcomes remain measured separately; using binary packet
        # success here would make one bit error collapse the entire throughput
        # estimate and destabilize scheduling for this uncoded research link.
        rates = np.zeros(config.users, dtype=float)
        for user in range(config.users):
            assigned = np.flatnonzero(owners == user)
            rates[user] = float(predicted_rates[user, assigned].sum() / config.nfft) if assigned.size else 0.
        updated[policy] = config.pf_average_alpha * average_rates[policy] + (1. - config.pf_average_alpha) * rates
    return decision_rows, outcome_rows, updated
