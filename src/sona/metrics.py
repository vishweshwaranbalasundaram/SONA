import numpy as np


def calculate_packet_metrics(transmitted_payload_bits: int, transmitted_data_bits: int,
                             received_payload_bits: np.ndarray,
                             original_payload_bits: np.ndarray,
                             packet_failed: bool) -> dict:
    if transmitted_payload_bits == 0:
        return {"ber": None, "per": None, "payload_bits": 0,
                "successfully_received_payload_bits": 0,
                "packet_failed": True}
    bit_errors = int(np.sum(received_payload_bits != original_payload_bits))
    return {
        "ber": bit_errors/transmitted_data_bits,
        "per": 1.0 if packet_failed else 0.0,
        "payload_bits": transmitted_payload_bits,
        "successfully_received_payload_bits": transmitted_payload_bits-bit_errors,
        "packet_failed": packet_failed,
        "bit_errors": bit_errors,
    }


def summarize_evaluation(packet_results: list[dict], payload_bits: int,
                         data_symbols_per_packet: dict[str,int] | None = None) -> dict:
    scheduled = len(packet_results)
    outages = sum(bool(r.get("outage")) for r in packet_results)
    transmitted = sum(not bool(r.get("outage")) for r in packet_results)
    failed_transmissions = sum(bool(r.get("packet_failed")) and not r.get("outage") for r in packet_results)
    successes = sum(bool(r.get("packet_failed") is False) and not r.get("outage") for r in packet_results)
    bit_values = [r["ber"] for r in packet_results if r.get("ber") is not None]
    transmitted_payload_total = sum(r.get("payload_bits",0) for r in packet_results if not r.get("outage"))
    delivered_total = sum(r.get("successfully_received_payload_bits",0) for r in packet_results if not r.get("outage"))
    total_errors = sum(r.get("bit_errors",0) for r in packet_results if not r.get("outage"))
    measured_ber = total_errors/transmitted_payload_total if transmitted_payload_total else None
    measured_per = failed_transmissions/transmitted if transmitted else None
    return {
        "scheduled_packet_opportunities": scheduled,
        "transmitted_packets": transmitted,
        "outage_decisions": outages,
        "successfully_received_packets": successes,
        "failed_transmitted_packets": failed_transmissions,
        "measured_ber": measured_ber,
        "measured_per": measured_per,
        "outage_rate": outages/scheduled if scheduled else None,
        "total_packet_failure_rate": (outages+failed_transmissions)/scheduled if scheduled else None,
        "transmitted_payload_bits": transmitted_payload_total,
        "successfully_received_payload_bits": delivered_total,
        "goodput_payload_bits": delivered_total,
        "goodput_payload_fraction": delivered_total/(scheduled*payload_bits) if scheduled else None,
    }
