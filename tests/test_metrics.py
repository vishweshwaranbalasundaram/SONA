from sona.metrics import summarize_evaluation


def test_outage_not_zero_ber():
    packets=[{"outage":True,"ber":None,"packet_failed":None,"payload_bits":0,
              "successfully_received_payload_bits":0,"bit_errors":0},
             {"outage":False,"ber":0.01,"packet_failed":True,"payload_bits":2048,
              "successfully_received_payload_bits":1024,"bit_errors":20}]
    summary=summarize_evaluation(packets,2048)
    assert summary["measured_ber"]==20/2048
    assert summary["outage_rate"]==0.5
    assert summary["total_packet_failure_rate"]==1.0
