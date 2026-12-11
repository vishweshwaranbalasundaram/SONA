from sona.controller import ReliabilityController


def output_with_values(bpsk,qpsk,qam,snr=10.0):
    return {"snr_db":snr,"snr_band":"Medium","predictions":{
        "BPSK":{"upper_predicted_ber":bpsk},
        "QPSK":{"upper_predicted_ber":qpsk},
        "16QAM":{"upper_predicted_ber":qam},
    }}


def test_16qam_first():
    d=ReliabilityController().decide(output_with_values(0.001,0.002,0.005))
    assert d["selected_modulation"]=="16QAM" and not d["outage"]


def test_qpsk_when_qam_fails():
    d=ReliabilityController().decide(output_with_values(0.001,0.006,0.02))
    assert d["selected_modulation"]=="QPSK"


def test_bpsk_when_only_bpsk_qualifies():
    d=ReliabilityController().decide(output_with_values(0.007,0.03,0.2))
    assert d["selected_modulation"]=="BPSK"


def test_outage():
    d=ReliabilityController().decide(output_with_values(0.02,0.03,0.2))
    assert d["selected_modulation"] is None and d["outage"]


def test_best_effort_is_explicit():
    d=ReliabilityController(best_effort_fallback=True).decide(output_with_values(0.02,0.03,0.2))
    assert d["selected_modulation"]=="BPSK" and d["target_met"] is False
