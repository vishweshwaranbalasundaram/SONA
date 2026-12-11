from sona.config import SimulationConfig
from sona.system import WirelessIntelligenceSystem


def test_fixed_modes_and_adaptive():
    for mode in ("BPSK","QPSK","16QAM","AI_ADAPTIVE"):
        config=SimulationConfig(snr_db=12.0,channel_seed=2026,payload_bits=2048,num_packets=3,modulation=mode)
        system=WirelessIntelligenceSystem(config)
        summary,results=system.run_batch()
        assert summary["scheduled_packet_opportunities"]==3
        assert len(results)==3


def test_reproducibility():
    config=SimulationConfig(snr_db=10.0,channel_seed=44,payload_bits=2048,num_packets=5,modulation="AI_ADAPTIVE")
    _,a=WirelessIntelligenceSystem(config).run_batch()
    _,b=WirelessIntelligenceSystem(config).run_batch()
    ber_a=[r.get("ber") for r in a]
    ber_b=[r.get("ber") for r in b]
    assert ber_a==ber_b


def test_out_of_domain_disabled():
    config=SimulationConfig(snr_db=30.0,channel_seed=1,payload_bits=2048,num_packets=1,modulation="AI_ADAPTIVE")
    try:
        config.validate()
    except ValueError:
        assert True
    else:
        raise AssertionError("out-of-domain config must be rejected by default")
