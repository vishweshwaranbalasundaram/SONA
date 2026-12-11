import numpy as np
from sona.constellations import POINTS, modulate, demodulate


def test_bpsk_round_trip():
    bits=np.array([0,1,1,0])
    decoded=demodulate(modulate(bits,"BPSK"),"BPSK").reshape(-1)
    assert np.array_equal(bits,decoded)


def test_qpsk_round_trip():
    bits=np.array([0,0,0,1,1,0,1,1])
    decoded=demodulate(modulate(bits,"QPSK"),"QPSK").reshape(-1)
    assert np.array_equal(bits,decoded)


def test_16qam_round_trip():
    bits=np.array([0,1,1,0,1,0,1,1]*32)
    decoded=demodulate(modulate(bits,"16QAM"),"16QAM").reshape(-1)
    assert np.array_equal(bits,decoded)


def test_constellation_average_power():
    for modulation,points in POINTS.items():
        assert abs(float(np.mean(np.abs(points)**2))-1.0) < 1e-12
