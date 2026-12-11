import numpy as np
from sona.channel_estimation import noise_variance_esn0,pilot_observation,bayesian_posterior


def test_noise_variance_convention():
    assert abs(noise_variance_esn0(0.0)-1.0)<1e-12


def test_pilot_and_posterior():
    rng=np.random.default_rng(7)
    h=complex(0.8+0.2j)
    yp=pilot_observation(h,10.0,rng)
    pm,pv=bayesian_posterior(yp,10.0)
    assert np.isfinite(abs(pm)) and 0<pv<1
