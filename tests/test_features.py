import numpy as np
from sona.feature_engineering import FEATURES,build_feature_vector,feature_matrix


def test_exact_feature_order():
    assert FEATURES == [
        "snr_db","pilot_gain_db","pilot_phase_sin","pilot_phase_cos",
        "posterior_gain_db","posterior_phase_sin","posterior_phase_cos",
        "posterior_variance","effective_snr_db",
    ]


def test_fixed_feature_values():
    rng=np.random.default_rng(1)
    pilot=1.0+0j
    gamma=10.0**(10.0/10.0)
    posterior=(gamma/(gamma+1))*pilot
    posterior_variance=1/(gamma+1)
    noise=1/gamma
    values=build_feature_vector(10.0,pilot,posterior,posterior_variance,noise)
    matrix=feature_matrix(values)
    assert matrix.shape==(1,9)
    assert np.all(np.isfinite(matrix))
    assert values["snr_db"]==10.0
