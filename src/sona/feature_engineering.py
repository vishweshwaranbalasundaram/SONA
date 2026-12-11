import numpy as np

FEATURES = [
    "snr_db","pilot_gain_db","pilot_phase_sin","pilot_phase_cos",
    "posterior_gain_db","posterior_phase_sin","posterior_phase_cos",
    "posterior_variance","effective_snr_db",
]

def build_feature_vector(snr_db: float, pilot_observation: complex,
                         posterior_mean: complex, posterior_variance: float,
                         noise_variance: float) -> dict[str,float]:
    pilot = complex(pilot_observation)
    posterior = complex(posterior_mean)
    pilot_gain_db = 20.0*np.log10(max(abs(pilot),1e-12))
    posterior_gain_db = 20.0*np.log10(max(abs(posterior),1e-12))
    effective_snr = abs(posterior)**2/(posterior_variance+noise_variance)
    effective_snr_db = 10.0*np.log10(max(effective_snr,1e-12))
    values = [
        float(snr_db), float(pilot_gain_db), float(np.sin(np.angle(pilot))),
        float(np.cos(np.angle(pilot))), float(posterior_gain_db),
        float(np.sin(np.angle(posterior))), float(np.cos(np.angle(posterior))),
        float(posterior_variance), float(effective_snr_db),
    ]
    return dict(zip(FEATURES,values))

def feature_matrix(feature_values: dict[str,float]) -> np.ndarray:
    return np.asarray([[feature_values[name] for name in FEATURES]],dtype=float)
