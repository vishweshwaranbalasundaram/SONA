import numpy as np

def noise_variance_esn0(snr_db: float) -> float:
    gamma = 10.0 ** (float(snr_db)/10.0)
    return 1.0/gamma

def pilot_observation(channel: complex, snr_db: float, rng: np.random.Generator) -> complex:
    noise_variance = noise_variance_esn0(snr_db)
    noise = (rng.normal()+1j*rng.normal())/np.sqrt(2.0)*np.sqrt(noise_variance)
    return complex(channel)+noise

def bayesian_posterior(pilot_observation: complex, snr_db: float) -> tuple[complex,float]:
    gamma = 10.0 ** (float(snr_db)/10.0)
    posterior_variance = 1.0/(gamma+1.0)
    posterior_mean = (gamma/(gamma+1.0))*complex(pilot_observation)
    return posterior_mean, posterior_variance
