import numpy as np
from .constellations import demodulate

class Receiver:
    def equalize(self, received: np.ndarray, posterior_mean: complex,
                 posterior_variance: float, noise_variance: float) -> np.ndarray:
        h_mean = complex(posterior_mean)
        effective_noise = noise_variance + posterior_variance
        equalized = received*np.conj(h_mean)/(abs(h_mean)**2+effective_noise)
        return equalized

    def demodulate(self, equalized: np.ndarray, modulation: str) -> np.ndarray:
        decoded = demodulate(equalized, modulation)
        return decoded.reshape(-1)
