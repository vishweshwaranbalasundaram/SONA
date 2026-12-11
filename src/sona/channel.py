import numpy as np

class FlatRayleighChannel:
    """SISO block-Rayleigh channel with unit pilot and complex AWGN."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def realize(self) -> complex:
        real = self.rng.normal(0.0, 1.0)
        imag = self.rng.normal(0.0, 1.0)
        return complex(real + 1j*imag) / np.sqrt(2.0)

    def awgn(self, shape: tuple[int, ...], noise_variance: float) -> np.ndarray:
        real = self.rng.normal(0.0, 1.0, shape)
        imag = self.rng.normal(0.0, 1.0, shape)
        return (real + 1j*imag)/np.sqrt(2.0)*np.sqrt(noise_variance)
