import numpy as np
from .constellations import modulate

class PayloadGenerator:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def generate(self, payload_bits: int) -> np.ndarray:
        if payload_bits <= 0:
            raise ValueError("payload_bits must be positive")
        return self.rng.integers(0,2,payload_bits,dtype=np.int64)

class Transmitter:
    def __init__(self, rng: np.random.Generator):
        self.payload = PayloadGenerator(rng)

    def transmit(self, payload_bits: int, modulation: str) -> tuple[np.ndarray,np.ndarray]:
        bits = self.payload.generate(payload_bits)
        symbols = modulate(bits, modulation)
        return bits, symbols
