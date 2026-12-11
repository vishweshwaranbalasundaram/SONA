from dataclasses import dataclass

MODULATIONS = ("BPSK", "QPSK", "16QAM")
FEATURES = (
    "snr_db", "pilot_gain_db", "pilot_phase_sin", "pilot_phase_cos",
    "posterior_gain_db", "posterior_phase_sin", "posterior_phase_cos",
    "posterior_variance", "effective_snr_db",
)
BITS_PER_SYMBOL = {"BPSK": 1, "QPSK": 2, "16QAM": 4}

@dataclass(frozen=True)
class SimulationConfig:
    snr_db: float = 10.0
    channel_seed: int = 2026
    payload_bits: int = 2048
    num_packets: int = 100
    modulation: str = "AI_ADAPTIVE"
    target_ber: float = 0.01
    best_effort_fallback: bool = False
    allow_out_of_domain: bool = False

    def validate(self) -> None:
        if not -2.0 <= self.snr_db <= 26.0 and not self.allow_out_of_domain:
            raise ValueError("Es/N0 is outside the supported training range [-2, 26] dB")
        if self.payload_bits <= 0 or self.payload_bits % 1:
            raise ValueError("payload_bits must be a positive integer")
        if self.payload_bits % 4:
            raise ValueError("payload_bits must be divisible by 4 for 16-QAM batching")
        if self.num_packets <= 0:
            raise ValueError("num_packets must be positive")
        if self.modulation not in ("AI_ADAPTIVE", "BPSK", "QPSK", "16QAM"):
            raise ValueError("Unknown modulation policy")
