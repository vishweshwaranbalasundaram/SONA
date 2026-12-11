import numpy as np
from .channel import FlatRayleighChannel
from .channel_estimation import noise_variance_esn0,pilot_observation,bayesian_posterior
from .transmitter import Transmitter
from .receiver import Receiver
from .metrics import calculate_packet_metrics

class SisoSimulator:
    def __init__(self,seed:int=2026):
        self.rng=np.random.default_rng(seed)
        self.channel_model=FlatRayleighChannel(self.rng)
        self.transmitter=Transmitter(self.rng)
        self.receiver=Receiver()

    def transmit_packet(self,payload_bits:int,snr_db:float,modulation:str,posterior_override=None):
        h=self.channel_model.realize()
        y_p=pilot_observation(h,snr_db,self.rng)
        posterior_mean,posterior_variance=bayesian_posterior(y_p,snr_db)
        noise_variance=noise_variance_esn0(snr_db)
        original,transmitted_symbols=self.transmitter.transmit(payload_bits,modulation)
        width={"BPSK":1,"QPSK":2,"16QAM":4}[modulation]
        if payload_bits%width:
            raise ValueError(f"payload_bits must be divisible by {width} for {modulation}")
        data_noise=self.channel_model.awgn(transmitted_symbols.shape,noise_variance)
        received=h*transmitted_symbols+data_noise
        equalized=self.receiver.equalize(received,posterior_mean,posterior_variance,noise_variance)
        decoded=self.receiver.demodulate(equalized,modulation)
        if decoded.size>payload_bits:
            decoded=decoded[:payload_bits]
        packet_failed=bool(np.any(decoded!=original))
        metrics=calculate_packet_metrics(payload_bits,payload_bits,decoded,original,packet_failed)
        return {**metrics,"true_channel":h,"pilot_observation":y_p,
                "posterior_mean":posterior_mean,"posterior_variance":posterior_variance,
                "noise_variance":noise_variance,"decoded_bits":decoded,"selected_modulation":modulation,
                "outage":False,"data_symbol_count":len(transmitted_symbols)}

    def transmit_observed_packet(self, payload_bits: int, snr_db: float, modulation: str,
                                 h: complex, y_p: complex,
                                 posterior_mean: complex, posterior_variance: float) -> dict:
        noise_variance=noise_variance_esn0(snr_db)
        original,transmitted_symbols=self.transmitter.transmit(payload_bits,modulation)
        width={"BPSK":1,"QPSK":2,"16QAM":4}[modulation]
        if payload_bits%width:
            raise ValueError(f"payload_bits must be divisible by {width} for {modulation}")
        data_noise=self.channel_model.awgn(transmitted_symbols.shape,noise_variance)
        received=complex(h)*transmitted_symbols+data_noise
        equalized=self.receiver.equalize(received,posterior_mean,posterior_variance,noise_variance)
        decoded=self.receiver.demodulate(equalized,modulation)
        if decoded.size>payload_bits:
            decoded=decoded[:payload_bits]
        packet_failed=bool(np.any(decoded!=original))
        metrics=calculate_packet_metrics(payload_bits,payload_bits,decoded,original,packet_failed)
        return {**metrics,"true_channel":h,"pilot_observation":y_p,
                "posterior_mean":posterior_mean,"posterior_variance":posterior_variance,
                "noise_variance":noise_variance,"decoded_bits":decoded,"selected_modulation":modulation,
                "outage":False,"data_symbol_count":len(transmitted_symbols)}
