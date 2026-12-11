import numpy as np
from .feature_engineering import build_feature_vector, feature_matrix

MODULATIONS=("BPSK","QPSK","16QAM")

class AIEngine:
    def __init__(self, bundle: dict):
        self.bundle=bundle
        self.models=bundle["models"]
        self.features=bundle["features"]

    def snr_band(self,snr_db:float)->str:
        for name,(low,high) in self.bundle["snr_bands"].items():
            if low <= snr_db < high:
                return name
        raise ValueError(f"SNR {snr_db} cannot be assigned to a band")

    def predict(self,snr_db:float,pilot_observation:complex,
                posterior_mean:complex,posterior_variance:float,
                noise_variance:float)->dict:
        values=build_feature_vector(snr_db,pilot_observation,posterior_mean,
                                    posterior_variance,noise_variance)
        x=np.asarray([[values[name] for name in self.features]],dtype=float)
        if x.shape[1]!=9 or not np.all(np.isfinite(x)):
            raise ValueError("Invalid AI feature input")
        band=self.snr_band(snr_db)
        predictions={}
        for modulation in MODULATIONS:
            raw=float(self.models[modulation].predict(x)[0])
            offset=float(self.bundle["calibration_offsets"][modulation][band])
            predicted_ber=float(np.clip(10.0**raw,0.0,1.0))
            upper=float(np.clip(10.0**(raw+offset),0.0,1.0))
            predictions[modulation]={"predicted_ber":predicted_ber,
                                      "upper_predicted_ber":upper,
                                      "raw_log10_ber":raw,
                                      "calibration_offset":offset}
        return {"snr_db":float(snr_db),"snr_band":band,"features":values,
                "predictions":predictions}
