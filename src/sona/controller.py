from typing import Callable

MODULATIONS=("16QAM","QPSK","BPSK")

class ReliabilityController:
    def __init__(self,target_ber:float=0.01,best_effort_fallback:bool=False,
                 allow_out_of_domain:bool=False,training_snr_range:tuple[float,float]=(-2.0,26.0)):
        self.target_ber=float(target_ber)
        self.best_effort_fallback=bool(best_effort_fallback)
        self.allow_out_of_domain=bool(allow_out_of_domain)
        self.training_snr_range=training_snr_range

    def decide(self, ai_output:dict) -> dict:
        snr=float(ai_output["snr_db"])
        out_of_domain=not (self.training_snr_range[0] <= snr <= self.training_snr_range[1])
        if out_of_domain and not self.allow_out_of_domain:
            return {"selected_modulation":None,"outage":True,"target_ber":self.target_ber,
                    "snr_region":ai_output["snr_band"],"out_of_domain":True,
                    "reason":"OUT_OF_DOMAIN — AI decision disabled outside the training range",
                    "predictions":ai_output["predictions"]}
        candidates=[]
        for modulation in MODULATIONS:
            upper=float(ai_output["predictions"][modulation]["upper_predicted_ber"])
            if upper <= self.target_ber:
                candidates.append(modulation)
        if candidates:
            selected=candidates[0]
            return {"selected_modulation":selected,"outage":False,"target_ber":self.target_ber,
                    "snr_region":ai_output["snr_band"],"out_of_domain":out_of_domain,
                    "reason":f"Strict reliability target met by {selected}",
                    "predictions":ai_output["predictions"]}
        if self.best_effort_fallback:
            selected=min(MODULATIONS,key=lambda m: ai_output["predictions"][m]["upper_predicted_ber"])
            return {"selected_modulation":selected,"outage":False,"target_met":False,
                    "target_ber":self.target_ber,"snr_region":ai_output["snr_band"],
                    "out_of_domain":out_of_domain,"reason":"BEST-EFFORT FALLBACK — target not met",
                    "predictions":ai_output["predictions"]}
        return {"selected_modulation":None,"outage":True,"target_met":False,
                "target_ber":self.target_ber,"snr_region":ai_output["snr_band"],
                "out_of_domain":out_of_domain,"reason":"OUTAGE — DO NOT TRANSMIT",
                "predictions":ai_output["predictions"]}
