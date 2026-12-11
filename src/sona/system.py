from pathlib import Path
import numpy as np
from .config import SimulationConfig
from .model_loader import ModelLoader
from .ai_engine import AIEngine
from .controller import ReliabilityController
from .simulator import SisoSimulator
from .channel_estimation import noise_variance_esn0,pilot_observation,bayesian_posterior
from .feature_engineering import build_feature_vector
from .metrics import summarize_evaluation

ROOT=Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT=ROOT/"outputs"/"experiment25_reliability_controller.joblib"

class WirelessIntelligenceSystem:
    def __init__(self,config:SimulationConfig|None=None,artifact_path:str|Path|None=None,
                 model_bundle:dict|None=None):
        self.config=config or SimulationConfig()
        self.config.validate()
        bundle=model_bundle if model_bundle is not None else ModelLoader(artifact_path or DEFAULT_ARTIFACT).load()
        self.bundle=bundle
        self.ai=AIEngine(bundle)
        self.controller=ReliabilityController(
            target_ber=self.config.target_ber,
            best_effort_fallback=self.config.best_effort_fallback,
            allow_out_of_domain=self.config.allow_out_of_domain,
        )
        self.simulator=SisoSimulator(seed=self.config.channel_seed)

    def run_packet(self)->dict:
        if self.config.modulation=="AI_ADAPTIVE":
            h=self.simulator.channel_model.realize()
            y_p=pilot_observation(h,self.config.snr_db,self.simulator.rng)
            posterior_mean,posterior_variance=bayesian_posterior(y_p,self.config.snr_db)
            noise_variance=noise_variance_esn0(self.config.snr_db)
            ai_output=self.ai.predict(self.config.snr_db,y_p,posterior_mean,
                                      posterior_variance,noise_variance)
            decision=self.controller.decide(ai_output)
            if decision["outage"]:
                return {"outage":True,"packet_failed":None,"ber":None,"payload_bits":0,
                        "successfully_received_payload_bits":0,"selected_modulation":None,
                        "ai_output":ai_output,"decision":decision}
            modulation=decision["selected_modulation"]
            result=self.simulator.transmit_observed_packet(
                self.config.payload_bits,self.config.snr_db,modulation,
                h,y_p,posterior_mean,posterior_variance,
            )
        else:
            modulation=self.config.modulation
            h=self.simulator.channel_model.realize()
            y_p=pilot_observation(h,self.config.snr_db,self.simulator.rng)
            posterior_mean,posterior_variance=bayesian_posterior(y_p,self.config.snr_db)
            ai_output={"snr_db":self.config.snr_db,"snr_band":self.ai.snr_band(self.config.snr_db),
                       "features":build_feature_vector(self.config.snr_db,y_p,posterior_mean,
                                                      posterior_variance,noise_variance_esn0(self.config.snr_db)),
                       "predictions":{}}
            decision={"selected_modulation":modulation,"outage":False,"target_ber":self.config.target_ber,
                      "snr_region":ai_output["snr_band"],"reason":"Fixed modulation policy"}
            result=self.simulator.transmit_observed_packet(
                self.config.payload_bits,self.config.snr_db,modulation,
                h,y_p,posterior_mean,posterior_variance,
            )
        result["ai_output"]=ai_output
        result["decision"]=decision
        return result

    def run_batch(self)->tuple[dict,list[dict]]:
        results=[self.run_packet() for _ in range(self.config.num_packets)]
        summary=summarize_evaluation(results,self.config.payload_bits)
        summary["modulation_policy"]=self.config.modulation
        summary["snr_db_esn0"]=self.config.snr_db
        summary["channel_seed"]=self.config.channel_seed
        summary["payload_bits_per_packet"]=self.config.payload_bits
        summary["target_ber"]=self.config.target_ber
        return summary,results
