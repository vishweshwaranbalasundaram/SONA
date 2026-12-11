from pathlib import Path
import joblib
import numpy as np

EXPECTED_FEATURES = [
    "snr_db","pilot_gain_db","pilot_phase_sin","pilot_phase_cos",
    "posterior_gain_db","posterior_phase_sin","posterior_phase_cos",
    "posterior_variance","effective_snr_db",
]
MODULATIONS = ("BPSK","QPSK","16QAM")

class ModelValidationError(RuntimeError):
    pass

def validate_model_bundle(bundle: dict) -> dict:
    required = {"models","calibration_offsets","features","snr_bands","target_ber","calibration_quantile"}
    missing = sorted(required-set(bundle))
    if missing:
        raise ModelValidationError(f"Missing bundle keys: {missing}")
    if list(bundle["features"]) != EXPECTED_FEATURES:
        raise ModelValidationError("Unexpected feature schema")
    if tuple(bundle["snr_bands"].keys()) != ("Low","Medium","High"):
        raise ModelValidationError("Unexpected SNR bands")
    expected_bounds = {"Low":(-np.inf,8.0),"Medium":(8.0,17.0),"High":(17.0,np.inf)}
    for name,bounds in expected_bounds.items():
        if tuple(bundle["snr_bands"][name]) != bounds:
            raise ModelValidationError(f"Invalid boundaries for {name}")
    for modulation in MODULATIONS:
        model = bundle["models"].get(modulation)
        if model is None or not hasattr(model,"predict"):
            raise ModelValidationError(f"Missing usable model: {modulation}")
        if getattr(model,"n_features_in_",9) != 9:
            raise ModelValidationError(f"Model {modulation} does not accept 9 features")
        offsets = bundle["calibration_offsets"].get(modulation,{})
        if set(offsets)!={"Low","Medium","High"}:
            raise ModelValidationError(f"Missing calibration offset for {modulation}")
        if not all(np.isfinite(float(v)) for v in offsets.values()):
            raise ModelValidationError(f"Non-finite calibration offset for {modulation}")
    if not np.isfinite(float(bundle["target_ber"])) or not 0<float(bundle["target_ber"])<1:
        raise ModelValidationError("Invalid target BER")
    if not np.isfinite(float(bundle["calibration_quantile"])):
        raise ModelValidationError("Invalid calibration quantile")
    return bundle

class ModelLoader:
    def __init__(self, artifact_path: str|Path):
        self.artifact_path = Path(artifact_path)

    def load(self) -> dict:
        if not self.artifact_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {self.artifact_path}")
        try:
            bundle = joblib.load(self.artifact_path)
        except Exception as exc:
            raise ModelValidationError(f"Artifact could not be loaded: {exc}") from exc
        if not isinstance(bundle,dict):
            raise ModelValidationError("Artifact is not a model bundle")
        return validate_model_bundle(bundle)
