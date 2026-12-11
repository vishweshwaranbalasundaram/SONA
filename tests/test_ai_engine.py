import numpy as np
from sona.model_loader import ModelLoader
from sona.ai_engine import AIEngine


def test_live_predictions_are_finite():
    bundle=ModelLoader("outputs/experiment25_reliability_controller.joblib").load()
    engine=AIEngine(bundle)
    result=engine.predict(10.0,1.0+0j,0.9+0j,1/11,0.1)
    assert result["snr_band"]=="Medium"
    for values in result["predictions"].values():
        assert np.isfinite(values["predicted_ber"])
        assert np.isfinite(values["upper_predicted_ber"])
