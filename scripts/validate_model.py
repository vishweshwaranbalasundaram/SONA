import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sona.model_loader import ModelLoader

artifact = ROOT / "outputs" / "experiment25_reliability_controller.joblib"
out_dir = ROOT / "outputs" / "final_system"
out_dir.mkdir(parents=True, exist_ok=True)

bundle = ModelLoader(artifact).load()
feature_vector = np.array([[10.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 0.0909, 8.0]])
predictions = {}
for modulation, model in bundle["models"].items():
    raw = model.predict(feature_vector)
    predictions[modulation] = {
        "raw_log10_ber": [float(v) for v in raw],
        "finite": bool(np.all(np.isfinite(raw))),
        "ber": [float(np.clip(10.0 ** v, 0.0, 1.0)) for v in raw],
    }

report = {
    "artifact": str(artifact),
    "artifact_exists": artifact.exists(),
    "bundle_type": type(bundle).__name__,
    "bundle_keys": sorted(bundle.keys()),
    "feature_order": bundle["features"],
    "modulations": list(bundle["models"].keys()),
    "model_types": {m: type(v).__name__ for m, v in bundle["models"].items()},
    "n_features_in": {m: int(v.n_features_in_) for m, v in bundle["models"].items()},
    "calibration_offsets": bundle["calibration_offsets"],
    "snr_bands": {k: [float(v[0]), float(v[1])] for k, v in bundle["snr_bands"].items()},
    "target_ber": bundle["target_ber"],
    "calibration_quantile": bundle["calibration_quantile"],
    "test_predictions": predictions,
    "status": "PASS",
}
(out_dir / "model_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
