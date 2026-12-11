"""
SONA OFDM Reliability Model
Loads Experiment 35 and predicts packet-error probability.
"""

from pathlib import Path
from collections.abc import Mapping

import joblib
import numpy as np

from .features import FEATURES


ROOT = Path(__file__).resolve().parents[3]

DEFAULT_MODEL_PATH = (
    ROOT / "outputs" / "experiment35"
    / "experiment35_raw_rf_no_offset_bundle.joblib"
)

MODULATIONS = ("BPSK", "QPSK", "16QAM")


class ReliabilityModelError(RuntimeError):
    pass


class OFDMReliabilityModel:

    def __init__(self, model_path=DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model bundle not found: {self.model_path}"
            )

        try:
            bundle = joblib.load(self.model_path)
        except Exception as error:
            raise ReliabilityModelError(
                f"Could not load model bundle: {error}"
            ) from error

        if not isinstance(bundle, dict):
            raise ReliabilityModelError(
                "Model bundle must be a dictionary."
            )

        required = {"models", "features", "modulations"}
        missing = required - bundle.keys()

        if missing:
            raise ReliabilityModelError(
                f"Missing bundle fields: {sorted(missing)}"
            )

        self.features = tuple(bundle["features"])
        self.models = bundle["models"]
        self.metadata = bundle

        if self.features != tuple(FEATURES):
            raise ReliabilityModelError(
                "Model feature schema does not match SONA."
            )

        self.error_class_indices = {}

        for modulation in MODULATIONS:
            if modulation not in self.models:
                raise ReliabilityModelError(
                    f"Missing model: {modulation}"
                )

            model_info = self.models[modulation]

            classifier = model_info.get(
                "packet_error_classifier"
            )

            if classifier is None or not hasattr(
                classifier, "predict_proba"
            ):
                raise ReliabilityModelError(
                    f"Invalid PER classifier for {modulation}."
                )

            if classifier.n_features_in_ != len(FEATURES):
                raise ReliabilityModelError(
                    f"Invalid feature count for {modulation}."
                )

            classes = np.asarray(classifier.classes_)
            indices = np.flatnonzero(classes == 1)

            if len(indices) != 1:
                raise ReliabilityModelError(
                    f"Cannot identify error class for {modulation}."
                )

            self.error_class_indices[modulation] = int(indices[0])

        print("SONA OFDM RELIABILITY MODEL LOADED")
        print("Model:", self.model_path.name)
        print("Modulations:", MODULATIONS)
        print("Features:", len(self.features))

    def _prepare_input(self, features):

        if isinstance(features, Mapping):
            missing = set(self.features) - features.keys()

            if missing:
                raise ValueError(
                    f"Missing features: {sorted(missing)}"
                )

            values = [
                features[name] for name in self.features
            ]
        else:
            values = features

        row = np.asarray(values, dtype=np.float64)

        if row.ndim != 1 or row.size != len(self.features):
            raise ValueError(
                f"Expected {len(self.features)} features; "
                f"received shape {row.shape}."
            )

        if not np.all(np.isfinite(row)):
            raise ValueError("Features contain invalid values.")

        return row.reshape(1, -1)

    def predict_per(self, features):
        """Predict packet-error probability for each modulation."""

        row = self._prepare_input(features)
        predictions = {}

        for modulation in MODULATIONS:
            classifier = self.models[modulation][
                "packet_error_classifier"
            ]

            probabilities = classifier.predict_proba(row)

            per = probabilities[
                0, self.error_class_indices[modulation]
            ]

            predictions[modulation] = float(
                np.clip(per, 0.0, 1.0)
            )

        return predictions

    def predict_log10_ber(self, features):
        """Predict log10(BER), separately from PER."""

        row = self._prepare_input(features)
        predictions = {}

        for modulation in MODULATIONS:
            regressor = self.models[modulation].get(
                "log_ber_regressor"
            )

            if regressor is None:
                raise ReliabilityModelError(
                    f"No BER model for {modulation}."
                )

            predictions[modulation] = float(
                regressor.predict(row)[0]
            )

        return predictions
