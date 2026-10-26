"""Loading, validating and serving the trained XGBoost model and its metadata."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.config import METADATA_PATH, MODEL_PATH
from src.features import STUDENT_A_MODEL_FEATURES

logger = logging.getLogger(__name__)

DEFAULT_METADATA: dict[str, Any] = {
    "target": "Asset Performance Index",
    "algorithm": "XGBoost Regressor",
    "forecast_horizon": 7,
    "features": STUDENT_A_MODEL_FEATURES,
    "feature_importance": {},
    "evaluation_metrics": {},
}

DEFAULT_TARGET_DESCRIPTION = (
    "Continuous composite index (0-100) reflecting 20-day return momentum, trend strength, "
    "trading volume participation, and price stability, forecasted 7 days into the future (t+7)."
)


class ModelArtifactError(RuntimeError):
    """Raised when the model artefact is missing or inconsistent with the service contract."""


class ModelStore:
    """Thread-safe, lazily loaded holder for the model and its metadata."""

    def __init__(self, model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH) -> None:
        self.model_path = model_path
        self.metadata_path = metadata_path
        self._model: Any = None
        self._metadata: dict[str, Any] | None = None
        self._lock = threading.Lock()

    # -- loading -----------------------------------------------------------------------------------------------
    def load(self) -> None:
        """Load and validate the artefacts; raises ``ModelArtifactError`` if they are unusable."""
        with self._lock:
            if not self.model_path.exists():
                raise ModelArtifactError(f"Model artefact not found at {self.model_path}")
            model = joblib.load(self.model_path)
            n_features = getattr(model, "n_features_in_", None)
            if n_features != len(STUDENT_A_MODEL_FEATURES):
                raise ModelArtifactError(
                    f"Model expects {n_features} features but the service provides {len(STUDENT_A_MODEL_FEATURES)}"
                )
            names = getattr(model, "feature_names_in_", None)
            if names is not None and list(names) != STUDENT_A_MODEL_FEATURES:
                raise ModelArtifactError(f"Model feature order {list(names)} != {STUDENT_A_MODEL_FEATURES}")
            self._model = model
            self._metadata = self._read_metadata()
            logger.info("Model and metadata loaded from %s", self.model_path.parent)

    def _read_metadata(self) -> dict[str, Any]:
        if not self.metadata_path.exists():
            logger.warning("Metadata file %s not found; serving defaults", self.metadata_path)
            return dict(DEFAULT_METADATA)
        with open(self.metadata_path, encoding="utf-8") as handle:
            meta: dict[str, Any] = json.load(handle)
        declared = meta.get("features")
        if declared is not None and list(declared) != STUDENT_A_MODEL_FEATURES:
            raise ModelArtifactError(f"metadata.json features {declared} != {STUDENT_A_MODEL_FEATURES}")
        return meta

    @property
    def is_ready(self) -> bool:
        """True once the model has been loaded and validated (attempts a lazy load)."""
        if self._model is None:
            try:
                self.load()
            except (ModelArtifactError, OSError, ValueError) as exc:
                logger.error("Model not ready: %s", exc)
                return False
        return self._model is not None

    # -- use ---------------------------------------------------------------------------------------------------
    def predict(self, features: pd.DataFrame) -> float:
        """Predict the Asset Performance Index for a single-row feature frame (NaN allowed)."""
        if not self.is_ready:
            raise ModelArtifactError("Model unavailable")
        return float(self._model.predict(features[STUDENT_A_MODEL_FEATURES])[0])

    def metadata(self) -> dict[str, Any]:
        """Return metadata (falls back to defaults if the metadata file is unavailable)."""
        if self._metadata is None:
            try:
                self._metadata = self._read_metadata()
            except (ModelArtifactError, OSError, ValueError) as exc:
                logger.error("Metadata unavailable: %s", exc)
                self._metadata = dict(DEFAULT_METADATA)
        return self._metadata


_store = ModelStore()


def get_store() -> ModelStore:
    """FastAPI dependency returning the process-wide store (override in tests)."""
    return _store
