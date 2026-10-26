"""Model artefact validation."""

from __future__ import annotations

import json
import shutil

import pytest

from app.config import METADATA_PATH, MODEL_PATH
from app.services.model_store import ModelArtifactError, ModelStore


def test_real_artefacts_load_and_agree():
    store = ModelStore()
    store.load()
    assert store.is_ready
    meta = store.metadata()
    assert meta["features"] == ["Return20", "TrendStrength", "RelativeVolume", "Volatility20"]
    assert meta["evaluation_metrics"]


def test_missing_model_raises_and_is_not_ready(tmp_path):
    store = ModelStore(tmp_path / "nope.joblib", METADATA_PATH)
    with pytest.raises(ModelArtifactError):
        store.load()
    assert store.is_ready is False
    with pytest.raises(ModelArtifactError):
        store.predict(None)


def test_missing_metadata_falls_back_to_defaults(tmp_path):
    shutil.copy(MODEL_PATH, tmp_path / "m.joblib")
    store = ModelStore(tmp_path / "m.joblib", tmp_path / "absent.json")
    assert store.is_ready
    assert store.metadata()["target"] == "Asset Performance Index"


def test_metadata_with_wrong_feature_order_is_rejected(tmp_path):
    shutil.copy(MODEL_PATH, tmp_path / "m.joblib")
    (tmp_path / "meta.json").write_text(json.dumps({"features": ["Volatility20", "Return20"]}))
    store = ModelStore(tmp_path / "m.joblib", tmp_path / "meta.json")
    with pytest.raises(ModelArtifactError, match="features"):
        store.load()
    assert store.metadata()["target"] == "Asset Performance Index"  # still served from defaults


def test_non_model_artefact_is_rejected(tmp_path):
    import joblib

    joblib.dump({"not": "a model"}, tmp_path / "bad.joblib")
    store = ModelStore(tmp_path / "bad.joblib", METADATA_PATH)
    with pytest.raises(ModelArtifactError):
        store.load()
