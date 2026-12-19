"""Tests for the light (TFLite) deployment mode. Run: pytest test_deployment.py -v"""
import io
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import prediction

TFLITE = Path(__file__).parent / "outputs" / "best_model.tflite"
pytestmark = pytest.mark.skipif(not TFLITE.is_file(), reason="best_model.tflite not present")


@pytest.fixture()
def lite_client(monkeypatch):
    monkeypatch.setenv("FRESHSCAN_MODEL_PATH", "outputs/best_model.tflite")
    monkeypatch.setattr(prediction, "_model", None)
    import main
    return TestClient(main.app)


def _img(fmt="PNG", color=(210, 170, 20)):
    b = io.BytesIO()
    Image.new("RGB", (320, 240), color).save(b, format=fmt)
    return b.getvalue()


def test_relative_path_resolves_to_backend_dir(monkeypatch):
    monkeypatch.setenv("FRESHSCAN_MODEL_PATH", "outputs/best_model.tflite")
    assert prediction.get_model_path() == prediction.BACKEND_DIR / "outputs" / "best_model.tflite"


def test_health_and_predict_without_tensorflow(lite_client):
    r = lite_client.post("/predict", files={"file": ("a.png", _img(), "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["fruit"] in prediction.LITE_FRUIT_CLASSES
    assert body["freshness"] in prediction.LITE_FRESHNESS_CLASSES
    assert 0 <= body["fruit_confidence"] <= 1 and 0 <= body["freshness_confidence"] <= 1
    h = lite_client.get("/health").json()
    assert h["model_loaded"] is True and h["model_file_found"] is True


def test_bad_upload_still_rejected(lite_client):
    r = lite_client.post("/predict", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_lite_constants_match_training_code():
    pytest.importorskip("tensorflow")
    import cnn_model
    assert prediction.LITE_FRUIT_CLASSES == list(cnn_model.FRUIT_CLASSES)
    assert prediction.LITE_FRESHNESS_CLASSES == list(cnn_model.FRESHNESS_CLASSES)
    assert prediction.LITE_IMG_SIZE == cnn_model.IMG_SIZE


def test_tflite_matches_keras_on_random_images(monkeypatch):
    tf = pytest.importorskip("tensorflow")
    keras_path = Path(__file__).parent / "outputs" / "best_model.keras"
    if not keras_path.is_file():
        pytest.skip("best_model.keras not present")
    monkeypatch.setenv("FRESHSCAN_MODEL_PATH", "outputs/best_model.tflite")
    monkeypatch.setattr(prediction, "_model", None)
    lite = prediction.load_model()
    keras = tf.keras.models.load_model(keras_path, compile=False)
    rng = np.random.default_rng(1)
    for _ in range(20):
        x = rng.random((1, 160, 160, 3), dtype=np.float32)
        a = lite.predict(x)
        b = keras.predict(x, verbose=0)
        b = b if isinstance(b, dict) else dict(zip(keras.output_names, b))
        for k in ("fruit", "freshness"):
            assert a[k].argmax() == b[k].argmax()
            assert np.abs(a[k] - b[k]).max() < 1e-4
