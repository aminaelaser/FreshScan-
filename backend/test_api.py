"""
FreshScan backend tests.   Run:  pytest -v

Section 1 - MOCK tests: use a FAKE model and fake copies of cnn_model / preprocessing
            (class lists and load_and_prepare copied from the project spec). They verify the API
            logic (validation, preprocessing, decoding, error handling). They say NOTHING about
            the accuracy of the real model.
Section 2 - MISSING MODEL tests: no model file available.
Section 3 - REAL MODEL tests: run only if best_model.keras, TensorFlow, cnn_model.py and
            preprocessing.py are all available; otherwise they are skipped.
"""
import importlib.util
import io
import sys
import types

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main
import prediction

client = TestClient(main.app)  # no 'with' -> startup model loading is not triggered

FRUITS = ["Banana", "Bittermelon", "Cucumber", "Eggplant", "Orange", "Papaya", "Pineapple", "Tomato"]
FRESH = ["Fresh", "Semi-Fresh", "Rotten"]


def make_image(fmt="PNG", size=(300, 200), color=(200, 180, 20)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


def post(data, name="img.png", ctype="image/png"):
    return client.post("/predict", files={"file": (name, data, ctype)})


@pytest.fixture(autouse=True)
def reset_model(monkeypatch):
    monkeypatch.setattr(prediction, "_model", None)


# ======================================================================= 1. MOCK TESTS
class FakeModel:
    """Fake model: fruit -> index 3 (Eggplant, 0.8), freshness -> index 1 (Semi-Fresh, 0.6)."""
    output_names = ["fruit", "freshness"]

    def __init__(self):
        self.last_batch = None

    def predict(self, batch, verbose=0):
        self.last_batch = batch
        fruit = np.full((1, 8), 0.2 / 7, dtype="float32"); fruit[0, 3] = 0.8
        fresh = np.full((1, 3), 0.2, dtype="float32"); fresh[0, 1] = 0.6
        return {"fruit": fruit, "freshness": fresh}


def _load_and_prepare(path_or_file, size=160):  # copy of the spec'd function
    with Image.open(path_or_file) as im:
        im = im.convert("RGB").resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype="float32") / 255.0


@pytest.fixture
def mock_backend(monkeypatch):
    cnn = types.ModuleType("cnn_model")
    cnn.FRUIT_CLASSES, cnn.FRESHNESS_CLASSES = FRUITS, FRESH
    prep = types.ModuleType("preprocessing")
    prep.IMG_SIZE, prep.load_and_prepare = 160, _load_and_prepare
    monkeypatch.setitem(sys.modules, "cnn_model", cnn)
    monkeypatch.setitem(sys.modules, "preprocessing", prep)
    fake = FakeModel()
    monkeypatch.setattr(prediction, "_model", fake)
    return fake


def test_mock_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert set(body) == {"status", "model_loaded", "model_file_found", "model_path"}


@pytest.mark.parametrize("fmt,name,ctype", [
    ("PNG", "a.png", "image/png"), ("JPEG", "a.jpg", "image/jpeg"),
    ("BMP", "a.bmp", "image/bmp"), ("WEBP", "a.webp", "image/webp")])
def test_mock_valid_upload(mock_backend, fmt, name, ctype):
    r = post(make_image(fmt), name, ctype)
    assert r.status_code == 200, r.text


def test_mock_response_structure_and_decoding(mock_backend):
    body = post(make_image()).json()
    assert set(body) == {"fruit", "freshness", "fruit_confidence", "freshness_confidence"}
    assert body["fruit"] == "Eggplant" and body["freshness"] == "Semi-Fresh"  # index 3 / 1 in exact class lists
    assert body["fruit_confidence"] == pytest.approx(0.8)
    assert body["freshness_confidence"] == pytest.approx(0.6)
    assert isinstance(body["fruit_confidence"], float)


def test_mock_preprocessing_matches_training(mock_backend):
    data = make_image("JPEG", size=(321, 123), color=(10, 200, 90))
    post(data, "x.jpg", "image/jpeg")
    expected = _load_and_prepare(io.BytesIO(data))[None]
    b = mock_backend.last_batch
    assert b.shape == (1, 160, 160, 3) and b.dtype == np.float32
    assert 0.0 <= b.min() and b.max() <= 1.0
    np.testing.assert_array_equal(b, expected)


def test_mock_invalid_extension(mock_backend):
    r = post(b"hello", "notes.txt", "text/plain")
    assert r.status_code == 415


def test_mock_non_image_content_type(mock_backend):
    assert post(make_image(), "a.png", "application/pdf").status_code == 415


def test_mock_valid_extension_but_unsupported_format(mock_backend):
    r = post(make_image("GIF"), "a.png", "image/png")
    assert r.status_code == 415


def test_mock_corrupted_random_bytes(mock_backend):
    assert post(b"\x00\x01garbage" * 50, "bad.jpg", "image/jpeg").status_code == 400


def test_mock_corrupted_truncated_image(mock_backend):
    data = make_image("PNG", size=(200, 200))
    assert post(data[: len(data) // 2], "cut.png", "image/png").status_code == 400


def test_mock_empty_file(mock_backend):
    assert post(b"", "e.png", "image/png").status_code == 400


def test_mock_missing_file_field(mock_backend):
    assert client.post("/predict").status_code == 422


def test_mock_file_too_large(mock_backend, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 100)
    assert post(make_image()).status_code == 413


def test_mock_inference_exception_returns_500(mock_backend):
    def boom(batch, verbose=0):
        raise RuntimeError("boom")
    mock_backend.predict = boom
    assert post(make_image()).status_code == 500


def test_mock_wrong_output_size_returns_500(mock_backend):
    mock_backend.predict = lambda b, verbose=0: {"fruit": np.ones((1, 5)), "freshness": np.ones((1, 3))}
    assert post(make_image()).status_code == 500


# ============================================================ 2. MISSING MODEL TESTS
def test_missing_model_health(monkeypatch, tmp_path):
    monkeypatch.setenv("FRESHSCAN_MODEL_PATH", str(tmp_path / "nope.keras"))
    body = client.get("/health").json()
    assert body["model_loaded"] is False and body["model_file_found"] is False


def test_missing_model_predict_returns_503(monkeypatch, tmp_path):
    monkeypatch.setenv("FRESHSCAN_MODEL_PATH", str(tmp_path / "nope.keras"))
    r = post(make_image())
    assert r.status_code == 503
    assert "not found" in r.json()["detail"].lower()


def test_missing_model_does_not_hide_bad_upload_errors(monkeypatch, tmp_path):
    monkeypatch.setenv("FRESHSCAN_MODEL_PATH", str(tmp_path / "nope.keras"))
    assert post(b"garbage", "bad.jpg", "image/jpeg").status_code == 400
    assert post(b"x", "a.txt", "text/plain").status_code == 415


# ============================================================ 3. REAL MODEL TESTS
def _real_model_available():
    try:
        return (prediction.get_model_path().is_file()
                and all(importlib.util.find_spec(m) for m in ("tensorflow", "cnn_model", "preprocessing")))
    except (ImportError, ValueError):
        return False


@pytest.mark.skipif(not _real_model_available(),
                    reason="needs best_model.keras + TensorFlow + cnn_model.py + preprocessing.py")
def test_real_model_inference_structure():
    """Checks structure/validity only (NOT accuracy) of real inference on a synthetic image."""
    from cnn_model import FRUIT_CLASSES, FRESHNESS_CLASSES
    r = post(make_image("JPEG", size=(224, 224)), "x.jpg", "image/jpeg")
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["fruit"] in FRUIT_CLASSES and b["freshness"] in FRESHNESS_CLASSES
    assert 0.0 <= b["fruit_confidence"] <= 1.0 and 0.0 <= b["freshness_confidence"] <= 1.0
    assert b["fruit_confidence"] >= 1 / len(FRUIT_CLASSES)      # argmax of a softmax
    assert b["freshness_confidence"] >= 1 / len(FRESHNESS_CLASSES)
