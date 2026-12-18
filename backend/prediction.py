"""
FreshScan backend - prediction logic.

Loads the trained Keras model (best_model.keras, produced by train.py) and runs
inference using the SAME preprocessing and class lists as the training code.

Requires these files from the team in the same folder:
    cnn_model.py      -> FRUIT_CLASSES, FRESHNESS_CLASSES (and any custom layers)
    preprocessing.py  -> IMG_SIZE, load_and_prepare()

TensorFlow and the team's modules are imported lazily so the API can start
(and report a clear error) even when the model or those files are missing.
"""
from __future__ import annotations

import io
import logging
import os
import threading
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger("freshscan.prediction")

BACKEND_DIR = Path(__file__).resolve().parent
# train.py saves the best checkpoint to <out_dir>/best_model.keras (default out_dir="outputs").
DEFAULT_MODEL_PATH = BACKEND_DIR / "outputs" / "best_model.keras"


def get_model_path() -> Path:
    """Model location: env var FRESHSCAN_MODEL_PATH, else outputs/best_model.keras."""
    custom = os.environ.get("FRESHSCAN_MODEL_PATH")
    return Path(custom).expanduser() if custom else DEFAULT_MODEL_PATH


# ----------------------------------------------------------------------------- errors
class BackendError(Exception):
    """Base class for all backend errors."""


class InvalidImageError(BackendError):
    """Uploaded bytes could not be decoded as an image."""


class ModelUnavailableError(BackendError):
    """The model cannot be used right now (missing file / failed to load)."""


class ModelNotFoundError(ModelUnavailableError):
    """The model file does not exist."""


class ModelLoadError(ModelUnavailableError):
    """The model file exists but could not be loaded."""


class PredictionError(BackendError):
    """Inference failed or returned an unexpected output."""


# ----------------------------------------------------------------------------- model
_model = None
_load_lock = threading.Lock()
_predict_lock = threading.Lock()


def is_model_loaded() -> bool:
    return _model is not None


def _team_modules():
    """Import the team's modules (lazy). Returns (FRUIT_CLASSES, FRESHNESS_CLASSES, IMG_SIZE, load_and_prepare)."""
    try:
        from cnn_model import FRUIT_CLASSES, FRESHNESS_CLASSES
        from preprocessing import IMG_SIZE, load_and_prepare
    except ImportError as exc:
        raise ModelLoadError(
            f"Could not import cnn_model.py / preprocessing.py ({exc}). "
            "Copy both files next to main.py."
        ) from exc
    return list(FRUIT_CLASSES), list(FRESHNESS_CLASSES), IMG_SIZE, load_and_prepare


def load_model():
    """Load the trained model once and cache it. Raises ModelNotFoundError / ModelLoadError."""
    global _model
    with _load_lock:
        if _model is not None:
            return _model

        path = get_model_path()
        if not path.is_file():
            raise ModelNotFoundError(
                f"Trained model file not found: {path}. Place best_model.keras there "
                "or set FRESHSCAN_MODEL_PATH."
            )
        try:
            import tensorflow as tf
            import cnn_model  # noqa: F401  (makes sure any custom layers are registered)
        except ImportError as exc:
            raise ModelLoadError(f"Missing dependency while loading the model: {exc}") from exc

        try:
            model = tf.keras.models.load_model(path, compile=False)
        except Exception as exc:  # noqa: BLE001 - any Keras error means "cannot load"
            raise ModelLoadError(f"Failed to load model '{path}': {exc}") from exc

        _check_model(model)
        _model = model
        logger.info("Model loaded from %s", path)
        return _model


def _check_model(model) -> None:
    """Sanity checks that the loaded model matches what the training code produces."""
    names = getattr(model, "output_names", None)
    if names and set(names) != {"fruit", "freshness"}:
        raise ModelLoadError(f"Unexpected model outputs {list(names)}; expected 'fruit' and 'freshness'.")
    _, _, img_size, _ = _team_modules()
    shape = getattr(model, "input_shape", None)
    if isinstance(shape, tuple) and tuple(shape[1:]) != (img_size, img_size, 3):
        raise ModelLoadError(f"Model input shape {shape} does not match ({img_size}, {img_size}, 3).")


# ------------------------------------------------------------------------ inference
def _as_output_dict(out, model) -> dict:
    if isinstance(out, dict):
        return out
    names = getattr(model, "output_names", None) or ["fruit", "freshness"]
    return dict(zip(names, out))


def predict_image(data: bytes) -> dict:
    """Run the full pipeline on raw image bytes and return the prediction dict."""
    model = load_model()
    fruit_classes, freshness_classes, img_size, load_and_prepare = _team_modules()

    # Exact training preprocessing: RGB -> resize BILINEAR -> float32 / 255.
    try:
        arr = load_and_prepare(io.BytesIO(data))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImageError(f"Could not read the image: {exc}") from exc

    img_batch = np.expand_dims(np.asarray(arr, dtype="float32"), axis=0)  # (1, H, W, 3)
    if img_batch.shape != (1, img_size, img_size, 3):
        raise PredictionError(f"Unexpected preprocessed shape {img_batch.shape}.")

    try:
        with _predict_lock:
            out = _as_output_dict(model.predict(img_batch, verbose=0), model)
        fruit_probs = np.asarray(out["fruit"])[0]
        fresh_probs = np.asarray(out["freshness"])[0]
    except Exception as exc:  # noqa: BLE001
        raise PredictionError(f"Model inference failed: {exc}") from exc

    if len(fruit_probs) != len(fruit_classes) or len(fresh_probs) != len(freshness_classes):
        raise PredictionError(
            f"Model output sizes ({len(fruit_probs)}, {len(fresh_probs)}) do not match the class lists "
            f"({len(fruit_classes)}, {len(freshness_classes)})."
        )

    fi = int(np.argmax(fruit_probs))
    si = int(np.argmax(fresh_probs))
    return {
        "fruit": fruit_classes[fi],
        "fruit_confidence": float(fruit_probs[fi]),
        "freshness": freshness_classes[si],
        "freshness_confidence": float(fresh_probs[si]),
    }
