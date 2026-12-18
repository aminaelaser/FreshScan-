# FreshScan – Backend API Documentation

## 1. Overview
FastAPI backend for FreshScan. It receives a fruit/vegetable image, preprocesses it exactly like training
(`preprocessing.load_and_prepare`: RGB → resize 160×160 `Image.BILINEAR` → float32 / 255.0 → batch `(1,160,160,3)`),
runs the trained multi-output CNN and returns the fruit type and freshness with confidence scores.
Class lists (`FRUIT_CLASSES`, `FRESHNESS_CLASSES`) are imported from `cnn_model.py` and never redefined.

| File | Purpose |
|---|---|
| `main.py` | FastAPI app, endpoints, upload validation, error mapping |
| `prediction.py` | Model loading, preprocessing call, inference, decoding |
| `test_api.py` | Tests (mock / missing-model / real-model sections) |

## 2. Required files from the team (same folder as `main.py`)
- `cnn_model.py` – must define `FRUIT_CLASSES` and `FRESHNESS_CLASSES` (and any custom layers).
- `preprocessing.py` – must define `IMG_SIZE` and `load_and_prepare()`. (If saved as `preprocessing-1.py`, rename it; python cannot import a name with `-`.)
- Trained model: `outputs/best_model.keras` (created by `train.py`). To use another location set `FRESHSCAN_MODEL_PATH`.

> `cnn_model.get_model()` only builds an untrained architecture. The backend never uses it for predictions; it only loads the trained `.keras` file.

## 3. Installation
```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```
Use the same TensorFlow version that trained the model (Colab: `print(tf.__version__)`).

## 4. Run
```bash
uvicorn main:app --reload --port 8000
```
Interactive docs: http://localhost:8000/docs

Optional environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `FRESHSCAN_MODEL_PATH` | `outputs/best_model.keras` | Model file |
| `FRESHSCAN_MAX_UPLOAD_MB` | `10` | Max upload size |
| `FRESHSCAN_CORS_ORIGINS` | `http://localhost:3000,http://localhost:5173` | Allowed React origins (comma separated) |

The server starts even if the model is missing; `/predict` then returns `503` until the file is provided.
The model is loaded at startup, or on the first request after the file appears.

## 5. Endpoints

### GET `/health`
```json
{ "status": "ok", "model_loaded": true, "model_file_found": true, "model_path": "/path/outputs/best_model.keras" }
```

### POST `/predict`
`multipart/form-data` with one field named **`file`** (JPG/JPEG, PNG, BMP, WEBP; max 10 MB).

```bash
curl -X POST http://localhost:8000/predict -F "file=@banana.jpg"
```
React:
```js
const fd = new FormData(); fd.append("file", imageFile);
const res = await fetch("http://localhost:8000/predict", { method: "POST", body: fd });
const data = await res.json();
```

**Success `200`** (values below are only an example of the format; real values come from the model):
```json
{ "fruit": "Banana", "fruit_confidence": 0.96, "freshness": "Semi-Fresh", "freshness_confidence": 0.91 }
```

## 6. Error responses
All errors: `{ "detail": "message" }`

| Code | Cause |
|---|---|
| 400 | Empty file, corrupted file, or not a readable image |
| 413 | File larger than the limit |
| 415 | Unsupported extension/content-type/image format |
| 422 | `file` field missing in the request |
| 500 | Inference failed or model output does not match class lists |
| 503 | Model file missing, cannot be loaded, or `cnn_model.py`/`preprocessing.py` not importable |

## 7. Tests
```bash
pytest -v
```
- **Mock tests**: fake model + fake copies of the class lists / preprocessing. They validate API behaviour only, **not** model accuracy.
- **Missing-model tests**: confirm clean `503` handling.
- **Real-model test**: runs automatically only when `best_model.keras`, TensorFlow, `cnn_model.py` and `preprocessing.py` are present; otherwise it is skipped. It checks response validity, not accuracy.
