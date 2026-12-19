# FreshScan

FreshScan looks at one photo of a fruit or vegetable and predicts **what it is** and **how fresh it looks** (Fresh / Semi-Fresh / Rotten), with a confidence score for each answer.

It is a university project: a multi-output CNN (TensorFlow/Keras), a FastAPI backend and a React web interface.

> **Responsible-use note.** FreshScan is a *visual estimate from a photo*. It is **not** a food-safety test and must not be used to decide whether food is safe to eat.

---

## Project status

| Part | State |
|---|---|
| CNN model (training, evaluation) | Done by the ML team; figures below are **team-reported** |
| Backend API | Code complete; 20 automated tests pass (mock model) |
| Frontend | Builds and lints cleanly; not yet exercised in a browser by the integration session |
| End-to-end with the **real** model | **Not yet verified** – see [`integration_test.md`](integration_test.md) |

Open items that matter: preprocessing parity (PIL in the API vs `tf.image.resize` in training) is untested on real images, and the real model / `cnn_model.py` / fixed `preprocessing.py` were not available to the integration session.

---

## What it recognises

| Task | Classes (index order) |
|---|---|
| Fruit / vegetable type (8) | Banana, Bittermelon, Cucumber, Eggplant, Orange, Papaya, Pineapple, Tomato |
| Freshness (3) | Fresh, Semi-Fresh, Rotten |

Anything else (apple, avocado, a person, a car…) is **out of scope**; the model has no "unknown" class and will still return one of the eight.

---

## Architecture

```
 Browser (React + Vite, :5173)
      │  POST /predict   multipart/form-data, field "file"
      ▼
 FastAPI backend (:8000)
      │  1. validate (extension, content-type, real image format, ≤ 10 MB)
      │  2. preprocess  → RGB, 160×160, float32 in [0,1]
      │  3. FreshScan_CNN (best_model.keras) → two softmax heads
      │  4. decode argmax with the class lists
      ▼
 JSON  { fruit, fruit_confidence, freshness, freshness_confidence }
```

### Model contract (from the saved model, per the ML handoff)

* Name `FreshScan_CNN`, 1,225,259 parameters, 4 conv blocks (32/64/128/256) → global average pooling → shared Dense(128) → two heads.
* Input: `image`, shape `(None, 160, 160, 3)`, float32, **RGB in [0, 1]**. There is **no rescaling layer inside the model** – the caller must divide by 255.
* Output: a **dict** with keys `fruit` (8) and `freshness` (3). Always read outputs **by key**; `output_names` order is `['freshness', 'fruit']`.
* Saved as `.keras` (Keras 3 only). Trained with TF 2.21.0 / Keras 3.15.1; verified to load on TF 2.22 / Keras 3.16.

---

## Repository layout

Files marked **★** were *not* available to the integration session and must be added by the ML team.

```
freshscan/
├── README.md
├── integration_test.md
├── demo_script.md
├── presentation.pptx
├── backend/
│   ├── main.py                  FastAPI app, validation, error mapping
│   ├── prediction.py            model loading + inference
│   ├── test_api.py              pytest suite
│   ├── api_documentation.md     endpoint reference
│   ├── requirements.txt
│   ├── cnn_model.py          ★  FRUIT_CLASSES, FRESHNESS_CLASSES
│   ├── preprocessing.py      ★  IMG_SIZE, load_and_prepare()  (the FIXED version)
│   ├── class_labels.json     ★
│   └── outputs/best_model.keras ★
├── frontend/                    React + Vite  (do not commit node_modules/)
├── tools/
│   ├── contract_check.py        label order / shapes / [0,1] range / output names
│   ├── parity_test.py           PIL vs tf.image.resize on real images
│   └── e2e_smoke.py             HTTP smoke test with real images
└── evidence/                    raw outputs of the tests run so far
```

---

## Quick start

### 1. Backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate            # Windows      (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

* API docs (Swagger): <http://localhost:8000/docs>
* Health: <http://localhost:8000/health> → `model_loaded` must be `true`.
* If the model file is absent the server still starts and `/predict` returns **503** until it is provided.

| Environment variable | Default | Meaning |
|---|---|---|
| `FRESHSCAN_MODEL_PATH` | `outputs/best_model.keras` | Model file |
| `FRESHSCAN_MAX_UPLOAD_MB` | `10` | Upload limit |
| `FRESHSCAN_CORS_ORIGINS` | `http://localhost:3000,http://localhost:5173` | Allowed web origins (comma-separated) |

### 2. Frontend

```bash
cd frontend
npm install
npm run dev                      # opens on http://localhost:5173
```

Open it as **`http://localhost:5173`** (see Troubleshooting). The API address is currently hard-coded in `src/Home.jsx` as `http://localhost:8000/predict`.

### 3. Try the API without the UI

```bash
curl -X POST http://localhost:8000/predict -F "file=@banana.jpg"
```

```json
{ "fruit": "<class>", "fruit_confidence": 0.0, "freshness": "<class>", "freshness_confidence": 0.0 }
```

(The values above only show the format.) Confidences are 0–1 floats. Full reference and error codes: [`backend/api_documentation.md`](backend/api_documentation.md).

---

## Testing

```bash
cd backend && pytest -v                                     # API tests (real-model test auto-skips if files are missing)
python ../tools/contract_check.py --labels class_labels.json   # needs the real model + team files
python ../tools/parity_test.py --images <test_images> --limit 200
python ../tools/e2e_smoke.py   --images <test_images>
```

What has actually been run, with results and limitations, is in [`integration_test.md`](integration_test.md). In short: **20 backend tests pass (1 real-model test skipped), frontend lint/build are clean, live HTTP checks passed against a random-weight stand-in model; nothing has yet been measured with the real model.**

---

## Data and training (team-reported)

* 14,120 images remained after removing 40 exact duplicates.
* Split actually used: **train 10,023 / validation 744 / test 740** (≈ 87 % / 6.5 % / 6.4 % of the 11,507 images used; 2,613 images were not used – see `split_summary.csv`). The split is grouped by filename to avoid near-copies of the same photo landing in different sets, and validation/test contain original images only. *(This is not a 70/15/15 split.)*
* Loss: sparse categorical cross-entropy on each head (weights 1 : 1); Adam, lr 1e-3, batch 32, early stopping (patience 8) + ReduceLROnPlateau; stopped after 31 epochs, best epoch 23.

## Reported performance (team-reported, 740 original test images; **not re-run by integration**)

| Metric | Fruit type | Freshness |
|---|---|---|
| Accuracy | 0.9905 | 0.8662 |
| Macro F1 | 0.9891 | 0.8666 |

Joint (both correct): 0.8622. Weakest class: Semi-Fresh (F1 0.8107). Some confusion-matrix cells are tiny (e.g. Cucumber–Rotten 7 images, Papaya–Semi-Fresh 7), so per-class numbers there are noisy.

---

## Known limitations

1. **Not food-safety advice.** Freshness is judged from appearance only.
2. **Eight classes only.** There is no "not produce / unknown" class and no input rejection; a 1×1 image or a photo of something else still gets a prediction.
3. **Confidence is not calibrated.** A high softmax value does not mean a proportionally high chance of being correct, and there is no low-confidence warning yet.
4. **Freshness is the weaker head** (≈ 87 % accuracy; "Semi-Fresh" is the hardest class, being a continuum between Fresh and Rotten).
5. **Preprocessing parity unverified** on real images (API uses PIL; training reportedly used `tf.image.resize`).
6. Results come from one dataset's photo conditions; different lighting, backgrounds or cameras may perform worse. Not tested here.
7. Frontend wording for results ("Eating it is not recommended") is stronger than the model can justify; see `integration_test.md` finding F7.

---

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| UI says "Cannot connect to FreshScan server" | Backend not running **or** CORS blocking the page's origin. The backend only allows `localhost:3000` and `localhost:5173` by default; if you opened `http://127.0.0.1:5173`, used `vite preview` (port 4173) or Vite chose another port, set `FRESHSCAN_CORS_ORIGINS`, e.g. `set FRESHSCAN_CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173` (Windows) / `export …` (Linux/macOS). |
| `/predict` returns 503 "model file not found" | Put `best_model.keras` in `backend/outputs/` or set `FRESHSCAN_MODEL_PATH`. |
| 503 "Could not import cnn_model.py / preprocessing.py" | Copy both files next to `main.py` (rename `preprocessing-1.py` → `preprocessing.py`; Python cannot import a hyphenated name). |
| Model fails to load | `.keras` needs Keras 3 (TensorFlow ≥ 2.16). Use the TensorFlow version that trained/verified it (2.21–2.22). |
| Very confident but obviously wrong answers | Check the preprocessing divides by 255 (`contract_check.py` tests this). |
| 415 for a file that "is an image" | Only JPEG, PNG, BMP, WEBP are accepted; the backend checks the *real* format, not only the extension. |
| Upload rejected as too large | Limit is 10 MB (`FRESHSCAN_MAX_UPLOAD_MB`). |

---

## Team and roles

* **Integration, Testing & Documentation:** Amina
* ML model / backend / frontend: *(add names and roles of the other team members)*

## Acknowledgements

*(Add dataset source and licence here – the dataset provenance was not part of the files available to the integration session.)*
