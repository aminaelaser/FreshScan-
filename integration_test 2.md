# FreshScan – Integration Test Report

**Author role:** Amina – Integration, Testing & Documentation
**Session date:** 19 December 2026
**Continues from:** `batch2_handoff.md` (Batch 2 → Batch 3)

---

## 0. Bottom line

| Question | Answer |
|---|---|
| Does the backend code run, validate uploads and map errors correctly? | **Yes** – 20 automated tests pass, plus 16 live HTTP checks (§4). |
| Does the frontend lint and build? | **Yes** – 0 lint errors, production build succeeds. |
| Do the frontend and backend agree on the API contract? | **Yes** on field names, formats and size limits (§5). |
| Was the **real trained model** tested end-to-end? | **No.** `best_model.keras`, `cnn_model.py` and `preprocessing.py` were not in this session's uploads. |
| Was the frontend tested in a browser? | **No.** No browser was available in the test sandbox. Frontend findings come from code review and build/lint only. |
| Is PIL-vs-TF preprocessing parity (handoff issue #1) resolved? | **No – still open.** A ready-to-run test is provided (`tools/parity_test.py`) but needs the real model and real images. |

> **The system must not be described as "backend-ready" or "verified end-to-end" until the steps in §8 have been run with the real files and the results entered in §9.**
> The handoff said the same: *"Do not state the system is backend-ready until backend code and the parity test are provided."* Backend code is now provided; **the parity test has not been run on real data.**

No model accuracy figure in this report was measured here. Accuracy numbers elsewhere in the project documentation are **team-reported** (from `evaluation_report.txt`, per the handoff) and were not re-run.

---

## 1. Inputs received and missing

### Received this session
| File | Used for |
|---|---|
| `batch2_handoff.md` | Model contract, labels, split, open issues |
| `freshscan_backend.zip` | `main.py`, `prediction.py`, `test_api.py`, `requirements.txt`, `api_documentation.md` |
| `freshscan-frontend.zip` | React + Vite app (`Home.jsx`, `Result.jsx`, CSS, `dist/`, and `node_modules/`) |

### Mentioned in the handoff but NOT received now
The handoff describes earlier reports (evaluation report, training history, model summary PDF, etc.). **Only the handoff text itself was uploaded.** Everything cited from those reports in this project's documentation is therefore taken from the handoff summary, not from the original reports.

### Still missing (blocks real-model testing)
| Missing | Why it matters |
|---|---|
| `best_model.keras` | Needed for any real prediction. Backend returns `503` without it. |
| `cnn_model.py` | `prediction.py` imports `FRUIT_CLASSES`, `FRESHNESS_CLASSES` from it. |
| Fixed `preprocessing.py` | Backend imports `IMG_SIZE`, `load_and_prepare` from it. Handoff: the only copy seen was the **outdated** Batch 1 file. |
| `class_labels.json` | Source of truth for label order, but see finding **F2** – the backend does not read it. |
| Real test images / labels | Required for parity and end-to-end checks. |
| `train.py` | Needed to confirm the exact training preprocessing (resize method, `antialias`, order of `/255`). |

---

## 2. Test environment

| Item | Value |
|---|---|
| OS / sandbox | Linux (Ubuntu 24), no GPU, no browser |
| Python | 3.12.3 |
| FastAPI / Starlette | 0.168.3 / 1.11.1 |
| Pillow / NumPy | 13.0.0 / 2.5.4 |
| pytest / httpx | 9.2.0 / 0.29.0 |
| TensorFlow / Keras | 2.22.0 / 3.16.0 (handoff: model trained on TF 2.21.0 / Keras 3.15.1, and loads on 2.22 / 3.16) |
| Node / Vite | 22.24.0 / 8.4.4 |

### Stand-ins used (important)
Because the real artefacts were not supplied, live tests used:

* **Surrogate model** – a small **random-weight** Keras model with the *documented I/O contract*: input `image` `(None,160,160,3)`, dict outputs `fruit` (8, softmax) and `freshness` (3, softmax), `output_names == ['freshness','fruit']` (the same ordering the handoff reports for the real model).
* **Stub `cnn_model.py`** – class lists copied from the handoff.
* **Stub `preprocessing.py`** – reconstructed from `api_documentation.md` (RGB → PIL BILINEAR 160×160 → `/255`).
* **Synthetic images** – noise, checkerboard, gradient, blocks.

> These prove the **plumbing** (loading, key-based output decoding, validation, HTTP behaviour). They say **nothing** about prediction quality. Every "label" returned by the surrogate is meaningless.

Raw outputs are in `evidence/`.

---

## 3. Automated backend tests (`pytest`)

Command: `pytest -v` in the backend folder. Result file: `evidence/pytest_backend.txt`.

**Result: 20 passed, 1 skipped, 0 failed.**

| Group | Tests | Result |
|---|---|---|
| Mock model: health, valid upload (PNG/JPEG/BMP/WEBP), response structure and decoding, preprocessing equals the spec'd function, bad extension, bad content-type, GIF disguised as `.png`, random bytes, truncated image, empty file, missing field, oversize, inference exception → 500, wrong output size → 500 | 17 | Pass |
| Missing model: `/health` reports not loaded, `/predict` → 503, bad uploads still return 400/415 | 3 | Pass |
| Real model: `test_real_model_inference_structure` | 1 | **Skipped** (needs `best_model.keras`, `cnn_model.py`, `preprocessing.py`) |

**Interpretation limit:** the mock tests use a *copy* of `load_and_prepare` written inside `test_api.py`. They confirm the backend calls whatever function it is given and passes the result unchanged; they do **not** confirm that the team's real `preprocessing.py` matches training.

---

## 4. Live HTTP checks (real server, real HTTP, surrogate model)

Server: `uvicorn main:app --port 8000`, surrogate model loaded through the backend's real `load_model()` path (`compile=False`).

| # | Request | Expected | Observed | Status |
|---|---|---|---|---|
| 1 | `GET /health` | 200, `model_loaded: true` | 200, `model_loaded: true`, `model_file_found: true` | Pass |
| 2 | `POST /predict` JPEG | 200, 4 fields | 200, `fruit`, `fruit_confidence`, `freshness`, `freshness_confidence` | Pass |
| 3 | `POST /predict` PNG | 200 | 200 | Pass |
| 4 | GIF renamed `.png` | 415 | 415 `Unsupported image format 'GIF'` | Pass |
| 5 | `.txt` file | 415 | 415 | Pass |
| 6 | No `file` field | 422 | 422 (`detail` is a **list**) | Pass |
| 7 | CORS preflight, origin `http://localhost:5173` | allowed | 200, `access-control-allow-origin` echoed | Pass |
| 8 | CORS preflight, origin `http://localhost:4173` (`vite preview`) | allowed | **400 `Disallowed CORS origin`** | **Fail – see F3** |
| 9 | CORS preflight, origin `http://127.0.0.1:5173` | allowed | **400 `Disallowed CORS origin`** | **Fail – see F3** |
| 10 | Real `POST` with `Origin: http://localhost:5173` | CORS header present | `access-control-allow-origin: http://localhost:5173` | Pass |
| 11 | 11 MB upload | 413 | 413 `Maximum size is 10 MB` | Pass |
| 12 | RGBA PNG | 200 | 200 | Pass |
| 13 | Grayscale (`L`) PNG | 200 | 200 | Pass |
| 14 | Palette (`P`) PNG | 200 | 200 | Pass |
| 15 | Upper-case extension `T.JPG` | 200 | 200 | Pass |
| 16 | 1×1 pixel PNG | (design question) | 200 with a normal-looking prediction | **Observation – see F4** |

Additionally, `tools/e2e_smoke.py` was run against the live server with 5 synthetic images: **5 × HTTP 200**, median latency 72 ms, max 123 ms **on the tiny surrogate model** (not representative of the real 1.2 M-parameter model). Result: `evidence/e2e_SYNTHETIC_surrogate.csv`.

---

## 5. Frontend ↔ backend contract review

Static review of `Home.jsx` / `Result.jsx` against `main.py`. Build and lint were executed; the UI itself was **not** exercised in a browser.

| Item | Backend | Frontend | Match |
|---|---|---|---|
| Endpoint | `POST /predict` | `http://localhost:8000/predict` (hard-coded) | ✔ |
| Form field | `file` | `formData.append("file", image)` | ✔ |
| Response keys | `fruit`, `fruit_confidence`, `freshness`, `freshness_confidence` | reads exactly these four | ✔ |
| Confidence scale | 0–1 float | multiplied by 100, shown with 2 decimals, used as bar width | ✔ |
| Allowed types | JPEG, PNG, BMP, WEBP | `image/jpeg`, `image/png`, `image/bmp`, `image/webp` + `accept` attr | ✔ |
| Size limit | 10 MB | 10 MB (client-side pre-check) | ✔ |
| Error shape | `{"detail": "<string>"}`; `422` has a list | uses `data.detail` if string, else generic message | ✔ |
| Network failure | – | `TypeError` → "Cannot connect to FreshScan server…" | ✔ (but see F3) |
| Freshness classes | `Fresh`, `Semi-Fresh`, `Rotten` | UI map has the same three keys, with a fallback for unknown | ✔ |
| Disclaimer | – | "based on visual image analysis only and does not guarantee food safety" shown in every result | ✔ |
| Low-confidence handling | none | none | ✘ F4 |

Build/lint evidence: `evidence/frontend_lint_build.txt` – oxlint: 0 warnings, 0 errors; `vite build`: 19 modules, JS 227 kB (70.7 kB gzip), CSS 9 kB.

---

## 6. Preprocessing parity (handoff issue #1) – partial evidence only

The handoff reports the model was trained with `tf.image.resize`, while the backend contract uses PIL `Image.BILINEAR`. Using `tools/parity_test.py` on **synthetic** images (surrogate model) I measured the pixel-level difference between the two paths (0–1 scale):

| Synthetic image | Size | Mean \|pixel diff\| |
|---|---|---|
| Smooth gradient | 640×480 | 0.0008 |
| Random noise | 200×200 | 0.028 |
| Blocks | 320×240 | 0.048 |
| Random noise | 1600×1200 | 0.094 |
| Fine checkerboard | 1200×900 | 0.424 |

This is consistent with the handoff's 0.04–0.10 range and shows the paths **do differ**, mainly when large images with fine texture are down-sized (PIL's BILINEAR filter averages source pixels when shrinking; `tf.image.resize` by default does not). Real phone photos are large, so this is plausible to matter – **but its effect on real predictions is unmeasured.** The 100 % label agreement printed in that run is an artefact of the random surrogate (near-uniform outputs) and must be ignored.

**Status: OPEN – requires the real model and real images (§8, step 3).**

---

## 7. Findings

| ID | Severity | Status | Finding | Evidence | Recommendation |
|---|---|---|---|---|---|
| F1 | **High** | Open | Preprocessing parity between the API (PIL) and training (`tf.image.resize`) is unverified on real data. | §6 | Run `tools/parity_test.py`. If label agreement < 100 % or confidence shifts are material, make `load_and_prepare` use the **training** pipeline (and re-run `pytest`). |
| F2 | **High** | Open / blocked | Real-model run impossible: model, `cnn_model.py`, fixed `preprocessing.py` not supplied. Also, the backend takes class lists from `cnn_model.py`, **not** from `class_labels.json`; a divergence would silently mislabel predictions. | `prediction.py::_team_modules`; §1 | Add the files; run `tools/contract_check.py`, which asserts `cnn_model` lists == `class_labels.json` (verified to fail on a swapped order). |
| F3 | Medium | Open | CORS allow-list is only `localhost:3000` and `localhost:5173`. Opening the UI via `127.0.0.1`, via `vite preview` (4173), or if Vite auto-selects another port gives a CORS block, which the UI reports as "Cannot connect to FreshScan server" – misleading. | §4 #8, #9 | Set `FRESHSCAN_CORS_ORIGINS` to include the origin actually used, e.g. `http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173`; document in README (done). Optionally tell the user the UI error can also mean CORS. |
| F4 | Medium | Open | No handling of low-confidence or non-produce images. A 1×1 image returns a normal prediction; the UI shows two confidence bars without warning. Softmax confidence is uncalibrated (handoff). Forgetting `/255` yields confident wrong output (handoff) – guarded only by `contract_check.py`. | §4 #16; `Result.jsx` | Add a low-confidence message (threshold chosen from validation data, not guessed) and a minimum-size check; state in the UI that only 8 produce types are supported. |
| F5 | Medium | Open | Hero section shows 🍎 🥑 and the copy says "your fruits", but the model covers 8 classes (Banana, Bittermelon, Cucumber, Eggplant, Orange, Papaya, Pineapple, Tomato – including vegetables). Users may upload unsupported produce and get a confident but wrong answer. | `Home.jsx` | List supported produce in the UI; replace the apple/avocado icons. |
| F6 | Low | Open | `response.json()` is called before checking `response.ok`. A non-JSON error (e.g. a proxy HTML page) would show a raw parser message. *Code review only – not executed.* | `Home.jsx::analyzeImage` | Wrap in try/catch and fall back to a generic message by status code. |
| F7 | Low | Open | `Result.jsx` text goes beyond what the model can know: "Eating it is not recommended" (Rotten) and "better to use it soon" (Semi-Fresh). The disclaimer is present, but the copy reads as advice. | `Result.jsx` | Soften to descriptive wording ("predicted as…"), keep the disclaimer prominent. |
| F8 | Low | Open | Housekeeping: API URL hard-coded; page `<title>` is "freshscan-frontend"; unused template files (`App.css`, `hero.png`, `react.svg`, `vite.svg`, default `README.md`); the frontend zip contains `node_modules/` (≈ 68 MB) and `dist/`. | file listing | Use `import.meta.env.VITE_API_URL`; rename title; delete unused files; exclude `node_modules/` from submissions. |
| F9 | Low | Open | `requirements.txt` uses a TensorFlow range (`>=2.16,<3.0`). | file | For the final demo machine, record exact versions with `pip freeze` and keep the model's Keras 3 requirement. |
| F10 | Info | – | Docs: no "70/15/15" claim exists in the backend or frontend files. Project docs use the real split: **10,023 / 744 / 740**. | grep | – |

### Status of the handoff's open issues

| # | Handoff issue | Status after this session |
|---|---|---|
| 1 | HIGH – PIL vs TF resize parity | **Open** – test tool delivered, not yet run on real data (F1) |
| 2 | HIGH – fixed `preprocessing.py` not uploaded | **Open** – still missing (F2) |
| 3 | MEDIUM – `/255` pitfall, uncalibrated confidence, no non-produce rejection | **Open** – `contract_check.py` guards `/255`; no rejection/calibration (F4) |
| 4 | MEDIUM – docs must not say 70/15/15 | **Addressed** in README, this report, presentation |
| 5 | LOW – stale notebook, `fix_splits.py` reference, no `requirements.txt` | `requirements.txt` now exists for the backend; notebook / `fix_splits.py` are outside the uploaded files – **unchecked** |

---

## 8. Procedure to complete real-model integration

Place the missing files in the backend folder (layout in `README.md`), then:

```bash
# 0. install the extra dependency for the tools
pip install requests

# 1. Unit/API tests – the real-model test should now RUN instead of skip
cd backend
pytest -v

# 2. Contract check (label order, shapes, [0,1] range, output names)
python ../tools/contract_check.py --labels class_labels.json

# 3. Parity on REAL images from the held-out test split (≥ 200 images across all classes)
python ../tools/parity_test.py --images path/to/test_images --model outputs/best_model.keras --limit 200
#    -> if agreement < 1.0, switch load_and_prepare to the training pipeline and repeat steps 1–3

# 4. End-to-end smoke test through HTTP
uvicorn main:app --port 8000          # terminal A
python ../tools/e2e_smoke.py --images path/to/test_images --expected expected.csv   # terminal B

# 5. Browser walk-through (terminal C): cd frontend && npm install && npm run dev
#    follow demo_script.md, record result per image in §9
```

**Before step 3, open `train.py` and confirm `training_preprocess()` in `parity_test.py` is identical to the training pipeline** (resize method, `antialias`, order of `/255`). It is taken from the handoff, not from the code.

---

## 9. Real-model results (to be completed – do NOT fill with estimates)

| Check | Command | Result | Date / who |
|---|---|---|---|
| `pytest` real-model test runs (not skipped) | `pytest -v` | PENDING | |
| `contract_check.py` | see §8 | PENDING | |
| Parity: images compared | `parity_test.py` | PENDING | |
| Parity: mean \|pixel diff\| | | PENDING | |
| Parity: fruit label agreement | | PENDING | |
| Parity: freshness label agreement | | PENDING | |
| E2E: HTTP status counts | `e2e_smoke.py` | PENDING | |
| E2E: median latency (real model, demo machine) | | PENDING | |
| E2E: labelled-sample match (smoke only, not an evaluation) | | PENDING | |
| Browser: upload → result for ≥ 3 images, all four fields + disclaimer visible | manual | PENDING | |
| Browser: wrong file type, >10 MB, backend stopped | manual | PENDING | |

## 10. Exit criteria for "integration complete"

1. Real-model `pytest` test runs and passes.
2. `contract_check.py` exits 0 with the team's real files.
3. Parity either shows 100 % label agreement with negligible confidence shift, **or** the backend has been changed to the training pipeline and the test re-run.
4. `e2e_smoke.py` returns only HTTP 200 for valid images.
5. A browser walk-through is recorded in §9.
6. F3 (CORS origins) is resolved or documented; F4/F5 are fixed or listed as known limitations in the final report.

---

## 11. Reported (not re-run) model figures, for reference

From the handoff, **team-reported** on 740 held-out original test images: fruit accuracy 0.9905 (macro F1 0.9891); freshness accuracy 0.8662 (macro F1 0.8666; Semi-Fresh F1 0.8107); joint accuracy 0.8622. Some cells are tiny (e.g. Cucumber–Rotten 7, Papaya–Semi-Fresh 7), so per-class results for those are noisy. Integration testing did not reproduce these numbers.
