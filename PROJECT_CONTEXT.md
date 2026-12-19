# FreshScan – Project context for AI assistants

Paste this file (or the repo link) into any AI chat to continue the work. Read it fully before suggesting changes.

Repo: https://github.com/aminaelaser/FreshScan-
Deadline: submission on 20 Dec 2026. Anything still open is listed in "Open items" below.

## 1. What the project is
FreshScan classifies a photo of produce into **fruit type** (8 classes: Banana, Bittermelon, Cucumber, Eggplant, Orange, Papaya, Pineapple, Tomato) and **freshness** (3 classes: Fresh, Semi-Fresh, Rotten). University project, not a food-safety tool.
- Model: custom multi-output CNN from scratch (TensorFlow/Keras), input 160×160 RGB /255, two Softmax heads (`fruit`, `freshness`), 1,225,259 parameters.
- Test results (740 original images, seed 42): fruit 99.05%, freshness 86.62%.
- Dataset: AgriFreshNET (Mendeley, CC BY 4.0). Images are NOT in the repo; the processed ZIP is on Google Drive (the analysis notebook downloads it with gdown).
- App: FastAPI backend on Render (free) + React/Vite frontend on Vercel.

## 2. Repo map (what matters)
- `README.md` – main project README (results, model, dataset, structure, how to run/deploy).
- `DEPLOYMENT.md` – Render + Vercel steps and environment variables.
- `data/processed_data/` – `01_dataset_analysis.ipynb` (Colab), `preprocessing.py`, `data_loader.py`.
- `model/CNN/` – `cnn_model.ipynb`, `labels.json`, `model_summary.pdf`, README.
- `model/Train/` – `FreshScan_Colab.ipynb` (the notebook to hand in), `train.py`, `evaluate.py`, `best_model.keras` (14.8 MB), evaluation report and plots.
- `backend/` – `main.py` (`GET /health`, `POST /predict`), `prediction.py`, `cnn_model.py`, `preprocessing.py`, `requirements.txt` (full), `requirements-lite.txt` (TFLite, no TensorFlow), `test_api.py`, `test_deployment.py`, `outputs/best_model.tflite` (~4.9 MB).
- `frontend/` – Vite app, `src/Home.jsx`, `Result.jsx`, `App.jsx`, `.env.example`.

## 3. Rules that must not be broken
1. Preprocessing must match training exactly: RGB → resize 160×160 (BILINEAR) → float32 / 255.0.
2. Label order is fixed (0-based): fruit = Banana, Bittermelon, Cucumber, Eggplant, Orange, Papaya, Pineapple, Tomato; freshness = Fresh, Semi-Fresh, Rotten.
3. Folder names in the dataset contain shelf-life ranges like `Fresh Banana(1-4)`. These ranges are stripped (24 folders → 8 fruit classes). The ranges are not a prediction target.
4. Splits are leakage-free: originals and their `aug_` copies stay in one split; validation/test hold originals only.
5. Do not retrain or change the architecture. The frontend must never hard-code `localhost`; it reads `VITE_API_URL`.

## 4. Deployment facts
- Render: Root Directory `backend`, build `pip install -r requirements-lite.txt`, start `uvicorn main:app --host 0.0.0.0 --port $PORT`, env `PYTHON_VERSION=3.12.3`, `FRESHSCAN_MODEL_PATH=outputs/best_model.tflite`, `FRESHSCAN_CORS_ORIGINS=https://<project>.vercel.app`.
- Vercel: Root Directory `frontend`, Framework Vite, env `VITE_API_URL=https://<service>.onrender.com` (no trailing slash).
- Check `https://<service>.onrender.com/health` → `"model_loaded": true`. Free Render sleeps after ~15 min idle (first request ≈ 1 min), so open `/health` before a demo.
- Branches: `main` holds the project. Deployment fixes are pushed to the branch **`deployment-setup`**, not `main`. Make sure Render and Vercel are both set to build from it.

## 5. State of the last review (4 problems fixed)
1. `model/CNN/cnn_model.ipynb` was broken (cells cut mid-function, first Conv2D of each block missing). Rebuilt from the original model code; verified 1,225,259 parameters and identical layer names against the real `best_model.keras`; saved with outputs and a match check.
2. `01_dataset_analysis.ipynb` did not strip day ranges, so it found 24 fruit classes and failed the "8 fruit classes" check. Fixed with the same rule as `preprocessing.py`; tested on mock data (8 fruit classes, 3 freshness levels, checks pass). Also fixed a seaborn `palette` warning.
3. `model/Train/best_model.keras` on GitHub was an empty 2-byte file. The real 14.8 MB model replaces it.
4. `frontend/src/Home.jsx` had `http://localhost:8000` hard-coded; now uses `VITE_API_URL` (fallback to localhost only for local dev). Added `frontend/.env.example`.
Also: `model/CNN/README.md` file names fixed and the stale "not trained yet" line replaced with the real results; main `README.md` updated (backend/frontend exist, the Colab reference now points to `model/Train/FreshScan_Colab.ipynb` (added to the repo), API and deployment sections added).

## 6. Open items
- **Which notebook is handed in:** `model/Train/FreshScan_Colab.ipynb` (preprocessing → training → evaluation, saved with outputs). `01_dataset_analysis.ipynb` is a supporting notebook; run it in Colab only if the report needs it, and fill its "Summary to write in the report" section (still empty).
- **Numbers (resolved):** the saved run in `model/Train/FreshScan_Colab.ipynb` (best epoch 23, test fruit 99.05%, freshness 86.62%, joint 86.22%) matches `evaluation_report.txt`, the confusion matrices and the README. An earlier run (best epoch 21, 99.73% / 86.49%) was discarded. Optional extra check: compare the SHA-256 of the repo's `best_model.keras` with the one inside the `freshscan_results.zip` of the delivered run.
- Live Render and Vercel deployments have not been verified (they need the user's accounts): after pushing to the `deployment-setup` branch, redeploy both, test `/health`, then upload a photo in the Vercel app.
- Confirm the repo root has no stray duplicate files (names ending in " 2") before submission.

## 7. How to upload the files (deployment branch)
Files to push, same paths as in the zip:
`model/CNN/cnn_model.ipynb`, `model/CNN/README.md`, `data/processed_data/01_dataset_analysis.ipynb`, `model/Train/best_model.keras`, `model/Train/FreshScan_Colab.ipynb`, `frontend/src/Home.jsx`, `frontend/.env.example`, `README.md`, `PROJECT_CONTEXT.md`; plus from the earlier package: `backend/prediction.py`, `backend/requirements-lite.txt`, `backend/test_deployment.py`, `backend/outputs/best_model.tflite`, `frontend/index.html`, `frontend/vite.config.js`, `DEPLOYMENT.md`.

Command line (recommended; handles the 14.8 MB model fine):
```bash
git clone https://github.com/aminaelaser/FreshScan-.git && cd FreshScan-
git checkout deployment-setup
# unzip upload_to_github.zip and copy its contents over the repo, keeping folder paths
git add -A && git status        # check that only the expected files changed
git commit -m "Fix notebooks, real model file, API URL env var, README, deployment files"
git push origin deployment-setup
```
Web UI: switch the branch selector to the deployment branch, then Add file → Upload files, drag each folder's files into the matching folder (GitHub's web limit is 25 MB per file, so the model files are fine). Choose "Commit directly to the deployment branch".
