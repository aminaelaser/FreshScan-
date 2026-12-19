# FreshScan – Free deployment (Render free + Vercel)

FreshScan is a visual classification prototype, not a food-safety test.

The backend runs the model as a light TFLite file (`backend/outputs/best_model.tflite`, ~4.9 MB) with
`requirements-lite.txt` (no TensorFlow), using ~100 MB RAM, so it fits Render's free 512 MB instance.
The original `best_model.keras` is untouched. Converted without quantisation; outputs match the Keras model
(max probability difference ~2e-7, same predicted class on every test input).

## Backend (Render, free)
- New + → Web Service → this repo, Branch: `main` (or your branch), Root Directory: `backend`, Runtime: Python 3
- Build Command: `pip install -r requirements-lite.txt`
- Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Instance type: Free
- Environment: `PYTHON_VERSION=3.12.3`, `FRESHSCAN_MODEL_PATH=outputs/best_model.tflite`
- Open `https://<service>.onrender.com/health` → `"model_loaded": true`

## Frontend (Vercel)
- Add New → Project → this repo, Root Directory: `frontend`, Framework: Vite
- Environment Variable: `VITE_API_URL=https://<service>.onrender.com` (no path, no trailing slash)

## CORS
On Render add `FRESHSCAN_CORS_ORIGINS=https://<project>.vercel.app` (exact, no path). Render restarts itself.

## Notes
- Free Render services sleep after ~15 min idle; first request after sleep takes about a minute. Open `/health` a few minutes before a demo.
- Not verified here: the live Render and Vercel deployments (they need your accounts).
