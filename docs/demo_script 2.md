# FreshScan – Live Demo Script

**Length:** about 8 minutes (plus questions) · **Presenter:** Amina (Integration, Testing & Documentation)

> **Rule for this demo: say only what you have seen on screen or measured.**
> Do not quote model accuracy as something you tested – it is *team-reported*. Do not call the system "fully verified" unless every box in `integration_test.md` §9 is filled in.

---

## A. Preparation (do the day before, and again 30 minutes before)

### A1. Hard prerequisites
- [ ] `best_model.keras`, `cnn_model.py`, fixed `preprocessing.py`, `class_labels.json` are in `backend/` (see README layout).
- [ ] `python tools/contract_check.py --labels class_labels.json` → **ALL PASSED**.
- [ ] Parity test run on real images and result recorded in `integration_test.md` §9 (if agreement < 100 %, backend switched to the training preprocessing first).
- [ ] `pytest -v` → the real-model test **runs** (not skipped).
- [ ] Backend and frontend both start on the **demo machine** (not just your laptop at home).

### A2. Choose the demo images (offline, in advance)
Pick **5 images from the held-out test set** and rehearse them. Write down what the app actually returns for each – never assume.

| # | Purpose | Image (file name) | What the app returned in rehearsal |
|---|---|---|---|
| 1 | Clear, easy case (fruit + Fresh) | | |
| 2 | A different produce type, e.g. a vegetable | | |
| 3 | A Rotten example | | |
| 4 | A **Semi-Fresh** example (the hardest class) | | |
| 5 | A case where the app is **wrong or unsure** (if you find one) | | |

Be transparent: tell the audience the images were chosen for the demo and come from the test split, so they are not a random sample.

### A3. Error-case files (create once)
- `notes.txt` – any text file (for the 415 error)
- `big.jpg` – an image larger than 10 MB (for the size error), or a dummy file renamed `.jpg` of > 10 MB
- A photo of something **not** in the model's 8 classes (e.g. an apple) – for the honest-limitations moment

### A4. Start-up commands (three terminals, all visible/rehearsed)
```bash
# Terminal 1 – backend
cd backend && venv\Scripts\activate && uvicorn main:app --port 8000
# Terminal 2 – frontend
cd frontend && npm run dev
# Browser – open exactly:  http://localhost:5173
```
Check `http://localhost:8000/health` shows `"model_loaded": true` **before** the audience arrives. Run one prediction as a warm-up (the first call can be slower).

### A5. Fallback assets
- Screen recording of a complete successful run (record it during rehearsal).
- Screenshots of the result screen for images 1–4.
- If the live system fails, say so, switch to the recording, and carry on. Do not improvise results.

---

## B. Demo flow

### 0:00 – 1:00 · Framing (slides 1–2)
**Say:** "FreshScan takes one photo of a fruit or vegetable and returns two things: what it is, and how fresh it looks – each with a confidence score. It covers eight produce types and three freshness levels."
**Show:** slide 2 (the eight classes and three freshness levels).
**Say:** "It is a visual estimate, not a food-safety test."

### 1:00 – 2:00 · Architecture (slide 3)
**Say:** "The React page sends the photo to a FastAPI server. The server validates the file, resizes it to 160 by 160, scales pixel values to 0–1, runs the CNN, and returns four fields as JSON."
**Show:** the diagram. Mention that my role was to make these pieces work together and to test and document them.

### 2:00 – 3:00 · Backend is alive (browser tab 2)
**Do:** open `http://localhost:8000/health`.
**Say:** "The health endpoint tells us the model is loaded." *(only say this if the page shows `model_loaded: true`.)*
**Optional:** show `http://localhost:8000/docs` for 10 seconds.

### 3:00 – 5:30 · Live predictions (browser, `http://localhost:5173`)
For each of images 1, 2, 3 and 4:
1. Drag the image into the upload area (show the preview).
2. Click **Analyze freshness**.
3. **Point out all four outputs:** fruit, freshness, fruit confidence, freshness confidence – and the **"visual analysis only" notice**.
4. Say one sentence about what you see, e.g. "the freshness confidence is lower than the fruit confidence" *only if that is what is on screen*.

Talking points to use **only if true on screen**:
- "Identifying the fruit is the easier task; freshness is harder, especially the middle class, Semi-Fresh." *(Team-reported: fruit accuracy 99.05 %, freshness 86.62 % on 740 test images.)*
- "A high confidence number is not a guarantee – confidence is not calibrated."

### 5:30 – 6:30 · Honest limitations (image 5 and the out-of-scope photo)
**Do:** upload the apple/other photo.
**Say:** "The model only knows eight classes and has no 'unknown' option, so it still answers. This is a known limitation we documented; a rejection or low-confidence warning is a recommended improvement." *(Findings F4/F5 in the test report.)*
If you have a wrong prediction from image 5, show it and say it plainly.

### 6:30 – 7:30 · Error handling
| Action | Expected (verified behaviour) |
|---|---|
| Upload `notes.txt` | Rejected in the browser: "Please upload a JPG, PNG, BMP, or WEBP image." |
| Upload `big.jpg` (> 10 MB) | Rejected in the browser: "Image size must be less than 10 MB." |
| Stop the backend (Ctrl+C), analyze an image | "Cannot connect to FreshScan server. Make sure the Backend is running." |
Restart the backend afterwards (and say so).

### 7:30 – 8:30 · What was tested, and what was not (slides 8–9, 11)
**Say (adapt to the real state of §9 in `integration_test.md`):**
"Backend: 20 automated tests pass using a mock model, plus live HTTP checks. Frontend: lint and build are clean. **The one thing we flagged as open** is that the API resizes with PIL while training used TensorFlow's resize; we wrote a parity test for it. *[Then state the real parity result from §9, or say honestly that it has not been run yet.]*"

---

## C. Likely questions – honest answers

| Question | Answer |
|---|---|
| "How accurate is it?" | "On the 740 held-out original test images the ML team reported 99.05 % for fruit type and 86.62 % for freshness, 86.22 % for both. I did not re-run those; my testing covered the integration." |
| "Why is freshness worse?" | "Fresh → Semi-Fresh → Rotten is a continuum, so the middle class is ambiguous; Semi-Fresh has the lowest F1 (0.81)." |
| "Can I trust the confidence percentage?" | "No, not as a probability of being right. It is the model's softmax output and it is not calibrated." |
| "Is it safe to eat if it says Fresh?" | "No claim about safety. It only looks at appearance. The app says so on every result." |
| "Does it work for apples?" | "No. Eight classes only: Banana, Bittermelon, Cucumber, Eggplant, Orange, Papaya, Pineapple, Tomato." |
| "Was there data leakage?" | "The team grouped images by filename so near-copies stay in one split, and validation/test contain only original images. The split is 10,023 / 744 / 740 – not 70/15/15." |
| "Why not just use the same resize as training in the API?" | "That is exactly what the parity test decides. If real images show label differences, the backend must switch to the training pipeline." |
| "What was your part?" | "Integration, testing and documentation: contract checks between frontend, backend and model, the test suite review, the test tools, and the README / test report." |
| "What would you do next?" | "Run the parity test on real images, add low-confidence and non-produce handling, fix the CORS origin list, and list supported produce in the UI." |

---

## D. If something goes wrong

| Problem | What to do |
|---|---|
| Page says "Cannot connect…" | Check backend terminal. If running, you probably opened the page via a non-allowed origin: use `http://localhost:5173` exactly. |
| 503 / model not loaded | Show `/health`, explain the missing model path, switch to the recording. |
| Very slow first prediction | Say the first request includes warm-up; do a second one. |
| Result looks wrong | Say so. A wrong example is a valid, honest demo moment. |
| Everything fails | Play the recording and walk through `integration_test.md`. |

---

## E. Do not say
- "The system is fully tested / production-ready."
- "99 % accurate" without "fruit type, team-reported, on the held-out test set".
- Any number you did not read from a file or screen.
- Anything about food safety beyond "this is not a safety test".
