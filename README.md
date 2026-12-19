# FreshScan – Smart Food Freshness Checker

FreshScan looks at a photo of a fruit or vegetable and tells you **what it is** and **how fresh it is**.

- **Produce type** (8 classes): Banana, Bittermelon, Cucumber, Eggplant, Orange, Papaya, Pineapple, Tomato
- **Freshness stage** (3 classes): Fresh, Semi-Fresh, Rotten

The model is a **custom multi-output CNN trained from scratch** (no pre-trained weights), with one shared feature extractor and two Softmax heads. The app is a React (Vite) frontend, deployed on Vercel, talking to a FastAPI backend, deployed on Render.

> FreshScan is a visual classification prototype built for a university project. It is **not** a food-safety test and must not be used to decide whether food is safe to eat.

---

## Results

Evaluated on a held-out **test split of 740 images** (original photos only, never used for training or early stopping).

| Head | Accuracy | Macro F1 |
|---|---:|---:|
| Fruit type (8 classes) | **99.05%** | 0.989 |
| Freshness (3 classes) | **86.62%** | 0.867 |
| Both correct on the same image | 86.22% | – |

Freshness per class:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Fresh | 0.931 | 0.820 | 0.872 |
| Semi-Fresh | 0.776 | 0.849 | 0.811 |
| Rotten | 0.896 | 0.939 | 0.917 |

What this means in practice: identifying the produce type is essentially solved on this dataset. Freshness is harder, and most errors are between neighbouring stages (44 Fresh images were predicted as Semi-Fresh, and 19 Semi-Fresh as Rotten). Semi-Fresh is the weakest class, which is expected because it is a gradual transition rather than a sharp category.

Training: Adam (lr 1e-3, halved on plateau), early stopping on validation loss (patience 8). The best epoch was 23, with validation accuracy of 99.5% (fruit) and 87.2% (freshness).

Full numbers, per-class tables and confusion matrices are in [`model/Train/evaluation_report.txt`](model/Train/evaluation_report.txt), [`model/Train/confusion_matrices.png`](model/Train/confusion_matrices.png) and [`model/Train/training_history.png`](model/Train/training_history.png).

---

## Model

Input is an RGB image resized to **160 × 160**, with pixel values divided by 255 (range 0–1).

```
Input 160×160×3
 → Conv Block 1 (32)   Conv-BN-ReLU ×2 + MaxPool   160→80
 → Conv Block 2 (64)   Conv-BN-ReLU ×2 + MaxPool    80→40
 → Conv Block 3 (128)  Conv-BN-ReLU ×2 + MaxPool    40→20   (+ Dropout 0.1)
 → Conv Block 4 (256)  Conv-BN-ReLU ×2 + MaxPool    20→10   (+ Dropout 0.1)
 → Global Average Pooling → Dense 128 (ReLU) → Dropout 0.3
      ├─ Dense 64 → Softmax 8   "fruit"
      └─ Dense 64 → Softmax 3   "freshness"
```

About 1.22 M parameters. Loss is sparse categorical cross-entropy on each head (equal weights). The model returns a dictionary with two keys, `fruit` and `freshness`. Details are in [`model/CNN/`](model/CNN/) (notebook, `labels.json`, `model_summary.pdf`).

Label order (0-based, also stored in [`model/CNN/labels.json`](model/CNN/labels.json)):

| Head | Index 0 → last |
|---|---|
| fruit | Banana, Bittermelon, Cucumber, Eggplant, Orange, Papaya, Pineapple, Tomato |
| freshness | Fresh, Semi-Fresh, Rotten |

---

## Dataset

[AgriFreshNET Freshness and Shelf-Life Image Dataset](https://doi.org/10.17632/42m5tb7yv9.1) (Mendeley Data, v1, licence **CC BY 4.0**).

- The processed archive used here has 14,160 images in 24 folders (8 produce types × 3 freshness stages, 590 images each).
- About 8,900 of them are offline-augmented copies (filenames starting with `aug_`).
- Folder names contain shelf-life day ranges such as `Fresh Banana(1-4)`. These are stripped, so there are exactly 8 fruit classes, and the day ranges are **not** a prediction target.
- The images are **not stored in this repository**. Download the dataset from the link above.

**Leakage-free splitting.** Because of the augmented copies, a random split would put near-identical images in both train and test and inflate the accuracy. `preprocessing.py` therefore:

1. removes exact duplicate files (40 found),
2. groups every original image with its `aug_` copies and keeps each group in a single split,
3. keeps only original photos in validation and test,
4. checks that no image appears in more than one split.

Result: 14,120 valid images → **10,023 train / 744 validation / 740 test** (seed 42). Train keeps the augmented copies; validation and test are deliberately small and hold original photos only. Training uses online augmentation (flip, rotation, zoom, contrast, brightness) on the training set only.

---

## Repository structure

```
FreshScan/
├── data/
│   ├── processed_data/
│   │   ├── 01_dataset_analysis.ipynb   # class distribution, sample images, quality checks (Colab)
│   │   ├── preprocessing.py            # manifest, dedup, group-aware split, leakage check
│   │   └── data_loader.py              # tf.data pipeline (RGB, 160×160, /255, augmentation)
│   ├── labels.json / class_labels.csv  # class names and order
│   └── sample_images/                  # example images for testing
├── model/
│   ├── CNN/                            # architecture notebook, labels.json, model summary
│   └── Train/
│       ├── FreshScan_Colab.ipynb       # end-to-end Colab notebook: preprocessing, training, evaluation
│       ├── train.py                    # training with early stopping + best checkpoint
│       ├── evaluate.py                 # accuracy / precision / recall / F1 + confusion matrices
│       ├── best_model.keras            # trained weights (Keras)
│       ├── evaluation_report.txt
│       ├── confusion_matrices.png
│       └── training_history.png
├── backend/                            # FastAPI service
│   ├── main.py                         # app, /health and /predict endpoints, upload validation
│   ├── prediction.py                   # model loading (Keras or TFLite) and inference
│   ├── cnn_model.py, preprocessing.py  # shared class lists and image preprocessing
│   ├── requirements.txt                # full install (TensorFlow)
│   ├── requirements-lite.txt           # light install for free hosting (TFLite, no TensorFlow)
│   ├── test_api.py, test_deployment.py # backend tests
│   ├── api_documentation.md
│   └── outputs/best_model.tflite       # light model used in deployment
├── frontend/                           # React + Vite app (src/Home.jsx, Result.jsx, App.jsx)
│   └── .env.example                    # VITE_API_URL
├── tests/                              # integration tests
├── docs/                               # demo script and presentation
└── DEPLOYMENT.md                       # Render + Vercel deployment steps
```

---

## How to reproduce

### Option 1 – Google Colab (recommended, GPU)

Open [`model/Train/FreshScan_Colab.ipynb`](model/Train/FreshScan_Colab.ipynb) in Colab, choose **Runtime → Change runtime type → GPU**, then run the cells in order. The notebook writes the project scripts itself, asks you to upload the dataset ZIP, builds the leakage-free splits, trains and evaluates, and offers the results as a ZIP. Training took roughly 30 epochs at about 70 s per epoch on a Colab GPU. The dataset-analysis notebook (`data/processed_data/01_dataset_analysis.ipynb`) is a separate Colab notebook that downloads the data from Google Drive by itself.

### Option 2 – command line

Put `cnn_model.py`, `preprocessing.py`, `data_loader.py`, `train.py` and `evaluate.py` in the same folder, then:

```bash
pip install tensorflow pandas scikit-learn pillow matplotlib

# 1) build leakage-free splits (writes train.csv / val.csv / test.csv)
python preprocessing.py --data_dir "/path/to/Processed Data" --out_dir splits

# 2) train (best model → outputs/best_model.keras)
python train.py --splits_dir splits --out_dir outputs --epochs 40 --batch_size 32 --patience 8

# 3) evaluate on the test split
python evaluate.py --splits_dir splits --model outputs/best_model.keras --out_dir outputs
```

---

## Using the trained model

```python
import json
import numpy as np
import tensorflow as tf
from PIL import Image

labels = json.load(open("model/CNN/labels.json"))
model = tf.keras.models.load_model("model/Train/best_model.keras")

img = Image.open("photo.jpg").convert("RGB").resize((160, 160))
x = np.expand_dims(np.asarray(img, dtype="float32") / 255.0, axis=0)

out = model.predict(x)
fi = int(out["fruit"][0].argmax())
si = int(out["freshness"][0].argmax())

print(labels["fruit_classes"][fi], float(out["fruit"][0][fi]))
print(labels["freshness_classes"][si], float(out["freshness"][0][si]))
```

The preprocessing must match training exactly: RGB, 160×160, divided by 255. The confidence is the highest Softmax probability of each head.

---

## API

`GET /health` reports whether the model is loaded. `POST /predict` accepts an uploaded image (JPEG, PNG, BMP or WEBP, up to 10 MB by default) and returns:

```json
{
  "fruit": "Banana",
  "fruit_confidence": 0.96,
  "freshness": "Semi-Fresh",
  "freshness_confidence": 0.91
}
```

This is an illustrative example of the response format, not a real model output. Full details are in [`backend/api_documentation.md`](backend/api_documentation.md).

---

## Running and deploying the app

Backend (local):

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000     # docs at http://localhost:8000/docs
```

Frontend (local):

```bash
cd frontend
npm install
npm run dev                               # reads VITE_API_URL (see .env.example)
```

Free deployment: the backend runs on Render using the light TFLite model (`backend/outputs/best_model.tflite`, `requirements-lite.txt`, no TensorFlow) and the frontend runs on Vercel with `VITE_API_URL` pointing at the Render service. Step-by-step instructions, environment variables and CORS setup are in [`DEPLOYMENT.md`](DEPLOYMENT.md).

---

## Limitations

- The images come from a single dataset with controlled capture conditions. Accuracy on phone photos with different lighting, backgrounds or cameras is untested and will likely be lower.
- Only 8 produce types and 3 coarse freshness stages are supported. Anything else will still be forced into one of them, so low confidence should be treated as "unsure".
- Freshness is judged from appearance only. It cannot detect spoilage that is not visible.
- Results are from a single training run and a single split (seed 42), so there are no confidence intervals.

---

## Team

| Member | Responsibility |
|---|---|
| Aya | Dataset collection, labels and research |
| Eslam | Dataset analysis and cleaning |
| Eiad | Data preprocessing and loader |
| Nayera | CNN architecture |
| Merna | Training and evaluation |
| Nada | Frontend |
| Ethar | Backend |
| Amina | Integration, testing and documentation |

---

## Acknowledgements and citation

Dataset: Risdin, F., Salauddin, H., Tufa, T. A., & Hossain, M. J. (2026). *AgriFreshNET Freshness and Shelf-Life Image Dataset* (Version 1). Mendeley Data. https://doi.org/10.17632/42m5tb7yv9.1 (CC BY 4.0).
