# FreshScan – Model

A custom multi-output CNN, built from scratch in TensorFlow/Keras. It looks at **one image** and gives **two answers** at the same time:

1. **Fruit / vegetable type**: 8 classes
2. **Freshness level**: 3 classes

| | |
|---|---|
| Framework | TensorFlow / Keras (trained on TF 2.21, Colab GPU) |
| Input | RGB image, `160 × 160 × 3`, values in `[0, 1]` |
| Output `"fruit"` | Softmax over 8 classes |
| Output `"freshness"` | Softmax over 3 classes |
| Saved model | `best_model.keras` (best epoch by validation loss) |
| Test accuracy | **Fruit 99.05 %** · **Freshness 86.62 %** · Both correct 86.22 % |

---

## Folder structure

```
model/
├── CNN/
│   ├── README.md            # notes on the CNN itself
│   ├── architecture.png     # diagram of the network
│   ├── cnn_model.ipynb      # the CNN notebook (build + summary)
│   ├── labels.json          # class names <-> ids
│   └── model_summary.pdf    # Keras model.summary() output
├── Train/                   # training + evaluation (Colab notebook, plots, reports)
└── README.md                # this file
```

---

## Classes

The order matters: the model outputs probabilities in this exact order. Ids are 0-based.

**Fruit (output `"fruit"`)**

| id | class |
|---|---|
| 0 | Banana |
| 1 | Bittermelon |
| 2 | Cucumber |
| 3 | Eggplant |
| 4 | Orange |
| 5 | Papaya |
| 6 | Pineapple |
| 7 | Tomato |

**Freshness (output `"freshness"`)**

| id | class |
|---|---|
| 0 | Fresh |
| 1 | Semi-Fresh |
| 2 | Rotten |

> In the original `class_labels.csv` the fruit ids start at 1. The model uses `csv_id - 1`.

---

## Architecture

```
Input (160×160×3)
 → Block 1: [Conv 3×3 → BN → ReLU] ×2 → MaxPool        32 filters   160 → 80
 → Block 2: [Conv 3×3 → BN → ReLU] ×2 → MaxPool        64 filters    80 → 40
 → Block 3: [Conv 3×3 → BN → ReLU] ×2 → MaxPool → Dropout 0.1   128 filters   40 → 20
 → Block 4: [Conv 3×3 → BN → ReLU] ×2 → MaxPool → Dropout 0.1   256 filters   20 → 10
 → GlobalAveragePooling
 → Dense 128 (ReLU) → Dropout 0.3          (shared)
    ├── Dense 64 (ReLU) → Dense 8 (Softmax)   → "fruit"
    └── Dense 64 (ReLU) → Dense 3 (Softmax)   → "freshness"
```

See `CNN/architecture.png` and `CNN/model_summary.pdf` for the full layer list.

---

## Training

**Data**
- 14,120 valid images after cleaning (40 exact duplicates removed, 0 broken files).
- Stratified, **group-aware** split: an original photo and its augmented copies (`aug_<n>_<name>`) always stay in the same split, so nothing leaks from train into test. The leakage check passed.
- Val and test use original photos only.

| Split | Images |
|---|---|
| Train | 10,023 |
| Validation | 744 |
| Test | 740 |

**Preprocessing:** decode as RGB → resize to 160×160 (bilinear) → divide by 255.

**Augmentation (train only):** horizontal flip, rotation (±0.08), zoom (0.1), contrast (0.1), brightness (0.1).

**Settings**

| Setting | Value |
|---|---|
| Optimizer | Adam, lr = 1e-3 |
| Loss | Sparse categorical cross-entropy on each head (weights 1.0 / 1.0) |
| Batch size | 32 |
| Max epochs | 40 |
| Early stopping | on `val_loss`, patience 8, restore best weights |
| LR schedule | ReduceLROnPlateau ×0.5, patience 2, min 1e-6 |
| Seed | 42 |

Training stopped early at epoch 31. **Best epoch: 23.**

| Best epoch (23) | Value |
|---|---|
| Validation loss | 0.3425 |
| Validation fruit accuracy | 99.46 % |
| Validation freshness accuracy | 87.23 % |

The loss and accuracy curves are in `training_history.png`.

---

## Results on the test set (740 images, never seen in training)

| Head | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| Fruit | **0.9905** | 0.9891 | 0.9906 |
| Freshness | **0.8662** | 0.8666 | 0.8668 |
| Both heads correct on the same image | **0.8622** | | |

**Fruit, per class**

| Class | Precision | Recall | F1 | Images |
|---|---|---|---|---|
| Banana | 1.000 | 0.978 | 0.989 | 92 |
| Bittermelon | 1.000 | 1.000 | 1.000 | 83 |
| Cucumber | 1.000 | 0.962 | 0.981 | 53 |
| Eggplant | 1.000 | 0.979 | 0.989 | 95 |
| Orange | 0.981 | 0.991 | 0.986 | 106 |
| Papaya | 0.958 | 1.000 | 0.979 | 69 |
| Pineapple | 0.978 | 1.000 | 0.989 | 87 |
| Tomato | 1.000 | 1.000 | 1.000 | 155 |

**Freshness, per class**

| Class | Precision | Recall | F1 | Images |
|---|---|---|---|---|
| Fresh | 0.931 | 0.820 | 0.872 | 278 |
| Semi-Fresh | 0.776 | 0.849 | 0.811 | 232 |
| Rotten | 0.896 | 0.939 | 0.917 | 230 |

**Freshness confusion matrix** (rows = true, columns = predicted)

| | Fresh | Semi-Fresh | Rotten |
|---|---|---|---|
| **Fresh** | 228 | 44 | 6 |
| **Semi-Fresh** | 16 | 197 | 19 |
| **Rotten** | 1 | 13 | 216 |

**Takeaway:** fruit type is close to perfect. Most freshness errors are between neighbouring levels: Fresh is predicted as Semi-Fresh (44 images). Fresh and Rotten are almost never confused (6 + 1 images).

---

## How to load and use the model

```bash
pip install tensorflow pillow numpy
```

```python
import numpy as np
import tensorflow as tf
from PIL import Image

FRUIT_CLASSES = ["Banana", "Bittermelon", "Cucumber", "Eggplant",
                 "Orange", "Papaya", "Pineapple", "Tomato"]
FRESHNESS_CLASSES = ["Fresh", "Semi-Fresh", "Rotten"]

# compile=False: only needed for prediction, no optimizer required
model = tf.keras.models.load_model("best_model.keras", compile=False)


def preprocess(path):
    """Same steps as training: RGB -> 160x160 -> [0, 1]."""
    img = Image.open(path).convert("RGB").resize((160, 160), Image.BILINEAR)
    x = np.asarray(img, dtype="float32") / 255.0
    return x[np.newaxis]              # shape (1, 160, 160, 3)


def predict(path):
    out = model.predict(preprocess(path), verbose=0)   # dict with 2 outputs
    f = out["fruit"][0]
    s = out["freshness"][0]
    return {
        "fruit": FRUIT_CLASSES[int(f.argmax())],
        "fruit_confidence": float(f.max()),
        "freshness": FRESHNESS_CLASSES[int(s.argmax())],
        "freshness_confidence": float(s.max()),
    }


print(predict("banana.jpg"))
# {'fruit': 'Banana', 'fruit_confidence': 0.99, 'freshness': 'Fresh', 'freshness_confidence': 0.93}
```

**Important**
- The image must be divided by 255 **before** it goes into the model. The model has no rescaling layer inside.
- The model returns a **dict**: `out["fruit"]` and `out["freshness"]`, not a list.
- Keep the class lists in the order above (or read them from `labels.json`).

---

## Reproduce the training

Open the Colab notebook in `Train/`, set **Runtime → Change runtime type → GPU**, and run all cells in order. The notebook writes all scripts itself; you only upload the dataset zip (`Processed_Data_1.zip`) when step 7 asks for it. At the end it downloads `freshscan_results.zip` with:

```
best_model.keras  training_log.csv  history.json  training_history.png
evaluation_report.txt  confusion_matrices.png  class_labels.json  split_summary.csv
```

---

## Team

| Part | Owner |
|---|---|
| CNN architecture | Nayera |
| Preprocessing + data loader | Eiad |
| Class labels | Aya |
| Training, evaluation, split fixes | Merna |
