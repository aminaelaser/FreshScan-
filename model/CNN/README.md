# FreshScan – CNN Model

Custom multi-output CNN built from scratch (TensorFlow/Keras).

- **Input:** RGB image, 160×160, pixel values divided by 255.
- **Outputs:** `fruit` (Softmax, 8 classes) and `freshness` (Softmax, 3 classes).
- **Classes:** see `labels.json` (0-based indices).
- **Architecture:** 4 conv blocks (32/64/128/256; each Conv-BN-ReLU x2 + MaxPool), Global Average Pooling, shared Dense 128, then one Dense 64 + Softmax head per output. About 1.22M parameters.
- **Loss / optimizer:** sparse categorical cross-entropy per head (weights 1.0 / 1.0), Adam (lr 1e-3).

## Files
- `notebooks/cnn_notebook.ipynb` – model definition, summary, smoke test, training and loading examples.
- `trained_model.keras` – best trained model (added after training).
- `labels.json` – class names and order.

## Load and predict
```python
import json, numpy as np, tensorflow as tf
from PIL import Image

labels = json.load(open("labels.json"))
model = tf.keras.models.load_model("trained_model.keras")

img = Image.open("test.jpg").convert("RGB").resize((160, 160))
x = np.expand_dims(np.asarray(img, dtype="float32") / 255.0, 0)
out = model.predict(x)
fi, si = int(out["fruit"][0].argmax()), int(out["freshness"][0].argmax())
print(labels["fruit_classes"][fi], float(out["fruit"][0][fi]))
print(labels["freshness_classes"][si], float(out["freshness"][0][si]))
```

## Training results
Not available yet: the model has not been trained on the real dataset. Add Accuracy/Loss curves and test metrics here after training (see Merna's `training_history.png` and `evaluation_report.txt`).

## Notes
- Many dataset images are offline-augmented (`aug_` prefix). Splits must keep an original image and its augmented copies in the same partition, otherwise the reported accuracy will be inflated.
