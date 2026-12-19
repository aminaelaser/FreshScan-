"""
FreshScan - backend/model CONTRACT check (no images needed).  Run from the backend folder:

    python contract_check.py [--model outputs/best_model.keras] [--labels class_labels.json]

Verifies, with the REAL files the team provides:
  1. cnn_model.FRUIT_CLASSES / FRESHNESS_CLASSES   ==  class_labels.json   (same names, same order)
  2. model input shape == (None, IMG_SIZE, IMG_SIZE, 3), outputs are named 'fruit' and 'freshness'
  3. preprocessing.load_and_prepare() returns float32, shape (160,160,3), values within [0,1]
  4. model.predict returns probabilities that sum to ~1, with sizes matching the class lists
Exit code 0 = all passed, 1 = at least one check failed.
"""
import argparse, json, os, sys
sys.path.insert(0, os.getcwd())   # import cnn_model / preprocessing from the backend folder
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np

ok = True
def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  -> {extra}" if extra else ""))

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.environ.get("FRESHSCAN_MODEL_PATH", "outputs/best_model.keras"))
ap.add_argument("--labels", default="class_labels.json")
a = ap.parse_args()

from cnn_model import FRUIT_CLASSES, FRESHNESS_CLASSES
from preprocessing import IMG_SIZE, load_and_prepare
import tensorflow as tf
from PIL import Image
import io

if os.path.isfile(a.labels):
    lab = json.load(open(a.labels))
    jf = lab.get("fruit") or lab.get("fruit_classes") or lab.get("fruits")
    js = lab.get("freshness") or lab.get("freshness_classes")
    if jf and js:
        check("fruit classes match class_labels.json (order)", list(FRUIT_CLASSES) == list(jf), f"{list(FRUIT_CLASSES)} vs {list(jf)}")
        check("freshness classes match class_labels.json (order)", list(FRESHNESS_CLASSES) == list(js), f"{list(FRESHNESS_CLASSES)} vs {list(js)}")
    else:
        check("class_labels.json schema recognised", False, f"keys found: {list(lab)}")
else:
    check("class_labels.json present", False, a.labels)

m = tf.keras.models.load_model(a.model, compile=False)
check("model loads (compile=False)", True)
check("input shape", tuple(m.input_shape[1:]) == (IMG_SIZE, IMG_SIZE, 3), str(m.input_shape))
check("output names are {fruit, freshness}", set(m.output_names) == {"fruit", "freshness"}, str(m.output_names))

buf = io.BytesIO(); Image.new("RGB", (333, 211), (200, 120, 30)).save(buf, "JPEG"); buf.seek(0)
x = np.asarray(load_and_prepare(buf))
check("preprocessing dtype/shape", x.dtype == np.float32 and x.shape == (IMG_SIZE, IMG_SIZE, 3), f"{x.dtype} {x.shape}")
check("preprocessing range within [0,1]", 0.0 <= float(x.min()) and float(x.max()) <= 1.0, f"min {x.min():.3f} max {x.max():.3f}")

out = m.predict(x[None], verbose=0)
out = out if isinstance(out, dict) else dict(zip(m.output_names, out))
fp, sp = np.asarray(out["fruit"])[0], np.asarray(out["freshness"])[0]
check("fruit output size == class list", len(fp) == len(FRUIT_CLASSES), f"{len(fp)} vs {len(FRUIT_CLASSES)}")
check("freshness output size == class list", len(sp) == len(FRESHNESS_CLASSES), f"{len(sp)} vs {len(FRESHNESS_CLASSES)}")
check("outputs are probability vectors", abs(fp.sum() - 1) < 1e-3 and abs(sp.sum() - 1) < 1e-3, f"sums {fp.sum():.4f}, {sp.sum():.4f}")
print("\nRESULT:", "ALL PASSED" if ok else "FAILURES PRESENT")
sys.exit(0 if ok else 1)
