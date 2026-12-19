"""
FreshScan - preprocessing parity test (closes handoff issue #1: PIL resize vs tf.image.resize).

Compares, on REAL images, the two preprocessing paths and the predictions they produce:
  A) BACKEND path : PIL  .convert("RGB").resize((160,160), BILINEAR) / 255      (what the API does)
  B) TRAINING path: tf.io.decode_image -> tf.image.resize((160,160)) -> /255    (what the handoff says train.py does)

!! ASSUMPTION TO CONFIRM: path B is taken from batch2_handoff.md. Open train.py / the Colab notebook and
   make sure `training_preprocess()` below matches it exactly (resize method, antialias flag, order of /255).

Usage (run from the folder that contains best_model.keras, or pass --model):
    python parity_test.py --images path/to/test_images --model outputs/best_model.keras --limit 200

Outputs: parity_results.csv + a printed summary. Nothing here is a model-accuracy metric:
it only measures how much the two preprocessing paths disagree.
"""
import argparse, csv, os, sys
from pathlib import Path
import numpy as np
from PIL import Image

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
IMG = 160
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def backend_preprocess(path):
    with Image.open(path) as im:
        im = im.convert("RGB").resize((IMG, IMG), Image.BILINEAR)
        return np.asarray(im, dtype="float32") / 255.0


def training_preprocess(path):
    import tensorflow as tf
    raw = tf.io.read_file(str(path))
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(tf.cast(img, tf.float32), (IMG, IMG))   # bilinear, antialias=False (TF default)
    return (img / 255.0).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder with real test images (searched recursively)")
    ap.add_argument("--model", default="outputs/best_model.keras")
    ap.add_argument("--labels", default=None, help="optional class_labels.json (else defaults from the handoff)")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--out", default="parity_results.csv")
    a = ap.parse_args()

    import json, random, tensorflow as tf
    fruits = ["Banana", "Bittermelon", "Cucumber", "Eggplant", "Orange", "Papaya", "Pineapple", "Tomato"]
    fresh = ["Fresh", "Semi-Fresh", "Rotten"]
    if a.labels:
        lab = json.load(open(a.labels))
        # schema of class_labels.json was not visible to the integration session -> accept common shapes
        fruits = lab.get("fruit") or lab.get("fruit_classes") or lab.get("fruits")
        fresh = lab.get("freshness") or lab.get("freshness_classes")
        if not fruits or not fresh:
            sys.exit(f"Unrecognised class_labels.json keys: {list(lab)}")

    files = sorted(p for p in Path(a.images).rglob("*") if p.suffix.lower() in EXT)
    if not files:
        sys.exit(f"No images found under {a.images}")
    random.Random(0).shuffle(files)
    files = files[: a.limit]

    model = tf.keras.models.load_model(a.model, compile=False)
    rows = []
    for p in files:
        xa, xb = backend_preprocess(p), training_preprocess(p)
        out = model.predict(np.stack([xa, xb]), verbose=0)          # dict keyed by output name
        fa, fb = out["fruit"], out["freshness"]
        rows.append(dict(
            file=str(p), orig_size="x".join(map(str, Image.open(p).size)),
            mean_abs_pixel_diff=float(np.abs(xa - xb).mean()),
            fruit_backend=fruits[int(fa[0].argmax())], fruit_train=fruits[int(fa[1].argmax())],
            fresh_backend=fresh[int(fb[0].argmax())], fresh_train=fresh[int(fb[1].argmax())],
            fruit_conf_backend=float(fa[0].max()), fruit_conf_train=float(fa[1].max()),
            fresh_conf_backend=float(fb[0].max()), fresh_conf_train=float(fb[1].max()),
        ))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    n = len(rows)
    fr_ag = np.mean([r["fruit_backend"] == r["fruit_train"] for r in rows])
    fs_ag = np.mean([r["fresh_backend"] == r["fresh_train"] for r in rows])
    both = np.mean([r["fruit_backend"] == r["fruit_train"] and r["fresh_backend"] == r["fresh_train"] for r in rows])
    d = np.array([r["mean_abs_pixel_diff"] for r in rows])
    dc = np.array([abs(r["fresh_conf_backend"] - r["fresh_conf_train"]) for r in rows])
    print(f"images compared                : {n}")
    print(f"mean |pixel diff| (0-1 scale)  : mean {d.mean():.4f}  median {np.median(d):.4f}  max {d.max():.4f}")
    print(f"fruit label agreement          : {fr_ag:.4f}")
    print(f"freshness label agreement      : {fs_ag:.4f}")
    print(f"both labels agree              : {both:.4f}")
    print(f"mean |freshness conf delta|    : {dc.mean():.4f}   max {dc.max():.4f}")
    print(f"details written to {a.out}")
    print("NOTE: agreement < 1.0 means the backend should switch to the training preprocessing.")


if __name__ == "__main__":
    main()
