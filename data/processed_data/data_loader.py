"""
FreshScan - tf.data loader (Eiad)
=================================
Reads the CSVs produced by preprocessing.py and returns ready-to-train datasets.

    from data_loader import get_datasets
    train_ds, val_ds, test_ds, labels = get_datasets("splits", batch_size=32)

Every batch is:
    images : float32, shape (B, 160, 160, 3), values in [0, 1]   (RGB + normalised)
    labels : dict  {"fruit": (B,), "freshness": (B,)}  integer ids   (label_mode="sparse")
             or    one-hot vectors                                    (label_mode="onehot")

The dict keys "fruit" and "freshness" must match the NAMES of the two output
layers in cnn_model.py (Nayera), e.g.  Dense(8, softmax, name="fruit") and
Dense(3, softmax, name="freshness").
Use loss="sparse_categorical_crossentropy" with the default label_mode="sparse".
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import tensorflow as tf

from preprocessing import IMG_SIZE, build_augmentation

AUTOTUNE = tf.data.AUTOTUNE


def _read_image(path: tf.Tensor) -> tf.Tensor:
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)  # force RGB
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE), method="bilinear")
    img.set_shape((IMG_SIZE, IMG_SIZE, 3))
    return tf.cast(img, tf.float32) / 255.0  # normalisation to [0, 1]


def _make_ds(csv_path, n_fruit, n_fresh, batch_size, training, augment, label_mode):
    df = pd.read_csv(csv_path)
    paths = df["path"].values
    fruit = df["fruit_id"].values.astype("int32")
    fresh = df["freshness_id"].values.astype("int32")

    ds = tf.data.Dataset.from_tensor_slices((paths, fruit, fresh))
    if training:
        ds = ds.shuffle(min(len(df), 5000), seed=42, reshuffle_each_iteration=True)

    def load(p, f, r):
        img = _read_image(p)
        if label_mode == "onehot":
            f, r = tf.one_hot(f, n_fruit), tf.one_hot(r, n_fresh)
        return img, {"fruit": f, "freshness": r}

    ds = ds.map(load, num_parallel_calls=AUTOTUNE).batch(batch_size)

    if training and augment:
        aug = build_augmentation()
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)
        ds = ds.map(lambda x, y: (tf.clip_by_value(x, 0.0, 1.0), y), num_parallel_calls=AUTOTUNE)

    return ds.prefetch(AUTOTUNE)


def get_datasets(splits_dir: str = "splits", batch_size: int = 32, augment: bool = True,
                 label_mode: str = "sparse"):
    """Returns (train_ds, val_ds, test_ds, labels_dict). Augmentation touches train only."""
    assert label_mode in {"sparse", "onehot"}
    d = Path(splits_dir)
    with open(d / "class_labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    nf, nr = len(labels["fruit_classes"]), len(labels["freshness_classes"])

    train = _make_ds(d / "train.csv", nf, nr, batch_size, True, augment, label_mode)
    val = _make_ds(d / "val.csv", nf, nr, batch_size, False, False, label_mode)
    test = _make_ds(d / "test.csv", nf, nr, batch_size, False, False, label_mode)
    return train, val, test, labels


if __name__ == "__main__":
    tr, va, te, lab = get_datasets("splits")
    x, y = next(iter(tr))
    print("images:", x.shape, x.dtype, "range", float(tf.reduce_min(x)), float(tf.reduce_max(x)))
    print("fruit labels:", y["fruit"].shape, "freshness labels:", y["freshness"].shape)
