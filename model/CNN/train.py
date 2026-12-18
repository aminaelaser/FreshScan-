"""
FreshScan - Model Training (Merna)
==================================
Connects Nayera's model (cnn_model.get_model) with Eiad's loader (data_loader.get_datasets),
trains with Early Stopping, keeps the best checkpoint and plots the training curves.

Usage (Colab, GPU runtime):
    python fix_splits.py --data_dir "/content/Processed Data" --out_dir splits   # once
    python train.py --splits_dir splits --epochs 40 --batch_size 32

Outputs in --out_dir (default "outputs"):
    best_model.keras         best weights by val_loss   (used by evaluate.py and the backend)
    training_log.csv         one row per epoch
    history.json             raw history
    training_history.png     loss + accuracy curves (train vs val, both heads)
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks

from cnn_model import get_model, NUM_FRUITS, NUM_FRESHNESS
from data_loader import get_datasets

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def plot_history(hist: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = range(1, len(hist["loss"]) + 1)
    panels = [
        ("Total loss", "loss", "val_loss"),
        ("Fruit accuracy", "fruit_accuracy", "val_fruit_accuracy"),
        ("Freshness accuracy", "freshness_accuracy", "val_freshness_accuracy"),
        ("Per-head loss (val)", "val_fruit_loss", "val_freshness_loss"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (title, a, b) in zip(axes.ravel(), panels):
        if a not in hist or b not in hist:
            ax.set_visible(False)
            continue
        if title.startswith("Per-head"):
            ax.plot(ep, hist[a], label="fruit"); ax.plot(ep, hist[b], label="freshness")
        else:
            ax.plot(ep, hist[a], label="train"); ax.plot(ep, hist[b], label="validation")
            if "loss" in a:
                best = int(np.argmin(hist[b])) + 1
                ax.axvline(best, ls="--", c="gray", lw=1)
        ax.set_title(title); ax.set_xlabel("epoch"); ax.grid(alpha=.3); ax.legend()
    fig.suptitle("FreshScan - training history")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(a):
    set_seed()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, _, labels = get_datasets(a.splits_dir, batch_size=a.batch_size,
                                               augment=not a.no_augment)
    nf, nr = len(labels["fruit_classes"]), len(labels["freshness_classes"])
    if (nf, nr) != (NUM_FRUITS, NUM_FRESHNESS):
        raise SystemExit(
            f"Label mismatch: splits have {nf} fruit / {nr} freshness classes but the model "
            f"expects {NUM_FRUITS} / {NUM_FRESHNESS}. Rebuild the splits with fix_splits.py "
            f"(fruit names like 'Banana(1 4)' must be merged into 'Banana').")
    if a.max_batches:                                   # quick smoke test only
        train_ds, val_ds = train_ds.take(a.max_batches), val_ds.take(a.max_batches)

    model = get_model(lr=a.lr)
    if a.summary:
        model.summary()

    cbs = [
        callbacks.EarlyStopping(monitor="val_loss", patience=a.patience,
                                restore_best_weights=True, verbose=1),
        callbacks.ModelCheckpoint(out / "best_model.keras", monitor="val_loss",
                                  save_best_only=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                    patience=max(2, a.patience // 3), min_lr=1e-6, verbose=1),
        callbacks.CSVLogger(out / "training_log.csv"),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=a.epochs, callbacks=cbs)

    hist = {k: [float(x) for x in v] for k, v in history.history.items()}
    (out / "history.json").write_text(json.dumps(hist, indent=2))
    plot_history(hist, out / "training_history.png")

    best = int(np.argmin(hist["val_loss"]))
    print(f"\nBest epoch: {best + 1} | val_loss={hist['val_loss'][best]:.4f} | "
          f"val fruit acc={hist['val_fruit_accuracy'][best]:.4f} | "
          f"val freshness acc={hist['val_freshness_accuracy'][best]:.4f}")
    print(f"Saved: {out / 'best_model.keras'}, training_history.png, training_log.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits_dir", default="splits")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=8, help="early-stopping patience (epochs)")
    ap.add_argument("--no_augment", action="store_true")
    ap.add_argument("--summary", action="store_true", help="print model.summary()")
    ap.add_argument("--max_batches", type=int, default=0, help="debug: use only N batches per epoch")
    main(ap.parse_args())
