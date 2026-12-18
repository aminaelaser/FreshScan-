"""
FreshScan - Model Evaluation (Merna)
====================================
Loads the best model, runs it on the TEST split (never used for training / early stopping)
and writes Accuracy / Precision / Recall / F1 for both heads, plus confusion matrices.

Usage:
    python evaluate.py --splits_dir splits --model outputs/best_model.keras

Outputs in --out_dir (default "outputs"):
    evaluation_report.txt
    confusion_matrices.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from data_loader import get_datasets


def collect(model, ds):
    y_true = {"fruit": [], "freshness": []}
    y_prob = {"fruit": [], "freshness": []}
    for x, y in ds:
        p = model(x, training=False)
        for k in y_true:
            y_true[k].append(y[k].numpy())
            y_prob[k].append(p[k].numpy())
    return ({k: np.concatenate(v) for k, v in y_true.items()},
            {k: np.concatenate(v) for k, v in y_prob.items()})


def plot_cms(cms, names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, key in zip(axes, ["fruit", "freshness"]):
        cm = cms[key].astype(float)
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(names[key]))); ax.set_yticks(range(len(names[key])))
        ax.set_xticklabels(names[key], rotation=45, ha="right"); ax.set_yticklabels(names[key])
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cmn[i, j] > .5 else "black", fontsize=8)
        ax.set_title(f"{key} (rows = true, cols = predicted)")
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(a):
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _, _, test_ds, labels = get_datasets(a.splits_dir, batch_size=a.batch_size, augment=False)
    if a.max_batches:
        test_ds = test_ds.take(a.max_batches)
    model = tf.keras.models.load_model(a.model, compile=False)

    yt, yp = collect(model, test_ds)
    names = {"fruit": labels["fruit_classes"], "freshness": labels["freshness_classes"]}
    pred = {k: yp[k].argmax(1) for k in yt}

    lines = ["FreshScan - Evaluation Report (TEST split)",
             "=" * 60, f"Model : {a.model}", f"Test images: {len(yt['fruit'])}", ""]
    cms = {}
    for k in ["fruit", "freshness"]:
        ids = list(range(len(names[k])))
        acc = accuracy_score(yt[k], pred[k])
        pm, rm, fm, _ = precision_recall_fscore_support(yt[k], pred[k], labels=ids,
                                                        average="macro", zero_division=0)
        pw, rw, fw, _ = precision_recall_fscore_support(yt[k], pred[k], labels=ids,
                                                        average="weighted", zero_division=0)
        cms[k] = confusion_matrix(yt[k], pred[k], labels=ids)
        lines += [f"## {k.upper()} head", f"Accuracy        : {acc:.4f}",
                  f"Macro    P/R/F1 : {pm:.4f} / {rm:.4f} / {fm:.4f}",
                  f"Weighted P/R/F1 : {pw:.4f} / {rw:.4f} / {fw:.4f}", "",
                  classification_report(yt[k], pred[k], labels=ids, target_names=names[k],
                                        digits=4, zero_division=0), ""]

    both = ((pred["fruit"] == yt["fruit"]) & (pred["freshness"] == yt["freshness"])).mean()
    lines += ["## JOINT", f"Both heads correct on the same image: {both:.4f}", "",
              "Confusion matrices (rows = true, cols = predicted):"]
    for k in ["fruit", "freshness"]:
        lines += ["", f"[{k}] classes: {names[k]}", np.array2string(cms[k])]
    (out / "evaluation_report.txt").write_text("\n".join(lines), encoding="utf-8")
    plot_cms(cms, names, out / "confusion_matrices.png")
    print("\n".join(lines[:8]))
    print(f"\nSaved: {out / 'evaluation_report.txt'}, confusion_matrices.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits_dir", default="splits")
    ap.add_argument("--model", default="outputs/best_model.keras")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_batches", type=int, default=0, help="debug: only N batches")
    main(ap.parse_args())
