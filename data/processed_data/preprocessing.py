"""
FreshScan - Data Preprocessing (Eiad)
=====================================
Builds a clean manifest of the dataset, converts/validates images, removes
exact duplicates, and creates a stratified Train / Val / Test split with a
leakage check.

Agreed contract with the rest of the team:
    * Input image : RGB, 160 x 160
    * Fruit classes     : 8   (Softmax)
    * Freshness classes : 3   (Softmax)

Usage (Colab or local):
    python preprocessing.py --data_dir /content/AgriFreshNET --out_dir /content/splits

Notes (fixes by Merna):
    * day ranges in folder names ("Fresh Banana(1-4)") are removed -> exactly 8 fruit classes
    * split is GROUP-aware: an original image and its aug_<n>_<name> copies stay in the same
      split (random splitting leaked them across train/test)
    * val/test keep original photos only (use --keep_aug_in_eval to change)

Outputs in --out_dir:
    train.csv, val.csv, test.csv   (columns: path, fruit, freshness, fruit_id, freshness_id)
    class_labels.json              (name <-> id mappings, shared with model/backend)
    split_summary.csv              (counts per split / class)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold

# --------------------------------------------------------------------------- #
# Configuration (shared agreement)                                            #
# --------------------------------------------------------------------------- #
IMG_SIZE = 160
SEED = 42
VAL_SIZE = 0.15
TEST_SIZE = 0.15
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Augmented copies are named  aug_<n>_<original file name>  (same folder as the original).
AUG_RE = re.compile(r"^aug_\d+_(.+)$")

# Freshness names (3 classes). Edit to match Aya's class_labels.csv if she
# uses different names.  Keys are lower-case keywords found in folder names.
FRESHNESS_CLASSES = ["Fresh", "Semi-Fresh", "Rotten"]
FRESHNESS_ALIASES = {
    "fresh": "Fresh",
    "semi-fresh": "Semi-Fresh",
    "semi_fresh": "Semi-Fresh",
    "semifresh": "Semi-Fresh",
    "semi fresh": "Semi-Fresh",
    "medium": "Semi-Fresh",
    "half": "Semi-Fresh",
    "rotten": "Rotten",
    "spoiled": "Rotten",
    "stale": "Rotten",
}


# --------------------------------------------------------------------------- #
# Label parsing                                                               #
# --------------------------------------------------------------------------- #
def _normalise_freshness(token: str) -> str | None:
    t = token.strip().lower()
    if t in FRESHNESS_ALIASES:
        return FRESHNESS_ALIASES[t]
    # "semi-fresh" must be checked before "fresh" (substring clash)
    for alias in sorted(FRESHNESS_ALIASES, key=len, reverse=True):
        if alias in t:
            return FRESHNESS_ALIASES[alias]
    return None


def _clean_fruit(name: str) -> str:
    name = re.sub(r"\(.*?\)", " ", name)
    return re.sub(r"[\s_\-]+", " ", name).strip().title()


def parse_labels(img_path: Path, root: Path) -> tuple[str, str] | None:
    """Infer (fruit, freshness) from the folder structure.

    Supports the common layouts:
        root/<Fruit>/<Freshness>/img.jpg
        root/<Freshness>/<Fruit>/img.jpg
        root/<Fruit>_<Freshness>/img.jpg   (or "Fresh Banana", "Rotten-Apple" ...)
        root/<split>/<any of the above>    (an existing train/val/test level is ignored)
    Returns None if freshness cannot be identified (the image is reported, not guessed).
    """
    parts = [p for p in img_path.relative_to(root).parts[:-1]]
    parts = [p for p in parts if p.lower() not in {"train", "val", "valid", "validation", "test"}]
    if not parts:
        return None

    # Case A: two nested levels
    if len(parts) >= 2:
        a, b = parts[-2], parts[-1]
        fa, fb = _normalise_freshness(a), _normalise_freshness(b)
        if fb and not fa:
            return _clean_fruit(a), fb
        if fa and not fb:
            return _clean_fruit(b), fa

    # Case B: one folder containing both pieces
    folder = parts[-1]
    fresh = _normalise_freshness(folder)
    if fresh is None:
        return None
    fruit = folder.lower()
    for alias in sorted(FRESHNESS_ALIASES, key=len, reverse=True):
        fruit = fruit.replace(alias, " ")
    fruit = re.sub(r"\(.*?\)", " ", fruit)          # drop day ranges like "(1-4)" / "( 3-5)"
    fruit = re.sub(r"[\s_\-]+", " ", fruit).strip()
    if not fruit:
        return None
    return fruit.title(), fresh


# --------------------------------------------------------------------------- #
# Manifest + validation                                                       #
# --------------------------------------------------------------------------- #
def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def build_manifest(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scan data_dir. Returns (valid_df, problems_df)."""
    root = Path(data_dir)
    rows, problems = [], []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        labels = parse_labels(p, root)
        if labels is None:
            problems.append({"path": str(p), "reason": "cannot_parse_labels"})
            continue
        try:
            with Image.open(p) as im:
                im.verify()  # detects truncated / corrupted files
        except (UnidentifiedImageError, OSError, SyntaxError) as e:
            problems.append({"path": str(p), "reason": f"corrupted: {e}"})
            continue
        rows.append({"path": str(p), "fruit": labels[0], "freshness": labels[1], "md5": md5_of(p)})
    return pd.DataFrame(rows), pd.DataFrame(problems)


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Identical files would leak across splits, so keep one copy only."""
    before = len(df)
    df = df.drop_duplicates(subset="md5", keep="first").reset_index(drop=True)
    return df, before - len(df)


def make_label_maps(df: pd.DataFrame) -> dict:
    fruits = sorted(df["fruit"].unique())
    return {
        "fruit_classes": fruits,
        "freshness_classes": FRESHNESS_CLASSES,
        "fruit_to_id": {n: i for i, n in enumerate(fruits)},
        "freshness_to_id": {n: i for i, n in enumerate(FRESHNESS_CLASSES)},
    }


# --------------------------------------------------------------------------- #
# Split                                                                       #
# --------------------------------------------------------------------------- #
def add_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Add `group` (original image id) and `is_aug`. An original photo and all of its
    aug_<n>_<name> copies share one group, so they can never land in different splits."""
    names = df["path"].map(lambda p: Path(p).name)
    folders = df["path"].map(lambda p: Path(p).parent.name)
    m = names.map(AUG_RE.match)
    df = df.copy()
    df["is_aug"] = m.map(lambda x: x is not None)
    base = [x.group(1) if x else n for x, n in zip(m, names)]
    df["group"] = folders + "/" + pd.Series(base, index=df.index)
    return df


def stratified_split(df: pd.DataFrame):
    """Group-aware split, stratified on (fruit, freshness): ~70 / 15 / 15.
    Needs the `group` column from add_groups()."""
    strat = (df["fruit"] + "|" + df["freshness"]).values
    groups = df["group"].values
    # 7 folds -> one fold (~14.3%) = test; then 6 folds of the rest -> one fold = val
    rest_idx, test_idx = next(StratifiedGroupKFold(7, shuffle=True, random_state=SEED)
                              .split(df, strat, groups))
    rest = df.iloc[rest_idx]
    tr_idx, va_idx = next(StratifiedGroupKFold(6, shuffle=True, random_state=SEED)
                          .split(rest, strat[rest_idx], groups[rest_idx]))
    train = rest.iloc[tr_idx].sample(frac=1, random_state=SEED)
    return train.reset_index(drop=True), rest.iloc[va_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def check_no_leakage(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> None:
    sets = {"train": set(train["md5"]), "val": set(val["md5"]), "test": set(test["md5"])}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = sets[a] & sets[b]
        assert not overlap, f"DATA LEAKAGE: {len(overlap)} identical images in {a} and {b}"
    if "group" in train:
        gs = [set(d["group"]) for d in (train, val, test)]
        assert not (gs[0] & gs[1] or gs[0] & gs[2] or gs[1] & gs[2]), \
            "DATA LEAKAGE: an original image and its augmented copy are in different splits"
    paths = [set(d["path"]) for d in (train, val, test)]
    assert not (paths[0] & paths[1] or paths[0] & paths[2] or paths[1] & paths[2]), "path overlap"
    print("Leakage check passed: no overlap between train / val / test.")


def split_summary(train, val, test) -> pd.DataFrame:
    frames = []
    for name, d in [("train", train), ("val", val), ("test", test)]:
        g = d.groupby(["fruit", "freshness"]).size().rename("count").reset_index()
        g.insert(0, "split", name)
        frames.append(g)
    summary = pd.concat(frames, ignore_index=True)
    totals = summary.groupby("split")["count"].sum()
    total_row = pd.DataFrame(
        [{"split": s, "fruit": "ALL", "freshness": "ALL", "count": c} for s, c in totals.items()]
    )
    return pd.concat([summary, total_row], ignore_index=True)


# --------------------------------------------------------------------------- #
# Image-level preprocessing (used by data_loader.py and the backend)          #
# --------------------------------------------------------------------------- #
def load_and_prepare(path_or_file, size: int = IMG_SIZE):
    """Open any image -> RGB -> resize to size x size -> float32 in [0, 1].

    The backend (Ethar) must call this exact function so inference preprocessing
    matches training. Returns a numpy array of shape (size, size, 3).
    """
    import numpy as np

    with Image.open(path_or_file) as im:
        im = im.convert("RGB").resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype="float32") / 255.0


def build_augmentation():
    """Augmentation block (training only). Needs TensorFlow."""
    import tensorflow as tf

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
            tf.keras.layers.RandomBrightness(0.1, value_range=(0.0, 1.0)),
        ],
        name="augmentation",
    )


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def main(data_dir: str, out_dir: str, keep_aug_in_eval: bool = False) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df, problems = build_manifest(data_dir)
    if df.empty:
        raise SystemExit("No valid images found. Check --data_dir and the folder naming.")
    df, n_dupes = drop_exact_duplicates(df)
    df = add_groups(df)

    labels = make_label_maps(df)
    df["fruit_id"] = df["fruit"].map(labels["fruit_to_id"])
    df["freshness_id"] = df["freshness"].map(labels["freshness_to_id"])

    print(f"Valid images: {len(df)} | exact duplicates removed: {n_dupes} | problems: {len(problems)}")
    print(f"Fruit classes ({len(labels['fruit_classes'])}): {labels['fruit_classes']}")
    if len(labels["fruit_classes"]) != 8:
        print("WARNING: expected 8 fruit classes. Check folder names or merge/rename classes.")

    train, val, test = stratified_split(df)
    check_no_leakage(train, val, test)

    if not keep_aug_in_eval:  # val/test = original photos only -> more honest metrics
        val = val[~val["is_aug"]].reset_index(drop=True)
        test = test[~test["is_aug"]].reset_index(drop=True)

    keep = ["path", "fruit", "freshness", "fruit_id", "freshness_id"]
    for name, d in [("train", train), ("val", val), ("test", test)]:
        d[keep].to_csv(out / f"{name}.csv", index=False)
    split_summary(train, val, test).to_csv(out / "split_summary.csv", index=False)
    with open(out / "class_labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    if len(problems):
        problems.to_csv(out / "problem_files.csv", index=False)

    print(f"Sizes -> train: {len(train)}, val: {len(val)}, test: {len(test)}")
    print(f"Saved to {out.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="splits")
    ap.add_argument("--keep_aug_in_eval", action="store_true",
                    help="keep augmented copies in val/test too (default: originals only)")
    args = ap.parse_args()
    main(args.data_dir, args.out_dir, args.keep_aug_in_eval)
