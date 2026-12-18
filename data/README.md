# data/ – FreshScan Dataset

Maintained by: Aya (Dataset Collection \& Research).

## Source

**AgriFreshNET Freshness and Shelf-Life Image Dataset** (Mendeley Data, Version 1)

* DOI: 10.17632/42m5tb7yv9.1 – https://data.mendeley.com/datasets/42m5tb7yv9/1
* License: **CC BY 4.0** (free to use with attribution; credit in the project README and presentation)
* Citation: Risdin, F., Salauddin, H., Tufa, T. A., \& Hossain, M. J. (2026). *AgriFreshNET Freshness and Shelf-Life Image Dataset* (Version 1) \[Data set]. Mendeley Data. https://doi.org/10.17632/42m5tb7yv9.1

We use the **Processed\_Data.zip** package from the source.

## Classes

* **8 fruit/produce classes:** banana, bittermelon, cucumber, eggplant, orange, papaya, pineapple, tomato
* **3 freshness classes:** fresh, semi\_fresh, rotten
* **24 folders total**, 590 images each, **14,160 images** in total (RGB, 512 × 512 in the files we sampled)

## Files in this folder

|File|Purpose|
|-|-|
|`class\_labels.csv`|Single source of truth: maps every original folder name to clean labels, IDs and display names|
|`labels.json`|Same labels in JSON for the model and backend (`fruit\_classes`, `freshness\_classes`, `input\_size`)|
|`sample\_images/`|24 test images, one per class (named `<fruit>\_<freshness>.jpg`) for API/frontend testing|
|`processed\_data/`|Full dataset location (**not stored in Git**, see below)|

Use these names everywhere (model, API, frontend). In the API response: `fruit` = Banana, … and `freshness` = Fresh / Semi-Fresh / Rotten.

## Getting the full dataset (not in Git)

`Processed\_Data.zip` is about 348 MB, which is too big for a normal GitHub repository (files over 100 MB are rejected). Download it here:

**Download link:** `https://drive.google.com/file/d/1BgRRTk12oQezMosqPlcuOXwBJ9dWo3FM/view?usp=drivesdk`

Then unzip it inside `data/processed\_data/`. The zip contains one top-level folder called `Processed`, so the images end up in `data/processed\_data/Processed/<original folder name>/`. The `data/processed\_data/` folder is ignored by Git (see `.gitignore` below).

## Things to watch out for

1. **Folder names are inconsistent** (`Semi Fresh`, `Semi fresh`, `Semi\_Fresh`, `eggplant` in lowercase, a stray space in one name). Do not parse them manually, use `class\_labels.csv` (column `folder\_name` gives the exact original name).
2. **Augmented images are already included.** About 63% of the files (8,943 of 14,160, counted by the `aug\_` filename prefix) are augmented copies. Keep each original image together with its `aug\_` copies in the same split (Train / Validation / Test), otherwise the test accuracy will be inflated. The `Fresh Tomato` folder has no `aug\_` files by name, so check it separately.
3. **Images are 512 × 512** and must be resized to the agreed 160 × 160.
4. The numbers in parentheses in folder names (e.g. `(1-4)`) are approximate shelf-life in days, not image counts. They are in the `shelf\_life\_days` column, but the model does not predict them.

## Suggested `.gitignore` lines (repo root)

```
data/processed\_data/\*
!data/processed\_data/README.md
```

