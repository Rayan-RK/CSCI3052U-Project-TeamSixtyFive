
import argparse
import urllib.request
import zipfile
from pathlib import Path
from PIL import Image

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "outputs" / "geographic_manifest_rebuilt.csv"
RGB_ROOT = ROOT / "data" / "EuroSAT_RGB" / "EuroSAT_RGB"
OUTPUT = ROOT / "outputs" / "grouped_validation_results.csv"

SEED = 42


def ensure_eurosat_rgb():
    if RGB_ROOT.is_dir() and any(RGB_ROOT.iterdir()):
        return
    archive = ROOT / "data" / "EuroSAT.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading EuroSAT RGB...")
    urllib.request.urlretrieve("https://madm.dfki.de/files/sentinel/EuroSAT.zip", archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(RGB_ROOT.parent)
    nested = RGB_ROOT.parent / "2750"
    if nested.exists() and not RGB_ROOT.exists():
        nested.rename(RGB_ROOT)
    if not RGB_ROOT.is_dir():
        raise FileNotFoundError(f"Dataset not found at {RGB_ROOT}")
    archive.unlink()


def extract_flat_rgb(df):
    features = []
    for path in df["path"]:
        with Image.open(path) as img:
            features.append((np.asarray(img.convert("RGB").resize((16, 16)), dtype=np.float32) / 255.0).flatten())
    return np.asarray(features, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true", help="Validate manifest and folds without downloading images or training.")
    args = parser.parse_args()

    manifest = pd.read_csv(MANIFEST)

    data = manifest[
        manifest["candidate_partition"] == "development"
    ].copy().reset_index(drop=True)

    if len(data) != 17580:
        raise ValueError("Unexpected development sample count.")

    if data["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample identifiers detected.")

    if data["country_code"].isna().any():
        raise ValueError("Missing country assignments.")

    y = data["class"].to_numpy()
    groups = data["country_code"].to_numpy()
    classes = sorted(data["class"].unique())
    ood = manifest[manifest["candidate_partition"] == "ood_test"]
    if len(ood) != 6231 or set(groups) & set(ood["country_code"]):
        raise ValueError("Invalid OOD partition.")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(splitter.split(data, y, groups))
    for fold, (train_idx, val_idx) in enumerate(folds, 1):
        if set(groups[train_idx]) & set(groups[val_idx]):
            raise ValueError("Country overlap detected.")
        if set(y[train_idx]) != set(classes):
            raise ValueError(f"Missing training classes in fold {fold}.")
        print(f"Fold {fold}: {len(train_idx)} train, {len(val_idx)} validation; missing validation classes: {sorted(set(classes) - set(y[val_idx]))}")
    if args.check_only:
        print("Manifest and fold checks passed. No model training performed.")
        return
    ensure_eurosat_rgb()
    image_paths = {}
    for path in RGB_ROOT.glob("*/*"):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if path.stem in image_paths:
                raise ValueError(f"Duplicate image ID: {path.stem}")
            image_paths[path.stem] = path
    data["path"] = data["sample_id"].map(image_paths)
    if data["path"].isna().any():
        raise FileNotFoundError("Missing development images.")
    X = extract_flat_rgb(data)

    results = []

    for fold, (train_idx, val_idx) in enumerate(
        folds, start=1
    ):
        train_countries = set(groups[train_idx])
        val_countries = set(groups[val_idx])

        if train_countries & val_countries:
            raise ValueError("Country overlap detected.")

        if set(y[train_idx]) != set(classes):
            raise ValueError(f"Missing training classes in fold {fold}.")

        model = Pipeline([
            ("pca", PCA(
                n_components=100,
                random_state=SEED
            )),
            ("rf", RandomForestClassifier(
                n_estimators=400,
                max_depth=None,
                max_features="sqrt",
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1
            ))
        ])

        model.fit(X[train_idx], y[train_idx])
        predictions = model.predict(X[val_idx])

        accuracy = accuracy_score(y[val_idx], predictions)

        macro_f1 = f1_score(
            y[val_idx],
            predictions,
            labels=classes,
            average="macro",
            zero_division=0
        )

        results.append({
            "fold": fold,
            "train_samples": len(train_idx),
            "validation_samples": len(val_idx),
            "train_countries": ", ".join(sorted(train_countries)),
            "validation_countries": ", ".join(sorted(val_countries)),
            "missing_validation_classes": ", ".join(
                sorted(set(classes) - set(y[val_idx]))
            ),
            "accuracy": accuracy,
            "macro_f1": macro_f1
        })

        print(
            f"Fold {fold}: "
            f"Accuracy = {accuracy:.4f}, "
            f"Macro-F1 = {macro_f1:.4f}"
        )

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT, index=False)

    print("\nGrouped Validation Summary")
    print(f"Mean Accuracy: {results_df['accuracy'].mean():.4f}")
    print(f"Mean Macro-F1: {results_df['macro_f1'].mean():.4f}")
    print(f"Macro-F1 SD: {results_df['macro_f1'].std():.4f}")
    print(f"Results saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
