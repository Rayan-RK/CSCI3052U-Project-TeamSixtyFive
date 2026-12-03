"""Regenerate Milestone 5 summary statistics from saved per-seed results.

This script summarizes existing measurements. It does not retrain models.
"""

from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "outputs" / "m5_raw_per_seed.csv"
HISTORICAL_FILE = ROOT / "outputs" / "m5_main_results.csv"
OUTPUT_DIR = ROOT / "outputs" / "reproduced"

METRICS = {
    "val_acc": "Validation Accuracy",
    "val_f1": "Validation Macro-F1",
    "ood_acc": "OOD Accuracy",
    "ood_f1": "OOD Macro-F1",
}


def summarize(values):
    """Return mean, sample SD, and two-sided 95% Student-t interval."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Metrics must contain finite values.")

    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    if len(values) < 2 or sd == 0:
        return mean, sd, mean, mean

    margin = stats.t.ppf(0.975, df=len(values) - 1) * sd / np.sqrt(len(values))
    return mean, sd, mean - margin, mean + margin


def parse_historical_summary(value):
    """Read mean, SD, and interval bounds from the historical display string."""
    match = re.fullmatch(
        r"\s*([-+\d.eE]+)\s*±\s*([-+\d.eE]+)\s*"
        r"\[\s*([-+\d.eE]+)\s*,\s*([-+\d.eE]+)\s*\]\s*",
        str(value),
    )
    if not match:
        raise ValueError(f"Unrecognized historical summary: {value!r}")
    return tuple(float(part) for part in match.groups())


def main():
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(f"Per-seed results not found: {INPUT_FILE}")

    raw = pd.read_csv(INPUT_FILE)
    required = {"model", "seed", *METRICS}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")
    if raw[["model", "seed"]].duplicated().any():
        raise ValueError("Input CSV contains duplicate model/seed rows.")

    rows = []
    for model, group in raw.groupby("model", sort=False):
        row = {"model": model, "seed_count": len(group)}
        for metric in METRICS:
            mean, sd, lower, upper = summarize(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = sd
            row[f"{metric}_ci95_lower"] = lower
            row[f"{metric}_ci95_upper"] = upper

        for metric in ("acc", "f1"):
            val_mean = row[f"val_{metric}_mean"]
            ood_mean = row[f"ood_{metric}_mean"]
            decline = val_mean - ood_mean
            row[f"{metric}_decline_absolute"] = decline
            row[f"{metric}_decline_relative"] = (
                decline / val_mean if val_mean != 0 else np.nan
            )
        rows.append(row)

    summary = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "main_results.csv"
    graph_path = OUTPUT_DIR / "model_comparison_ci.png"
    summary.to_csv(csv_path, index=False, float_format="%.10g")

    # Plot validation and geographic OOD Macro-F1 means with 95% t intervals.
    positions = np.arange(len(summary))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, metric, label, color in [
        (-width / 2, "val_f1", "Development validation", "#4C72B0"),
        (width / 2, "ood_f1", "Geographic OOD", "#DD8452"),
    ]:
        means = summary[f"{metric}_mean"].to_numpy()
        lows = means - summary[f"{metric}_ci95_lower"].to_numpy()
        highs = summary[f"{metric}_ci95_upper"].to_numpy() - means
        ax.bar(positions + offset, means, width, yerr=np.vstack([lows, highs]),
               capsize=4, label=label, color=color)
    ax.set_xticks(positions)
    ax.set_xticklabels(summary["model"], rotation=10, ha="right")
    ax.set_ylabel("Macro-F1 (mean with 95% Student-t CI)")
    ax.set_title("Development Validation vs. Geographic OOD")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(graph_path, dpi=300)
    plt.close(fig)

    # Compare the rounded values with the historical table without editing it.
    if not HISTORICAL_FILE.is_file():
        raise FileNotFoundError(f"Historical results table not found: {HISTORICAL_FILE}")
    historical = pd.read_csv(HISTORICAL_FILE).set_index("model")
    regenerated = summary.set_index("model")
    if set(historical.index) != set(regenerated.index):
        raise ValueError("Model names differ from the historical Milestone 5 table.")
    checks = []
    for model in historical.index:
        for metric, old_column in [
            ("val_acc", "val_acc"),
            ("val_f1", "val_macro_f1"),
            ("ood_acc", "ood_acc"),
            ("ood_f1", "ood_macro_f1"),
        ]:
            old_values = parse_historical_summary(historical.loc[model, old_column])
            new_values = tuple(
                regenerated.loc[model, f"{metric}_{suffix}"]
                for suffix in ("mean", "sd", "ci95_lower", "ci95_upper")
            )
            # Historical presentation rounds each statistic to four decimals.
            if not np.allclose(old_values, new_values, atol=0.000051, rtol=0):
                raise ValueError(
                    f"{model} {metric} does not match the historical table within rounding tolerance."
                )
            checks.append((model, metric))

    print("Regenerated results from saved per-seed metrics (no model retraining):")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nGeographic declines (validation mean minus OOD mean):")
    print(summary[["model", "acc_decline_absolute", "acc_decline_relative",
                   "f1_decline_absolute", "f1_decline_relative"]].to_string(
                       index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nVerified {len(checks)} metric summaries against the historical Milestone 5 table (±0.000051).")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved graph: {graph_path}")


if __name__ == "__main__":
    main()
