"""Render aggregate/development-only plots without holdout prediction or labels."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    artifact_dir = ROOT / "data/artifacts/completed"
    summary = json.loads((artifact_dir / "metrics.json").read_text())
    manifest = json.loads((artifact_dir / "split_manifest.json").read_text())
    raw = pd.read_csv(ROOT / "data/raw/titanic.csv")
    development = raw.loc[manifest["development_row_indices"]]
    missing = development.isna().sum().loc[lambda s: s > 0].sort_values()
    missing.plot(kind="barh", figsize=(7, 4), color="#4c78a8", title="Development missingness")
    plt.xlabel("Count")
    plt.tight_layout()
    plt.savefig(artifact_dir / "eda_missingness.png", dpi=140)
    plt.close()

    robustness = summary["development_cv_robustness"]["models"]
    comparison = pd.DataFrame({name: payload["mean"] for name, payload in robustness.items()}).T[["balanced_accuracy", "f1", "roc_auc"]]
    comparison.plot(kind="bar", ylim=(0, 1), figsize=(8, 4), color=["#59a14f", "#f28e2b", "#e15759"], title="Development-only 4-fold robustness")
    plt.ylabel("Mean score")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(artifact_dir / "validation_model_comparison.png", dpi=140)
    plt.close()

    plt.figure(figsize=(4, 4))
    matrix = summary["holdout"]["confusion_matrix"]
    plt.imshow(matrix, cmap="Blues")
    plt.title("Completed holdout confusion matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    for (i, j), value in __import__("numpy").ndenumerate(matrix):
        plt.text(j, i, int(value), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(artifact_dir / "holdout_confusion_matrix.png", dpi=140)
    plt.close()
    print("wrote three aggregate/development-only plots")


if __name__ == "__main__":
    main()
