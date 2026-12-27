from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

def calculate_metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_precision": float(precision),
        "weighted_recall": float(recall),
        "weighted_f1": float(f1),
    }

def save_evaluation(name, y_true, y_pred, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = calculate_metrics(y_true, y_pred)
    metrics["classification_report"] = classification_report(
        y_true, y_pred, output_dict=True, zero_division=0
    )
    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    with open(output_dir / f"{safe_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred)).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(f"{name} - Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_dir / f"{safe_name}_confusion_matrix.png", dpi=140)
    plt.close(fig)
    return metrics
