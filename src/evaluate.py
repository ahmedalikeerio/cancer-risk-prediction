import json
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(model, X_test, y_test, label_encoder, report_dir: Path, figure_dir: Path):
    """Evaluate model and save metrics, text report, and confusion matrix figure."""
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    y_pred = model.predict(X_test)
    labels = list(label_encoder.classes_)

    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_test,
        y_pred,
        target_names=labels,
        zero_division=0,
    )

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "classification_report": report_dict,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "labels": labels,
    }

    high_index = labels.index("High") if "High" in labels else None
    if high_index is not None:
        cm = confusion_matrix(y_test, y_pred)
        high_total = int(cm[high_index].sum())
        high_correct = int(cm[high_index, high_index])
        metrics["high_risk_correct"] = high_correct
        metrics["high_risk_total"] = high_total
        metrics["high_risk_recall"] = high_correct / high_total if high_total else 0

    with open(report_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    with open(report_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    plot_confusion_matrix(metrics["confusion_matrix"], labels, figure_dir / "confusion_matrix.png")
    return metrics


def plot_confusion_matrix(cm, labels, save_path: Path):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i][j], ha="center", va="center")

    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
