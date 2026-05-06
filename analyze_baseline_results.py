import argparse
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support


CLASS_ABBR = {
    "engineering_platform": "EP",
    "hard_negative": "HN",
    "pipeline_or_cable": "POC",
    "riprap": "RP",
    "sand_wave": "SW",
    "scour_mark": "SM",
    "seabed_surface": "SS",
    "trench_gully": "TG",
    "underwater_residual_mound": "URM",
}


def class_label(name):
    return CLASS_ABBR.get(str(name), str(name))


def save_tiff(fig, path, dpi):
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=dpi, format="png", facecolor="white", bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    with Image.open(buffer) as im:
        im.convert("RGB").save(path, format="TIFF", dpi=(dpi, dpi), compression="tiff_lzw")
    buffer.close()


def read_class_names(output_root, model_names):
    mapping_path = output_root / "class_index_mapping.csv"
    if mapping_path.exists():
        df = pd.read_csv(mapping_path)
        return df.sort_values("class_index")["class_name"].tolist()
    for model_name in model_names:
        pred_path = output_root / model_name / "predictions" / "test_predictions.csv"
        if pred_path.exists():
            df = pd.read_csv(pred_path)
            return sorted(df["true_label"].dropna().unique().tolist())
    raise FileNotFoundError("class_index_mapping.csv")


def calculate_metrics(pred_df, class_names):
    y_true = pred_df["true_label"].tolist()
    y_pred = pred_df["pred_label"].tolist()
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, labels=class_names, average="macro", zero_division=0)
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, labels=class_names, average="weighted", zero_division=0)
    overall = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_macro),
        "macro_recall": float(recall_macro),
        "macro_f1": float(f1_macro),
        "weighted_precision": float(precision_weighted),
        "weighted_recall": float(recall_weighted),
        "weighted_f1": float(f1_weighted),
        "num_samples": int(len(pred_df)),
    }
    report = classification_report(y_true, y_pred, labels=class_names, output_dict=True, zero_division=0)
    per_class = pd.DataFrame(
        [
            {
                "class_name": cls,
                "class_abbr": class_label(cls),
                "precision": report[cls]["precision"],
                "recall": report[cls]["recall"],
                "f1_score": report[cls]["f1-score"],
                "support": report[cls]["support"],
            }
            for cls in class_names
        ]
    )
    cm_counts = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=class_names), index=class_names, columns=class_names)
    cm_norm = cm_counts.div(cm_counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    return overall, per_class, cm_counts, cm_norm


def add_prediction_details(pred_df):
    df = pred_df.copy()
    prob_cols = [c for c in df.columns if c.startswith("prob_")]
    if prob_cols:
        probs = df[prob_cols].to_numpy(dtype=float)
        df["top1_confidence"] = probs.max(axis=1)
        true_probs = []
        for _, row in df.iterrows():
            col = "prob_" + str(row["true_label"])
            true_probs.append(float(row[col]) if col in df.columns else np.nan)
        df["true_label_probability"] = true_probs
    else:
        df["top1_confidence"] = np.nan
        df["true_label_probability"] = np.nan
    df["error_type"] = np.where(df["correct"].astype(bool), "correct", df["true_label"] + "_to_" + df["pred_label"])
    return df


def plot_training_curves(output_root, model_names, figures_dir, dpi):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for model_name in model_names:
        path = output_root / model_name / "logs" / "epoch_metrics.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        axes[0].plot(df["epoch"], df["train_loss"], label=f"{model_name} train")
        axes[0].plot(df["epoch"], df["val_loss"], linestyle="--", label=f"{model_name} val")
        axes[1].plot(df["epoch"], df["train_accuracy"] * 100.0, label=f"{model_name} train")
        axes[1].plot(df["epoch"], df["val_accuracy"] * 100.0, linestyle="--", label=f"{model_name} val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    for ax in axes:
        ax.legend(frameon=False, fontsize=6, ncol=1)
        ax.grid(alpha=0.25)
    save_tiff(fig, figures_dir / "training_curves.tiff", dpi)


def plot_model_comparison(summary, figures_dir, dpi):
    metrics = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    plot_df = summary.melt(id_vars="model", value_vars=metrics, var_name="metric", value_name="score")
    plot_df["score"] *= 100.0
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    sns.barplot(data=plot_df, x="metric", y="score", hue="model", ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(max(0, plot_df["score"].min() - 5), 100)
    ax.legend(frameon=False, loc="upper right", ncol=1, fontsize=7)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=6, padding=2)
    save_tiff(fig, figures_dir / "model_metric_comparison.tiff", dpi)


def plot_confusion(cm_counts, class_names, figures_dir, dpi, model_name):
    labels = [class_label(c) for c in class_names]
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(cm_counts, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, cbar=True, ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    save_tiff(fig, figures_dir / f"{model_name}_confusion_matrix_counts.tiff", dpi)


def analyze(output_root, model_names, dpi):
    output_root = Path(output_root).resolve()
    summary_dir = output_root / "analysis_summary"
    figures_dir = output_root / "analysis_figures"
    summary_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    class_names = read_class_names(output_root, model_names)
    rows = []
    for model_name in model_names:
        pred_path = output_root / model_name / "predictions" / "test_predictions.csv"
        if not pred_path.exists():
            continue
        pred_df = pd.read_csv(pred_path)
        detailed = add_prediction_details(pred_df)
        detailed.to_csv(summary_dir / f"{model_name}_test_predictions_detailed.csv", index=False)
        detailed[~detailed["correct"].astype(bool)].to_csv(summary_dir / f"{model_name}_test_errors.csv", index=False)
        overall, per_class, cm_counts, cm_norm = calculate_metrics(pred_df, class_names)
        overall["model"] = model_name
        rows.append(overall)
        per_class.to_csv(summary_dir / f"{model_name}_per_class_metrics.csv", index=False)
        cm_counts.to_csv(summary_dir / f"{model_name}_confusion_matrix_counts.csv")
        cm_norm.to_csv(summary_dir / f"{model_name}_confusion_matrix_normalized.csv")
        plot_confusion(cm_counts, class_names, figures_dir, dpi, model_name)
    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary.to_csv(summary_dir / "model_comparison_metrics.csv", index=False)
        percent_cols = [c for c in summary.columns if c not in ["model", "num_samples"]]
        percent_summary = summary.copy()
        percent_summary[percent_cols] = percent_summary[percent_cols] * 100.0
        percent_summary.to_csv(summary_dir / "model_comparison_metrics_percent.csv", index=False)
        plot_model_comparison(summary, figures_dir, dpi)
    plot_training_curves(output_root, model_names, figures_dir, dpi)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--models", nargs="+", default=["resnet18", "efficientnet_b0", "vit_b_16"])
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    analyze(args.output_root, args.models, args.dpi)


if __name__ == "__main__":
    main()
