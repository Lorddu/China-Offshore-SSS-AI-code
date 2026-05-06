import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


MODEL_CHOICES = ["resnet18", "efficientnet_b0", "vit_b_16"]


class ImageDataset(Dataset):
    def __init__(self, dataframe, dataset_root, class_to_idx, transform=None):
        self.df = dataframe.reset_index(drop=True).copy()
        self.dataset_root = Path(dataset_root)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        rel_path = row.get("benchmark_path", "")
        if not isinstance(rel_path, str) or rel_path.strip() == "":
            rel_path = row["release_path"]
        image = Image.open(self.dataset_root / rel_path).convert("RGB")
        label_name = row["benchmark_label"]
        label = self.class_to_idx[label_name]
        if self.transform is not None:
            image = self.transform(image)
        return image, label, row["image_id"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def get_transforms(image_size):
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tf, eval_tf


def build_model(model_name, num_classes):
    if model_name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    if model_name == "vit_b_16":
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model
    raise ValueError(model_name)


def make_dirs(path):
    dirs = {
        "root": path,
        "checkpoints": path / "checkpoints",
        "logs": path / "logs",
        "predictions": path / "predictions",
        "metrics": path / "metrics",
    }
    for item in dirs.values():
        item.mkdir(parents=True, exist_ok=True)
    return dirs


def class_weights(train_df, class_to_idx):
    counts = train_df["benchmark_label"].value_counts().to_dict()
    total = len(train_df)
    num_classes = len(class_to_idx)
    values = [total / (num_classes * counts.get(cls, 1)) for cls in class_to_idx]
    return torch.tensor(values, dtype=torch.float32)


def run_epoch(model, loader, criterion, optimizer, device, scaler, use_amp, train):
    model.train() if train else model.eval()
    total_loss = 0.0
    all_true = []
    all_pred = []
    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            with autocast("cuda", enabled=(use_amp and device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, labels)
            if train:
                if scaler is not None and use_amp and device.type == "cuda":
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
        total_loss += loss.item() * images.size(0)
        all_true.extend(labels.detach().cpu().numpy().tolist())
        all_pred.extend(logits.argmax(dim=1).detach().cpu().numpy().tolist())
    return total_loss / len(loader.dataset), accuracy_score(all_true, all_pred)


@torch.no_grad()
def predict(model, loader, device, idx_to_class, split_df):
    model.eval()
    rows = []
    info = split_df.set_index("image_id")
    for images, labels, image_ids in loader:
        images = images.to(device, non_blocking=True)
        probs = torch.softmax(model(images), dim=1).detach().cpu().numpy()
        preds = probs.argmax(axis=1)
        labels_np = labels.numpy()
        for i, image_id in enumerate(image_ids):
            meta = info.loc[image_id]
            true_label = idx_to_class[int(labels_np[i])]
            pred_label = idx_to_class[int(preds[i])]
            row = {
                "image_id": image_id,
                "region": meta["region"],
                "release_path": meta["release_path"],
                "benchmark_path": meta.get("benchmark_path", ""),
                "true_label": true_label,
                "pred_label": pred_label,
                "true_class_index": int(labels_np[i]),
                "pred_class_index": int(preds[i]),
                "correct": true_label == pred_label,
            }
            for class_idx, class_name in idx_to_class.items():
                row[f"prob_{class_name}"] = float(probs[i, class_idx])
            rows.append(row)
    return pd.DataFrame(rows)


def metrics_from_predictions(pred_df, class_names):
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
                "precision": report[cls]["precision"],
                "recall": report[cls]["recall"],
                "f1_score": report[cls]["f1-score"],
                "support": report[cls]["support"],
            }
            for cls in class_names
        ]
    )
    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    cm_counts = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_norm = cm_counts.div(cm_counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    return overall, per_class, cm_counts, cm_norm


def train_model(model_name, dataset_root, split_df, class_names, output_root, args, device):
    dirs = make_dirs(output_root / model_name)
    class_to_idx = {cls: i for i, cls in enumerate(class_names)}
    idx_to_class = {i: cls for cls, i in class_to_idx.items()}
    train_df = split_df[split_df["split"] == "train"].copy()
    val_df = split_df[split_df["split"] == "val"].copy()
    test_df = split_df[split_df["split"] == "test"].copy()
    train_tf, eval_tf = get_transforms(args.image_size)
    train_ds = ImageDataset(train_df, dataset_root, class_to_idx, train_tf)
    val_ds = ImageDataset(val_df, dataset_root, class_to_idx, eval_tf)
    test_ds = ImageDataset(test_df, dataset_root, class_to_idx, eval_tf)
    loader_args = {"batch_size": args.batch_size, "num_workers": args.num_workers, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args)
    model = build_model(model_name, len(class_names)).to(device)
    if args.use_class_weights:
        weights = class_weights(train_df, class_to_idx).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        pd.DataFrame({"class_name": class_names, "class_weight": weights.detach().cpu().numpy()}).to_csv(dirs["metrics"] / "class_weights.csv", index=False)
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler(enabled=(args.use_amp and device.type == "cuda"))
    best_val_macro_f1 = -1.0
    best_epoch = -1
    no_improve = 0
    epoch_rows = []
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, scaler, args.use_amp, True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, None, device, None, args.use_amp, False)
        val_pred = predict(model, val_loader, device, idx_to_class, val_df)
        val_overall, _, _, _ = metrics_from_predictions(val_pred, class_names)
        val_macro_f1 = val_overall["macro_f1"]
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_macro_f1,
            "val_weighted_f1": val_overall["weighted_f1"],
            "learning_rate": lr,
            "epoch_time_sec": time.time() - start,
        }
        epoch_rows.append(row)
        pd.DataFrame(epoch_rows).to_csv(dirs["logs"] / "epoch_metrics.csv", index=False)
        print(f"{model_name} epoch {epoch}/{args.epochs} train_loss={train_loss:.4f} val_macro_f1={val_macro_f1:.4f}")
        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch
            no_improve = 0
            torch.save({"model_name": model_name, "model_state_dict": model.state_dict(), "class_names": class_names, "best_epoch": best_epoch, "best_val_macro_f1": best_val_macro_f1}, dirs["checkpoints"] / "best_model.pth")
        else:
            no_improve += 1
        torch.save({"model_name": model_name, "model_state_dict": model.state_dict(), "class_names": class_names, "epoch": epoch}, dirs["checkpoints"] / "last_model.pth")
        if no_improve >= args.patience:
            break
    checkpoint = torch.load(dirs["checkpoints"] / "best_model.pth", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    val_pred = predict(model, val_loader, device, idx_to_class, val_df)
    test_pred = predict(model, test_loader, device, idx_to_class, test_df)
    val_pred.to_csv(dirs["predictions"] / "val_predictions.csv", index=False)
    test_pred.to_csv(dirs["predictions"] / "test_predictions.csv", index=False)
    test_overall, per_class, cm_counts, cm_norm = metrics_from_predictions(test_pred, class_names)
    test_overall.update({"model": model_name, "best_epoch": best_epoch, "best_val_macro_f1": best_val_macro_f1, "epochs_trained": len(epoch_rows)})
    with (dirs["metrics"] / "final_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(test_overall, f, indent=2)
    pd.DataFrame([test_overall]).to_csv(dirs["metrics"] / "final_metrics.csv", index=False)
    per_class.to_csv(dirs["metrics"] / "per_class_metrics.csv", index=False)
    cm_counts.to_csv(dirs["metrics"] / "confusion_matrix_counts.csv")
    cm_norm.to_csv(dirs["metrics"] / "confusion_matrix_normalized.csv")
    return test_overall


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split-csv", default="")
    parser.add_argument("--models", nargs="+", default=MODEL_CHOICES, choices=MODEL_CHOICES)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260429)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    args.use_class_weights = not args.no_class_weights
    args.use_amp = not args.no_amp
    return args


def main():
    args = parse_args()
    set_seed(args.seed)
    dataset_root = Path(args.dataset_root).resolve()
    output_root = Path(args.output_dir).resolve()
    split_csv = Path(args.split_csv).resolve() if args.split_csv else dataset_root / "metadata" / "train_val_test_split.csv"
    output_root.mkdir(parents=True, exist_ok=True)
    split_df = pd.read_csv(split_csv)
    class_names = sorted(split_df["benchmark_label"].dropna().unique().tolist())
    pd.DataFrame({"class_index": range(len(class_names)), "class_name": class_names}).to_csv(output_root / "class_index_mapping.csv", index=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for model_name in args.models:
        results.append(train_model(model_name, dataset_root, split_df, class_names, output_root, args, device))
    summary_dir = output_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(summary_dir / "model_comparison_metrics.csv", index=False)


if __name__ == "__main__":
    main()
