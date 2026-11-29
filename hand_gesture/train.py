"""Train and evaluate GestureMLP from scratch on hand-landmark CSV data."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import (
    FEATURE_DIM,
    GESTURE_CLASSES,
    GestureLandmarkDataset,
    generate_synthetic_dataset,
    load_landmark_csv,
)
from .model import GestureMLP


def _stratified_split(labels: np.ndarray, seed: int = 42):
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    for cls in range(len(GESTURE_CLASSES)):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_train = max(1, int(round(n * 0.70)))
        n_val = max(1, int(round(n * 0.15)))
        if n_train + n_val >= n and n >= 3:
            n_val = 1
            n_train = n - 2
        train_idx.extend(idx[:n_train].tolist())
        val_idx.extend(idx[n_train:n_train + n_val].tolist())
        test_idx.extend(idx[n_train + n_val:].tolist())
    return np.asarray(train_idx), np.asarray(val_idx), np.asarray(test_idx)


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    n_classes = len(GESTURE_CLASSES)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    per_class = []
    f1s = []
    for c, name in enumerate(GESTURE_CLASSES):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        support = int(cm[c, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class.append({"label": name, "precision": prec, "recall": rec, "f1": f1, "support": support})
    acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    return {
        "accuracy": acc,
        "macro_f1": float(np.mean(f1s)),
        "sample_count": int(len(y_true)),
        "labels": list(GESTURE_CLASSES),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def _evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss, total = 0.0, 0
    y_true, y_pred = [], []
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += float(loss.item()) * len(y)
            total += len(y)
            y_true.extend(y.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
    metrics = _classification_metrics(np.asarray(y_true), np.asarray(y_pred))
    return total_loss / max(1, total), metrics


def train(args) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")

    data_csv = Path(args.data_csv)
    if args.generate_synthetic or not data_csv.is_file():
        generate_synthetic_dataset(data_csv, samples_per_class=args.samples_per_class, seed=args.seed)
        data_source = "synthetic_geometric_landmarks"
    else:
        data_source = f"csv:{data_csv.name}"

    landmarks, labels = load_landmark_csv(data_csv)
    train_idx, val_idx, test_idx = _stratified_split(labels, seed=args.seed)

    train_ds = GestureLandmarkDataset(landmarks[train_idx], labels[train_idx], augment=True, seed=args.seed)
    val_ds = GestureLandmarkDataset(landmarks[val_idx], labels[val_idx], augment=False)
    test_ds = GestureLandmarkDataset(landmarks[test_idx], labels[test_idx], augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = GestureMLP(input_dim=FEATURE_DIM, num_classes=len(GESTURE_CLASSES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_state = None
    best_key = (-1.0, float("-inf"))
    best_epoch = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * len(y)
            tr_correct += int((logits.argmax(dim=1) == y).sum().item())
            tr_total += len(y)
        val_loss, val_metrics = _evaluate(model, val_loader, criterion, device)
        key = (val_metrics["macro_f1"], -val_loss)
        if key > best_key:
            best_key = key
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append({
            "epoch": epoch,
            "train_loss": tr_loss / max(1, tr_total),
            "train_accuracy": tr_correct / max(1, tr_total),
            "val_loss": val_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "best_epoch": best_epoch,
        })

    model.load_state_dict(best_state)
    test_loss, test_metrics = _evaluate(model, test_loader, criterion, device)
    payload = {
        "model_state": best_state,
        "config": {
            "architecture": "GestureMLP-v1",
            "input_dim": FEATURE_DIM,
            "classes": list(GESTURE_CLASSES),
            "hidden_dims": [128, 64],
            "dropout": 0.25,
            "training": {
                "initialization": "random_from_scratch",
                "smoke_test": False,
                "epochs": args.epochs,
                "best_epoch": best_epoch,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "seed": args.seed,
                "data_source": data_source,
                "train_samples": int(len(train_idx)),
                "val_samples": int(len(val_idx)),
                "test_samples": int(len(test_idx)),
                "trained_utc": datetime.now(timezone.utc).isoformat(),
            },
        },
        "test_metrics": test_metrics,
    }
    torch.save(payload, output_dir / "best_model.pt")
    with (output_dir / "history.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump({"config": payload["config"], "test_loss": test_loss, "metrics": test_metrics}, handle, indent=2)
    with (output_dir / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred"] + list(GESTURE_CLASSES))
        for name, row in zip(GESTURE_CLASSES, test_metrics["confusion_matrix"]):
            writer.writerow([name] + row)
    print(f"Trained GestureMLP ({data_source}): best_epoch={best_epoch}, "
          f"test_acc={test_metrics['accuracy']:.4f}, test_macro_f1={test_metrics['macro_f1']:.4f}")
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-csv", type=Path, default=Path("data/hand_gesture/landmarks.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/hand_gesture"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--generate-synthetic", action="store_true")
    parser.add_argument("--samples-per-class", type=int, default=400)
    args = parser.parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
