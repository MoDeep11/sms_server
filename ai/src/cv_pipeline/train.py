from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from .dataset import NPZShardDataset
from .model import GlossLSTM


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int
) -> tuple[float, float, float]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = total = correct = 0
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for features, mask, labels in loader:
        features, mask, labels = features.to(device), mask.to(device), labels.to(device)
        logits = model(features, mask)
        total_loss += loss_fn(logits, labels).item() * len(labels)
        predictions = logits.argmax(1)
        correct += (predictions == labels).sum().item()
        for truth, prediction in zip(labels.cpu(), predictions.cpu()):
            confusion[truth, prediction] += 1
        total += len(labels)
    tp = confusion.diag().float()
    precision = tp / confusion.sum(0).clamp_min(1)
    recall = tp / confusion.sum(1).clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    return total_loss / max(total, 1), correct / max(total, 1), f1.mean().item()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-checkpoint", type=Path, help="pretrained checkpoint for fine-tuning")
    args = parser.parse_args()
    seed_everything(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.data / "labels.json").read_text(encoding="utf-8"))
    train_set = NPZShardDataset(args.data, "train", shuffle=True, seed=args.seed)
    val_set = NPZShardDataset(args.data, "val")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
    first_features, _, _ = next(iter(train_loader))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GlossLSTM(
        input_size=first_features.shape[-1],
        num_classes=len(metadata["label_to_id"]),
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
    ).to(device)
    if args.init_checkpoint:
        initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        if initial["labels"]["label_to_id"] != metadata["label_to_id"]:
            raise ValueError("fine-tuning label map differs from pretraining label map")
        model.load_state_dict(initial["model_state"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = GradScaler("cuda", enabled=device.type == "cuda")
    best_accuracy = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_set.set_epoch(epoch)
        model.train()
        seen = correct = 0
        running_loss = 0.0
        for features, mask, labels in train_loader:
            features, mask, labels = features.to(device), mask.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=device.type == "cuda"):
                logits = model(features, mask)
                loss = loss_fn(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            seen += len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            running_loss += loss.item() * len(labels)
        scheduler.step()
        val_loss, val_accuracy, val_macro_f1 = evaluate(
            model, val_loader, device, len(metadata["label_to_id"])
        )
        metrics = {
            "epoch": epoch,
            "train_loss": running_loss / max(seen, 1),
            "train_accuracy": correct / max(seen, 1),
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_macro_f1,
        }
        history.append(metrics)
        print(json.dumps(metrics))
        checkpoint = {
            "model_state": model.state_dict(),
            "model_args": {
                "input_size": first_features.shape[-1],
                "num_classes": len(metadata["label_to_id"]),
                "hidden_size": args.hidden_size,
                "num_layers": args.num_layers,
            },
            "labels": metadata,
            "metrics": metrics,
        }
        torch.save(checkpoint, args.output / "last.pt")
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(checkpoint, args.output / "best.pt")
        (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
