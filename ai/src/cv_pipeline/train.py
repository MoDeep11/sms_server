from __future__ import annotations

import argparse
import json
import os
import platform
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from .dataset import NPZShardDataset
from .metrics import confusion_matrix, metrics_from_confusion
from .model import MODEL_NAMES, build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> dict[str, float]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = total = 0
    truths: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    for features, mask, labels in loader:
        features, mask, labels = features.to(device), mask.to(device), labels.to(device)
        logits = model(features, mask)
        total_loss += loss_fn(logits, labels).item() * len(labels)
        total += len(labels)
        truths.append(labels.cpu().numpy())
        predictions.append(logits.argmax(1).cpu().numpy())
    matrix = confusion_matrix(np.concatenate(truths), np.concatenate(predictions), num_classes)
    metrics = metrics_from_confusion(matrix)
    return {
        "loss": total_loss / max(total, 1),
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
    }


def _class_weights(dataset: NPZShardDataset, num_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.asarray([dataset.class_counts.get(index, 0) for index in range(num_classes)], dtype=np.float64)
    if (counts == 0).any():
        raise ValueError(f"training split has empty classes: {np.flatnonzero(counts == 0).tolist()}")
    weights = 1.0 / np.sqrt(counts)
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train comparable isolated-gloss models with macro-F1 checkpointing")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--model", choices=MODEL_NAMES, default="bilstm")
    parser.add_argument("--num-heads", type=int, default=4, help="Transformer attention heads")
    parser.add_argument("--kernel-size", type=int, default=3, help="TCN kernel size")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stopping", type=int, default=10)
    parser.add_argument("--checkpoint-metric", choices=("val_macro_f1",), default="val_macro_f1")
    parser.add_argument("--init-checkpoint", type=Path, help="pretrained checkpoint for fine-tuning")
    parser.add_argument(
        "--freeze-encoder-epochs", type=int, default=0,
        help="freeze the transferred encoder for the first N epochs",
    )
    parser.add_argument("--resume", type=Path, help="resume model, optimizer, scheduler and epoch")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    arguments = parser.parse_args()
    if arguments.init_checkpoint and arguments.resume:
        raise ValueError("choose either --init-checkpoint or --resume")
    seed_everything(arguments.seed)
    arguments.output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((arguments.data / "metadata.json").read_text(encoding="utf-8"))
    train_set = NPZShardDataset(
        arguments.data, "train", shuffle=True, seed=arguments.seed, augment=not arguments.no_augmentation
    )
    val_set = NPZShardDataset(arguments.data, "val")
    train_loader = DataLoader(
        train_set, batch_size=arguments.batch_size, num_workers=arguments.workers,
        pin_memory=torch.cuda.is_available(), persistent_workers=arguments.workers > 0,
    )
    val_loader = DataLoader(
        val_set, batch_size=arguments.batch_size, num_workers=arguments.workers,
        pin_memory=torch.cuda.is_available(), persistent_workers=arguments.workers > 0,
    )
    if arguments.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if arguments.device == "cuda" or (arguments.device == "auto" and torch.cuda.is_available()) else "cpu")
    num_classes = len(metadata["label_to_id"])
    model_args: dict[str, object] = {
        "input_size": int(metadata["feature_dim"]),
        "num_classes": num_classes,
        "hidden_size": arguments.hidden_size,
        "num_layers": arguments.num_layers,
        "dropout": arguments.dropout,
    }
    if arguments.model == "bilstm":
        model_args["bidirectional"] = True
    elif arguments.model == "transformer":
        model_args["num_heads"] = arguments.num_heads
    elif arguments.model == "tcn":
        model_args["kernel_size"] = arguments.kernel_size
    model = build_model(arguments.model, **model_args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=arguments.lr, weight_decay=arguments.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=arguments.epochs)
    loss_fn = nn.CrossEntropyLoss(weight=_class_weights(train_set, num_classes, device), label_smoothing=0.05)
    scaler = GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch = 1
    best_macro_f1 = -1.0
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []

    if arguments.init_checkpoint:
        initial = torch.load(arguments.init_checkpoint, map_location="cpu", weights_only=False)
        if initial["labels"]["label_to_id"] != metadata["label_to_id"]:
            raise ValueError("fine-tuning label map differs from pretraining label map")
        if str(initial.get("model_name") or "bilstm") != arguments.model:
            raise ValueError("fine-tuning checkpoint model architecture differs from --model")
        initial_split = initial["labels"].get("split_version")
        initial_root = initial["labels"].get("data_root")
        if initial_split == metadata.get("split_version") and initial_root and Path(initial_root).resolve() == arguments.data.resolve():
            raise ValueError("fine-tuning data must be a distinct target-domain dataset, not the pretraining dataset")
        model.load_state_dict(initial["model_state"])
    if arguments.resume:
        state = torch.load(arguments.resume, map_location=device, weights_only=False)
        if (
            state["labels"]["label_to_id"] != metadata["label_to_id"]
            or state["model_args"] != model_args
            or str(state.get("model_name") or "bilstm") != arguments.model
        ):
            raise ValueError("resume checkpoint is incompatible with this run")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        scaler.load_state_dict(state["scaler_state"])
        start_epoch = int(state["epoch"]) + 1
        best_macro_f1 = float(state["best_macro_f1"])
        epochs_without_improvement = int(state["epochs_without_improvement"])
        history_path = arguments.output / "history.json"
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))

    config = {
        **vars(arguments), "data": str(arguments.data), "output": str(arguments.output),
        "device_resolved": str(device), "model_name": arguments.model,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameter_count": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "split_version": metadata.get("split_version"),
    }
    for key in ("init_checkpoint", "resume"):
        config[key] = str(config[key]) if config[key] else None
    (arguments.output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    environment = {
        "python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(), "cuda_version": torch.version.cuda,
        "device": str(device), "cpu_count": os.cpu_count(),
    }
    (arguments.output / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    (arguments.output / "labels.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    for epoch in range(start_epoch, arguments.epochs + 1):
        freeze_encoder = bool(arguments.init_checkpoint and epoch <= arguments.freeze_encoder_epochs)
        for parameter in model.encoder_parameters():
            parameter.requires_grad = not freeze_encoder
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
        validation = evaluate(model, val_loader, device, num_classes)
        metrics: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": running_loss / max(seen, 1),
            "train_accuracy": correct / max(seen, 1),
            "val_loss": validation["loss"],
            "val_accuracy": validation["accuracy"],
            "val_macro_f1": validation["macro_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "encoder_frozen": int(freeze_encoder),
        }
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        improved = validation["macro_f1"] > best_macro_f1 + 1e-8
        if improved:
            best_macro_f1 = validation["macro_f1"]
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        checkpoint = {
            "epoch": epoch, "model_state": model.state_dict(), "model_args": model_args,
            "model_name": arguments.model,
            "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(), "labels": {**metadata, "data_root": str(arguments.data.resolve())}, "metrics": metrics,
            "best_macro_f1": best_macro_f1,
            "epochs_without_improvement": epochs_without_improvement,
            "fine_tuning": {
                "init_checkpoint": str(arguments.init_checkpoint.resolve()) if arguments.init_checkpoint else None,
                "freeze_encoder_epochs": arguments.freeze_encoder_epochs,
            },
        }
        torch.save(checkpoint, arguments.output / "last.pt")
        if improved:
            torch.save(checkpoint, arguments.output / "best.pt")
        (arguments.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if epochs_without_improvement >= arguments.early_stopping:
            print(json.dumps({"early_stopping": True, "epoch": epoch, "best_macro_f1": best_macro_f1}), flush=True)
            break


if __name__ == "__main__":
    main()
