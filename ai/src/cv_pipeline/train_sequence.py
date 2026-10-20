from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .model import MODEL_NAMES
from .sequence import (
    CTCSignRecognizer,
    SentenceFeatureDataset,
    collate_sentences,
    greedy_ctc_decode,
    read_gloss_vocabulary,
    sequence_metrics,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.inference_mode()
def evaluate_sequence_model(
    model: CTCSignRecognizer,
    loader: DataLoader,
    device: torch.device,
    id_to_gloss: dict[int, str],
) -> dict[str, float | int]:
    model.eval()
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=True, reduction="sum")
    losses = 0.0
    references: list[list[str]] = []
    hypotheses: list[list[str]] = []
    for batch in loader:
        features = batch["features"].to(device)
        masks = batch["frame_mask"].to(device)
        targets = batch["targets"].to(device)
        logits = model(features, masks)
        losses += float(loss_fn(
            logits.log_softmax(-1).transpose(0, 1), targets,
            batch["input_lengths"], batch["target_lengths"],
        ))
        references.extend(batch["glosses"])
        hypotheses.extend(greedy_ctc_decode(logits, batch["input_lengths"], id_to_gloss))
    return {"loss": losses / len(references), **sequence_metrics(references, hypotheses)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a continuous-sign CTC model on sentence features")
    parser.add_argument("--manifest", type=Path, required=True, help="signer-disjoint sentence JSONL")
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=MODEL_NAMES, default="bilstm")
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stopping", type=int, default=10)
    parser.add_argument("--init-isolated-checkpoint", type=Path)
    parser.add_argument("--freeze-encoder-epochs", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    arguments = parser.parse_args()
    seed_everything(arguments.seed)
    if arguments.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if arguments.device == "cuda" or (arguments.device == "auto" and torch.cuda.is_available()) else "cpu")
    gloss_to_id, id_to_gloss = read_gloss_vocabulary(arguments.vocabulary)
    train_set = SentenceFeatureDataset(arguments.manifest, "train", gloss_to_id)
    val_set = SentenceFeatureDataset(arguments.manifest, "val", gloss_to_id)
    sample = train_set[0]
    input_size = int(sample["features"].shape[1])
    model_args: dict[str, object] = {
        "input_size": input_size, "hidden_size": arguments.hidden_size,
        "num_layers": arguments.num_layers, "dropout": arguments.dropout,
    }
    if arguments.model == "bilstm":
        model_args["bidirectional"] = True
    elif arguments.model == "transformer":
        model_args["num_heads"] = arguments.num_heads
    elif arguments.model == "tcn":
        model_args["kernel_size"] = arguments.kernel_size
    model = CTCSignRecognizer(arguments.model, model_args, len(gloss_to_id)).to(device)
    if arguments.init_isolated_checkpoint:
        checkpoint = torch.load(arguments.init_isolated_checkpoint, map_location="cpu", weights_only=False)
        if checkpoint["labels"]["label_to_id"] != {label: index - 1 for label, index in gloss_to_id.items()}:
            raise ValueError("isolated checkpoint label map differs from sentence vocabulary")
        model.load_isolated_encoder(checkpoint)
    optimizer = torch.optim.AdamW(model.parameters(), lr=arguments.lr, weight_decay=arguments.weight_decay)
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    train_loader = DataLoader(
        train_set, batch_size=arguments.batch_size, shuffle=True,
        num_workers=arguments.workers, collate_fn=collate_sentences,
    )
    val_loader = DataLoader(
        val_set, batch_size=arguments.batch_size, shuffle=False,
        num_workers=arguments.workers, collate_fn=collate_sentences,
    )
    arguments.output.mkdir(parents=True, exist_ok=True)
    config = {
        **vars(arguments), "manifest": str(arguments.manifest.resolve()),
        "vocabulary": str(arguments.vocabulary.resolve()), "output": str(arguments.output.resolve()),
        "init_isolated_checkpoint": str(arguments.init_isolated_checkpoint.resolve()) if arguments.init_isolated_checkpoint else None,
        "device_resolved": str(device), "model_args": model_args,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "task": "continuous_sign_recognition_ctc",
    }
    (arguments.output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    history: list[dict[str, float | int]] = []
    best_wer = float("inf")
    stale_epochs = 0
    for epoch in range(1, arguments.epochs + 1):
        frozen = bool(arguments.init_isolated_checkpoint and epoch <= arguments.freeze_encoder_epochs)
        for parameter in model.encoder_parameters():
            parameter.requires_grad = not frozen
        model.train()
        loss_total = 0.0
        batches = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            features = batch["features"].to(device)
            masks = batch["frame_mask"].to(device)
            targets = batch["targets"].to(device)
            logits = model(features, masks)
            loss = loss_fn(
                logits.log_softmax(-1).transpose(0, 1), targets,
                batch["input_lengths"], batch["target_lengths"],
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_total += float(loss)
            batches += 1
        validation = evaluate_sequence_model(model, val_loader, device, id_to_gloss)
        metrics: dict[str, float | int] = {
            "epoch": epoch, "train_loss": loss_total / max(batches, 1),
            "val_loss": float(validation["loss"]), "val_wer": float(validation["wer"]),
            "val_sentence_exact_match": float(validation["sentence_exact_match"]),
            "encoder_frozen": int(frozen),
        }
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        improved = float(validation["wer"]) < best_wer - 1e-8
        if improved:
            best_wer = float(validation["wer"])
            stale_epochs = 0
        else:
            stale_epochs += 1
        checkpoint = {
            "epoch": epoch, "model_name": arguments.model, "model_args": model_args,
            "model_state": model.state_dict(), "gloss_to_id": gloss_to_id,
            "metrics": metrics, "best_wer": best_wer,
            "task": "continuous_sign_recognition_ctc",
            "fine_tuning": {
                "init_isolated_checkpoint": config["init_isolated_checkpoint"],
                "freeze_encoder_epochs": arguments.freeze_encoder_epochs,
            },
        }
        torch.save(checkpoint, arguments.output / "last.pt")
        if improved:
            torch.save(checkpoint, arguments.output / "best.pt")
        (arguments.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if stale_epochs >= arguments.early_stopping:
            break


if __name__ == "__main__":
    main()
