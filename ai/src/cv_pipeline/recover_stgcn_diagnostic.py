"""Continue a failed train-only overfit diagnostic without regularization.

This does not initialize any formal model or change scoring/decoding. Source
weights, source epoch, all 20 sample IDs, and content hashes are recorded. Formal
training remains independently initialized with its original dropout and budget.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .sequence import (CTCSignRecognizer, SentenceFeatureDataset, collate_sentences,
                       file_sha256, greedy_ctc_decode, sentence_provenance)
from .sentence_runtime import (LengthBucketBatchSampler, capture_rng, environment,
    load_sentence_checkpoint, preflight, restore_rng, write_json)
from .train_sequence import ctc_loss, evaluate_sequence_model, seed_everything


def recovery_model(source: dict) -> tuple[CTCSignRecognizer, dict]:
    if source.get("model_name") != "stgcn" or source.get("config", {}).get("diagnostic_samples", 0) < 1:
        raise ValueError("recovery requires a train-subset ST-GCN diagnostic checkpoint")
    model_args = {**source["model_args"], "dropout": 0.0}
    model = CTCSignRecognizer("stgcn", model_args, len(source["gloss_to_id"]))
    model.load_state_dict(source["model_state"], strict=True)
    return model, model_args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--target-wer", type=float, default=.05)
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.target_wer <= 1:
        parser.error("positive budget and target WER in [0,1] required")
    _, source = load_sentence_checkpoint(args.source_checkpoint, torch.device("cpu"))
    model, model_args = recovery_model(source)
    cfg = source["config"]
    manifest = Path(cfg["manifest"])
    if sentence_provenance(manifest, source["gloss_to_id"]) != source["provenance"]:
        raise ValueError("diagnostic manifest/vocabulary provenance changed")
    dataset = SentenceFeatureDataset(manifest, "train", source["gloss_to_id"], cache_features=True)
    dataset.records = dataset.records[:cfg["diagnostic_samples"]]
    info = preflight(dataset)
    if info["feature_set_sha256"] != cfg["feature_sets"]["train"]:
        raise ValueError("recovery must use exactly the original diagnostic feature set")
    contract = {"source_checkpoint_sha256": file_sha256(args.source_checkpoint),
        "source_epoch": source["epoch"], "source_path": str(args.source_checkpoint.resolve()),
        "source_diagnostic_samples": cfg["diagnostic_samples"],
        "sample_ids": [r["sample_id"] for r in dataset.records],
        "feature_set_sha256": info["feature_set_sha256"], "model_args": model_args,
        "lr": cfg["lr"], "weight_decay": 0.0, "batch_size": cfg["batch_size"],
        "epochs": args.epochs, "target_wer": args.target_wer,
        "diagnostic_only": True, "formal_initialization": "scratch; never use these weights",
        "reason": "separate optimization/regularization from ability to fit unchanged train20; remove diagnostic dropout and weight decay only"}
    path = args.output / "recovery-contract.json"
    if path.exists() and json.loads(path.read_text()) != contract:
        raise ValueError("diagnostic recovery contract changed")
    if args.output.exists() and any(args.output.iterdir()) and not path.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(path, contract)
    seed_everything(cfg["seed"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.0)
    batches = LengthBucketBatchSampler(info["lengths"], cfg["batch_size"], cfg["seed"])
    train = DataLoader(dataset, batch_sampler=batches, collate_fn=collate_sentences)
    evaluation = DataLoader(dataset, batch_size=cfg["batch_size"], collate_fn=collate_sentences)
    ids = {i: g for g, i in source["gloss_to_id"].items()}
    config = {**cfg, "output": str(args.output.resolve()), "dropout": 0.0,
        "weight_decay": 0.0, "model_args": model_args, "epochs": args.epochs,
        "diagnostic_recovery": contract, "selection_policy": "diagnostic_train_wer_then_loss-v1"}
    write_json(args.output / "config.json", config)
    write_json(args.output / "data-audit.json", {"train": info, "diagnostic_overfit": True})
    write_json(args.output / "environment.json", environment())
    history, start = [], 1
    last = args.output / "last.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        if state["config"]["diagnostic_recovery"] != contract:
            raise ValueError("checkpoint recovery contract differs")
        model.load_state_dict(state["model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        restore_rng(state["rng_state"])
        history, start = state["history"], state["epoch"] + 1
    for epoch in range(start, args.epochs + 1):
        if history and min(r["val_wer"] for r in history) <= args.target_wer:
            break
        batches.epoch = epoch
        model.train()
        total, seen = 0.0, 0
        for batch in train:
            optimizer.zero_grad(set_to_none=True)
            loss = ctc_loss(model(batch["features"], batch["frame_mask"]), batch, torch.device("cpu"))
            loss.mean().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach().sum())
            seen += len(batch["sample_ids"])
        metrics = evaluate_sequence_model(model, evaluation, torch.device("cpu"), ids)
        row = {"epoch": epoch, "train_loss": total / seen,
               **{"val_" + k: v for k, v in metrics.items()},
               "evaluation_partition": "train_subset_diagnostic", "source_epoch": source["epoch"]}
        previous = min(((r["val_wer"], r["val_loss"]) for r in history), default=(float("inf"), float("inf")))
        improved = (row["val_wer"], row["val_loss"]) < previous
        history.append(row)
        state = {**{k: source[k] for k in ("task", "pipeline_version", "gloss_to_id", "provenance")},
            "model_name": "stgcn", "model_args": model_args, "model_state": model.state_dict(),
            "config": config, "epoch": epoch, "history": history, "metrics": row,
            "optimizer_state": optimizer.state_dict(), "rng_state": capture_rng(), "transfer": None}
        for name in (["last.pt", "best.pt"] if improved else ["last.pt"]):
            partial = args.output / (name + ".partial")
            torch.save(state, partial)
            partial.replace(args.output / name)
        write_json(args.output / "history.json", history)
        print(json.dumps(row), flush=True)
    best = min(history, key=lambda r: (r["val_wer"], r["val_loss"]))
    if best["val_wer"] > args.target_wer:
        raise RuntimeError("unchanged diagnostic train20 still fails its original WER gate")
    model, checkpoint = load_sentence_checkpoint(args.output / "best.pt", torch.device("cpu"))
    rows = []
    with torch.inference_mode():
        for batch in evaluation:
            predictions = greedy_ctc_decode(model(batch["features"], batch["frame_mask"]), batch["input_lengths"], ids)
            rows.extend({"sample_id": sid, "reference_glosses": ref, "predicted_glosses": pred}
                        for sid, ref, pred in zip(batch["sample_ids"], batch["glosses"], predictions))
    actual = evaluate_sequence_model(model, evaluation, torch.device("cpu"), ids)
    if actual["wer"] > args.target_wer:
        raise RuntimeError("saved diagnostic checkpoint does not pass its gate")
    write_json(args.output / "gate.json", {"passed": True, "diagnostic_only": True,
        "checkpoint_sha256": file_sha256(args.output / "best.pt"), "source": contract,
        "recovery_epoch": checkpoint["epoch"], "metrics": actual, "predictions": rows})


if __name__ == "__main__":
    main()
