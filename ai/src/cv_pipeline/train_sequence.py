"""Train a variable-length sentence BiLSTM-CTC, selecting by validation gloss WER."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .sequence import (
    CTCSignRecognizer, SENTENCE_PIPELINE_VERSION, TASK, SentenceFeatureDataset,
    collate_sentences, greedy_ctc_decode, read_gloss_vocabulary,
    read_sentence_manifest, sentence_provenance, sequence_metrics,
)
from .sentence_runtime import (
    LengthBucketBatchSampler, capture_rng, check_official_signers, environment,
    initialize_encoder, preflight, resolve_device, restore_rng, write_json,
)
from .sentence_metrics import aligned_quality


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ctc_loss(logits: torch.Tensor, batch: dict, device: torch.device) -> torch.Tensor:
    losses = nn.CTCLoss(blank=0, zero_infinity=False, reduction="none")(
        logits.log_softmax(-1).transpose(0, 1), batch["targets"].to(device),
        batch["input_lengths"], batch["target_lengths"],
    )
    if not torch.isfinite(losses).all():
        raise FloatingPointError(f"nonfinite CTC loss: {batch['sample_ids']}")
    # Same per-target-length normalization as CTCLoss(reduction='mean').
    return losses / batch["target_lengths"].to(device).clamp_min(1)


@torch.inference_mode()
def evaluate_sequence_model(model, loader, device, id_to_gloss) -> dict:
    model.eval()
    losses, references, hypotheses = 0.0, [], []
    for batch in loader:
        logits = model(batch["features"].to(device), batch["frame_mask"].to(device))
        losses += float(ctc_loss(logits, batch, device).sum())
        references.extend(batch["glosses"])
        hypotheses.extend(greedy_ctc_decode(logits, batch["input_lengths"], id_to_gloss))
    multi = [i for i, ref in enumerate(references) if len(ref) >= 2]
    vocabulary = [id_to_gloss[i] for i in sorted(id_to_gloss)]
    quality = aligned_quality(references, hypotheses, vocabulary)
    multi_quality = aligned_quality([references[i] for i in multi], [hypotheses[i] for i in multi], vocabulary)
    return {"loss": losses / len(references), **sequence_metrics(references, hypotheses),
            "multi_wer": multi_quality["wer"],
            "aligned_token_macro_f1_ref_supported": quality["aligned_token_macro_f1_ref_supported"],
            "multi_aligned_token_macro_f1_ref_supported": multi_quality["aligned_token_macro_f1_ref_supported"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("bilstm", "tcn", "stgcn"), default="bilstm")
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--cpu-backend", choices=("packed", "dense-directions-v1"), default="packed")
    parser.add_argument("--tcn-kernel-size", type=int, default=3)
    parser.add_argument("--tcn-dilations", nargs="+", type=int)
    parser.add_argument("--tcn-mode", choices=("noncausal", "causal"), default="noncausal")
    parser.add_argument("--tcn-norm", choices=("layernorm",), default="layernorm")
    parser.add_argument("--stgcn-node-width", type=int, default=64)
    parser.add_argument("--stgcn-blocks", type=int, default=4)
    parser.add_argument("--stgcn-kernel-size", type=int, default=9)
    parser.add_argument("--stgcn-dilations", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--stgcn-global-width", type=int, default=128)
    parser.add_argument("--stgcn-fusion-width", type=int, default=256)
    parser.add_argument("--stgcn-graph-mode", choices=("physical", "self-only"), default="physical")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cache-features", action="store_true", help="keep verified feature tensors in RAM after preflight")
    parser.add_argument("--progress-every-batches", type=int, default=100,
                        help="emit progress without changing optimization or checkpoint selection")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stopping", type=int, default=10)
    parser.add_argument("--init-isolated-checkpoint", type=Path)
    parser.add_argument("--freeze-encoder-epochs", type=int, default=0)
    parser.add_argument("--resume", type=Path, help="resume last.pt at the next complete epoch; same output/config required")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--preflight-only", action="store_true", help="check train/val inputs without model construction or training")
    parser.add_argument("--diagnostic-samples", type=int, default=0,
                        help="overfit this many train samples; score on the same subset; checkpoint cannot be used for final test")
    parser.add_argument("--diagnostic-target-wer", type=float,
                        help="stop a diagnostic-only run after attaining this train WER")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if (min(args.epochs, args.batch_size, args.hidden_size, args.num_layers, args.early_stopping) < 1
            or args.workers < 0 or args.diagnostic_samples < 0 or args.freeze_encoder_epochs < 0
            or args.progress_every_batches < 1 or not 0 <= args.dropout < 1
            or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.weight_decay) or args.weight_decay < 0):
        parser.error("invalid training dimensions, epochs, optimizer or dropout settings")
    if args.freeze_encoder_epochs and not (args.init_isolated_checkpoint or args.resume):
        parser.error("freezing an untrained scratch encoder is not supported")
    if args.resume and args.init_isolated_checkpoint:
        parser.error("--resume and --init-isolated-checkpoint are mutually exclusive")
    if args.diagnostic_target_wer is not None and (not args.diagnostic_samples or not 0 <= args.diagnostic_target_wer <= 1):
        parser.error("diagnostic target WER requires a diagnostic subset and a value in [0,1]")
    if args.model == "tcn":
        if args.init_isolated_checkpoint or args.freeze_encoder_epochs:
            parser.error("sentence TCN starts from scratch; isolated TCN has a different encoder contract")
        if args.cpu_backend != "packed":
            parser.error("--cpu-backend is a BiLSTM-only setting")
        if args.tcn_kernel_size < 1 or args.tcn_kernel_size % 2 == 0:
            parser.error("TCN kernel must be positive and odd")
        if args.tcn_dilations is not None and (len(args.tcn_dilations) != args.num_layers or min(args.tcn_dilations) < 1):
            parser.error("one positive dilation per TCN block is required")
    if args.model == "stgcn":
        if args.init_isolated_checkpoint or args.freeze_encoder_epochs or args.cpu_backend != "packed":
            parser.error("sentence ST-GCN uses a new scratch encoder; no BiLSTM backend or isolated warm-start")
        if (min(args.stgcn_node_width, args.stgcn_blocks, args.stgcn_global_width, args.stgcn_fusion_width) < 1
                or args.stgcn_kernel_size < 1 or args.stgcn_kernel_size % 2 == 0
                or len(args.stgcn_dilations) != args.stgcn_blocks or min(args.stgcn_dilations) < 1):
            parser.error("invalid ST-GCN dimensions/kernel/dilations")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError("use a new output directory, or explicitly --resume its last.pt")
    gloss_to_id, id_to_gloss = read_gloss_vocabulary(args.vocabulary)
    records = read_sentence_manifest(args.manifest)
    check_official_signers(records)
    provenance = sentence_provenance(args.manifest, gloss_to_id)
    train_set = SentenceFeatureDataset(args.manifest, "train", gloss_to_id, cache_features=args.cache_features)
    if args.diagnostic_samples:
        train_set.records = train_set.records[:args.diagnostic_samples]
        val_set = train_set
    else:
        val_set = SentenceFeatureDataset(args.manifest, "val", gloss_to_id, cache_features=args.cache_features)
    train_info, val_info = preflight(train_set), preflight(val_set)
    absent = sorted(set(gloss_to_id) - set(train_info["gloss_support"]))
    if absent and not args.diagnostic_samples:
        raise ValueError(f"vocabulary has no training support for {len(absent)} glosses: {absent}; complete downloads/coverage audit first")
    data_info = {"train": train_info, "val": val_info, "diagnostic_overfit": bool(args.diagnostic_samples),
                 "excluded_oov": {s: sum(r["split"] == s and not r["in_vocabulary"] for r in records) for s in ("train", "val")}}
    if args.preflight_only:
        print(json.dumps(data_info, ensure_ascii=False))
        return
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    seed_everything(args.seed)
    device = resolve_device(args.device)
    model_args = {"input_size": 465, "hidden_size": args.hidden_size, "num_layers": args.num_layers,
                  "dropout": args.dropout, "bidirectional": True, "sentence_cpu_backend": args.cpu_backend}
    if args.model == "tcn":
        from .sentence_tcn import MODEL_CONTRACT_VERSION
        model_args = {"input_size": 465, "hidden_size": args.hidden_size, "num_layers": args.num_layers,
                      "dropout": args.dropout, "kernel_size": args.tcn_kernel_size,
                      "dilations": args.tcn_dilations or [2 ** i for i in range(args.num_layers)],
                      "mode": args.tcn_mode, "norm": args.tcn_norm,
                      "model_contract_version": MODEL_CONTRACT_VERSION}
    if args.model == "stgcn":
        from .sentence_stgcn import MODEL_CONTRACT_VERSION, canonical_graph, graph_digest
        model_args = {"input_size": 465, "node_width": args.stgcn_node_width,
                      "num_layers": args.stgcn_blocks, "dropout": args.dropout,
                      "kernel_size": args.stgcn_kernel_size, "dilations": args.stgcn_dilations,
                      "global_width": args.stgcn_global_width, "fusion_width": args.stgcn_fusion_width,
                      "graph_sha256": graph_digest(canonical_graph()), "graph_mode": args.stgcn_graph_mode,
                      "model_contract_version": MODEL_CONTRACT_VERSION}
    model = CTCSignRecognizer(args.model, model_args, len(gloss_to_id)).to(device)
    transfer = initialize_encoder(model, args.init_isolated_checkpoint) if args.init_isolated_checkpoint else None
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    train_batches = LengthBucketBatchSampler(train_info["lengths"], args.batch_size, args.seed)
    train_loader = DataLoader(train_set, batch_sampler=train_batches, num_workers=args.workers, collate_fn=collate_sentences)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate_sentences)
    config = {key: str(value.resolve()) if isinstance(value, Path) else value for key, value in vars(args).items()}
    if args.progress_every_batches == 100:
        del config["progress_every_batches"]
    if args.diagnostic_target_wer is None:
        del config["diagnostic_target_wer"]
    if args.model != "stgcn":
        for key in list(config):
            if key.startswith("stgcn_"):
                del config[key]
    if args.model == "bilstm":
        # Preserve the configuration identity of existing BiLSTM resumes.
        for key in list(config):
            if key.startswith("tcn_"):
                del config[key]
    config.update(model_args=model_args, task=TASK, pipeline_version=SENTENCE_PIPELINE_VERSION,
                  selection_policy="multi_gloss_val_wer_then_all_val_wer_then_earlier_epoch-v1",
                  provenance=provenance, decoder={"name": "greedy", "blank_id": 0},
                  parameter_count=sum(p.numel() for p in model.parameters()), device_resolved=str(device),
                  feature_sets={s: data_info[s]["feature_set_sha256"] for s in ("train", "val")})
    history, best_wer, stale_epochs, start_epoch = [], float("inf"), 0, 1
    if args.resume:
        if args.resume.resolve() != (args.output / "last.pt").resolve() or not (args.output / "best.pt").is_file():
            raise ValueError("resume must use this run's last.pt and preserve its existing best.pt")
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        previous = state["config"]
        for key in config:
            if key in ("resume", "init_isolated_checkpoint", "preflight_only"):
                continue
            if previous.get(key) != config[key]:
                raise ValueError(f"resume configuration/content differs: {key}")
        config["init_isolated_checkpoint"] = previous["init_isolated_checkpoint"]
        model.load_state_dict(state["model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        history, best_wer, stale_epochs = state["history"], state["best_wer"], state["stale_epochs"]
        transfer, start_epoch = state["transfer"], int(state["epoch"]) + 1
        restore_rng(state["rng_state"])
        diagnostic_complete = (args.diagnostic_target_wer is not None
                               and min(r["val_wer"] for r in history) <= args.diagnostic_target_wer)
        if stale_epochs >= args.early_stopping or start_epoch > args.epochs or diagnostic_complete:
            # A process can finish saving its last epoch before the campaign
            # publishes the stage receipt. Resuming that completed run is safe.
            print(json.dumps({"status": "already_completed", "epoch": state["epoch"]}), flush=True)
            return
    config["transfer"] = transfer
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "config.json", config)
    write_json(args.output / "environment.json", environment())
    write_json(args.output / "data-audit.json", data_info)
    write_json(args.output / "gloss-to-id.json", gloss_to_id)
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.perf_counter()
        train_batches.epoch = epoch
        frozen = bool(transfer and epoch <= args.freeze_encoder_epochs)
        for parameter in model.encoder_parameters():
            parameter.requires_grad_(not frozen)
        model.train()
        loss_total, seen = 0.0, 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["features"].to(device), batch["frame_mask"].to(device))
            per_sample_loss = ctc_loss(logits, batch, device)
            per_sample_loss.mean().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_total += float(per_sample_loss.detach().sum())
            seen += len(batch["sample_ids"])
            if batches_done := (seen // args.batch_size):
                if batches_done % args.progress_every_batches == 0:
                    print(json.dumps({"epoch": epoch, "seen_samples": seen, "elapsed_seconds": time.perf_counter()-epoch_started}), flush=True)
        validation = evaluate_sequence_model(model, val_loader, device, id_to_gloss)
        metrics = {"epoch": epoch, "train_loss": loss_total / seen,
                   **{"val_" + k: v for k, v in validation.items()}, "encoder_frozen": int(frozen),
                   "invalid_alignments": 0, "nonfinite_batches": 0,
                   "epoch_seconds": time.perf_counter() - epoch_started,
                   "evaluation_partition": "train_subset_diagnostic" if args.diagnostic_samples else "val"}
        history.append(metrics)
        selection_key = (float(validation["multi_wer"] if validation["multi_wer"] is not None else validation["wer"]), float(validation["wer"]), epoch)
        previous_best = min(((float(r["val_multi_wer"] if r["val_multi_wer"] is not None else r["val_wer"]), float(r["val_wer"]), int(r["epoch"])) for r in history[:-1]), default=(float("inf"), float("inf"), 0))
        improved = selection_key < previous_best
        best_wer, stale_epochs = (selection_key[0], 0) if improved else (best_wer, stale_epochs + 1)
        checkpoint = {"epoch": epoch, "model_name": args.model, "model_args": model_args,
                      "model_state": model.state_dict(), "gloss_to_id": gloss_to_id,
                      "task": TASK, "pipeline_version": SENTENCE_PIPELINE_VERSION,
                      "optimizer_state": optimizer.state_dict(), "rng_state": capture_rng(),
                      "history": history, "metrics": metrics, "best_wer": best_wer,
                      "stale_epochs": stale_epochs, "config": config,
                      "provenance": provenance, "transfer": transfer}
        for name in (["last.pt", "best.pt"] if improved else ["last.pt"]):
            temporary = args.output / (name + ".partial")
            torch.save(checkpoint, temporary)
            temporary.replace(args.output / name)
        write_json(args.output / "history.json", history)
        print(json.dumps(metrics), flush=True)
        if args.diagnostic_target_wer is not None and validation["wer"] <= args.diagnostic_target_wer:
            break
        if stale_epochs >= args.early_stopping:
            break


if __name__ == "__main__":
    main()
