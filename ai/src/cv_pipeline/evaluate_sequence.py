"""Score frozen sentence BiLSTM predictions as ordered gloss token arrays."""
from __future__ import annotations

import argparse
import json
import resource
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .sequence import (
    TASK, SentenceFeatureDataset, collate_sentences, decode_glosses, edit_counts,
    edit_alignment, feature_receipt, file_sha256, sequence_metrics, verify_sentence_provenance,
)
from .sentence_runtime import check_official_signers, load_sentence_checkpoint, resolve_device, write_json
from .sequence import read_sentence_manifest
from .sentence_metrics import quality_scopes, METRIC_VERSION, BENCHMARK_CONTRACT


def score_rows(rows: list[dict]) -> dict:
    if not rows:
        return {"sentences": 0, "wer": None, "sentence_exact_match": None}
    return sequence_metrics([r["reference_glosses"] for r in rows], [r["predicted_glosses"] for r in rows])


def breakdown(rows: list[dict], field: str) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[str(row[field])].append(row)
    return {key: score_rows(group) for key, group in sorted(groups.items())}


def per_gloss_errors(rows: list[dict]) -> dict:
    counts = defaultdict(Counter)
    for row in rows:
        for operation, reference, prediction in edit_alignment(row["reference_glosses"], row["predicted_glosses"]):
            if reference is not None:
                counts[reference]["reference_tokens"] += 1
                counts[reference][operation] += 1
            else:
                counts[prediction]["insertions"] += 1
    return {gloss: {**dict(value), "recall": value["correct"] / value["reference_tokens"] if value["reference_tokens"] else None}
            for gloss, value in sorted(counts.items())}


def verify_protocol(path: Path, checkpoint: Path, manifest: Path, decoder: str, beam_width: int, scope: str,
                    input_rejections: Path | None = None) -> dict:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    expected = {"task": TASK, "checkpoint_sha256": file_sha256(checkpoint),
                "manifest_sha256": file_sha256(manifest), "decoder": decoder,
                "beam_width": beam_width, "scope": scope}
    if input_rejections:
        expected["input_rejections_sha256"] = file_sha256(input_rejections)
    if not protocol.get("frozen") or any(protocol.get(k) != v for k, v in expected.items()):
        raise ValueError("test checkpoint/manifest/decoder/scope differs from the frozen protocol")
    return protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", choices=("closed", "full", "both"), default="closed")
    parser.add_argument("--decoder", choices=("greedy", "beam"), default="greedy")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--protocol", type=Path, help="required frozen protocol JSON for final test")
    parser.add_argument("--input-rejections", type=Path, help="frozen source QA failures; retained in scoring with empty predictions")
    args = parser.parse_args()
    if min(args.batch_size, args.beam_width) < 1:
        parser.error("batch size and beam width must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("evaluation output must be a new directory")
    if args.split == "test":
        if not args.protocol:
            parser.error("test requires --protocol; choose decoder/checkpoint on validation first")
        verify_protocol(args.protocol, args.checkpoint, args.manifest, args.decoder, args.beam_width, args.scope, args.input_rejections)
    device = resolve_device(args.device)
    model, checkpoint = load_sentence_checkpoint(args.checkpoint, device)
    if args.split == "test" and checkpoint["config"].get("diagnostic_samples"):
        raise ValueError("diagnostic overfit checkpoints cannot enter final test")
    verify_sentence_provenance(checkpoint, args.manifest)
    check_official_signers(read_sentence_manifest(args.manifest))
    gloss_to_id = checkpoint["gloss_to_id"]
    id_to_gloss = {value: key for key, value in gloss_to_id.items()}
    dataset = SentenceFeatureDataset(args.manifest, args.split, gloss_to_id,
                                     allow_oov=args.scope != "closed", require_ctc_alignment=False)
    rejected = []
    if args.input_rejections:
        if args.split != "test":
            raise ValueError("input rejection amendment is test-only; training/selection must remain unchanged")
        rejection_doc = json.loads(args.input_rejections.read_text(encoding="utf-8"))
        if rejection_doc["manifest_sha256"] != file_sha256(args.manifest):
            raise ValueError("QA rejection list belongs to a different manifest")
        by_id = {r["sample_id"]: r for r in dataset.records}
        for failure in rejection_doc["rejections"]:
            record = by_id.get(failure["sample_id"])
            if not record or record["annotation_sha256"] != failure["annotation_sha256"]:
                raise ValueError("QA rejection sample/annotation mismatch")
            files = sorted(Path(record["source_path"]).glob("*_keypoints.json"))
            actual = {p.name: file_sha256(p) for p in files}
            if actual != failure["source_file_sha256"]:
                raise ValueError("rejected source changed; audit it before evaluation")
            rejected.append((record, failure))
        if len({r[0]["sample_id"] for r in rejected}) != len(rejected):
            raise ValueError("duplicate QA rejection")
        rejected_ids = {r[0]["sample_id"] for r in rejected}
        dataset.records = [r for r in dataset.records if r["sample_id"] not in rejected_ids]
    if args.split == "val" and not checkpoint["config"].get("diagnostic_samples"):
        import hashlib
        fingerprints = sorted((r["sample_id"], feature_receipt(args.manifest, r)["feature_sha256"])
                              for r in dataset.records if r["in_vocabulary"])
        digest = hashlib.sha256(json.dumps(fingerprints).encode()).hexdigest()
        if digest != checkpoint["config"]["feature_sets"]["val"]:
            raise ValueError("validation features changed since checkpoint selection")
    # Do not feed references/targets to prediction; only feature and time mask.
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_sentences)
    latencies, rows, maximum_t = [], [], 0
    with torch.inference_mode():
        for batch in loader:
            maximum_t = max(maximum_t, int(batch["input_lengths"].max()))
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            logits = model(batch["features"].to(device), batch["frame_mask"].to(device))
            decoded = decode_glosses(logits, batch["input_lengths"], id_to_gloss, args.decoder, args.beam_width)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - started) * 1000)
            for i, prediction in enumerate(decoded):
                reference = batch["glosses"][i]
                rows.append({
                    "sample_id": batch["sample_ids"][i], "reference_glosses": reference,
                    "predicted_glosses": prediction, "signer_id": batch["signer_ids"][i],
                    "angle": batch["angles"][i], "oov_glosses": batch["oov"][i],
                    "feature_source": batch["feature_sources"][i],
                    "reference_length": len(reference), "input_frames": int(batch["input_lengths"][i]),
                    "length_group": "single" if len(reference) == 1 else "multi",
                    **edit_counts(reference, prediction),
                })
    closed = [r for r in rows if not r["oov_glosses"]]
    for record, failure in rejected:
        rows.append({"sample_id": record["sample_id"], "reference_glosses": record["glosses"],
                     "predicted_glosses": [], "signer_id": record["signer_id"], "angle": record["angle"],
                     "oov_glosses": record.get("oov_glosses", []), "feature_source": "aihub_openpose_input_failure",
                     "reference_length": len(record["glosses"]), "input_frames": None,
                     "source_frames": failure["frames"], "input_status": "qa_rejected",
                     "input_failure_reason": failure["reason"],
                     "length_group": "single" if len(record["glosses"]) == 1 else "multi",
                     **edit_counts(record["glosses"], [])})
    rows.sort(key=lambda r: r["sample_id"])
    closed = [r for r in rows if not r["oov_glosses"]]
    selected_records = [r for r in read_sentence_manifest(args.manifest) if r["split"] == args.split]
    reference_tokens = sum(len(r["glosses"]) for r in selected_records)
    oov_tokens = sum(sum(g not in gloss_to_id for g in r["glosses"]) for r in selected_records)
    metrics = {
        **score_rows(rows), "closed_vocabulary": score_rows(closed),
        "full_domain": score_rows(rows) if args.scope != "closed" else None,
        "coverage": {"all_manifest_sentences": len(selected_records), "evaluated_sentences": len(rows),
                     "in_vocabulary_sentences": sum(r["in_vocabulary"] for r in selected_records),
                     "oov_tokens": oov_tokens, "reference_tokens": reference_tokens,
                     "qa_rejected_sentences": len(rejected), "model_inferred_sentences": len(rows) - len(rejected),
                     "oov_token_rate": oov_tokens / max(reference_tokens, 1)},
        "by_signer": breakdown(rows, "signer_id"), "by_angle": breakdown(rows, "angle"),
        "by_gloss_count": breakdown(rows, "reference_length"), "by_length_group": breakdown(rows, "length_group"),
        "by_feature_source": breakdown(rows, "feature_source"), "per_gloss": per_gloss_errors(rows),
        "task": TASK, "model_name": checkpoint["model_name"], "split": args.split, "scope": args.scope,
        "diagnostic_overfit": bool(checkpoint["config"].get("diagnostic_samples")),
        "decoder": args.decoder, "beam_width": args.beam_width, "batch_size": args.batch_size,
        "checkpoint_sha256": file_sha256(args.checkpoint), "manifest_sha256": file_sha256(args.manifest),
        "provenance": checkpoint["provenance"],
        "protocol_sha256": file_sha256(args.protocol) if args.protocol else None,
        "benchmark_contract": BENCHMARK_CONTRACT, "metric_version": METRIC_VERSION,
        "input_status": "partial_input_failure" if rejected else "all_inputs_valid",
        "input_rejections_sha256": file_sha256(args.input_rejections) if args.input_rejections else None,
        "quality_scopes": quality_scopes(rows, [id_to_gloss[i] for i in sorted(id_to_gloss)]),
        "valid_input_quality_scopes": quality_scopes([r for r in rows if r.get("input_status") != "qa_rejected"], [id_to_gloss[i] for i in sorted(id_to_gloss)]),
        "latency": {"batch_p50_ms": float(np.percentile(latencies, 50)),
                    "batch_p95_ms": float(np.percentile(latencies, 95)), "max_frames": maximum_t,
                    "includes": "device transfer + forward + CTC decode; excludes feature extraction/loading; no warmup",
                    "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                    "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    metrics["predictions_sha256"] = file_sha256(args.output / "predictions.jsonl")
    import csv
    for scope, quality in metrics["quality_scopes"].items():
        with (args.output / f"{scope}-per-gloss.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["gloss", "tp", "fp", "fn", "support", "predicted", "precision", "recall", "f1"])
            writer.writeheader()
            writer.writerows({"gloss": gloss, **values} for gloss, values in quality["per_gloss"].items())
    write_json(args.output / "metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
