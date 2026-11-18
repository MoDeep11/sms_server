from __future__ import annotations

import json
import hashlib
import unicodedata
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from .model import build_model, load_model_from_checkpoint

TASK = "continuous_sign_recognition_ctc"
SENTENCE_PIPELINE_VERSION = "sentence-bilstm-ctc-v2"
TIME_POLICY = "full-sentence-no-resample-prefix-padding-v1"


def vocabulary_digest(gloss_to_id: dict[str, int]) -> str:
    return hashlib.sha256(json.dumps(gloss_to_id, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def feature_path_for(manifest: Path, record: dict[str, Any]) -> Path:
    path = Path(record["features_path"])
    return path if path.is_absolute() else manifest.parent / path


def feature_receipt(manifest: Path, record: dict[str, Any]) -> dict[str, Any]:
    """Receipts can be produced per split without ever changing the manifest."""
    path = feature_path_for(manifest, record)
    receipt = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    if (receipt.get("sample_id") != record["sample_id"]
            or receipt.get("annotation_sha256") != record.get("annotation_sha256")
            or receipt.get("vocabulary_sha256") != record.get("vocabulary_sha256")
            or receipt.get("pipeline_version") != SENTENCE_PIPELINE_VERSION
            or receipt.get("time_policy") != TIME_POLICY
            or receipt.get("schema_version") != record.get("schema_version")
            or receipt.get("feature_version") != record.get("feature_version")):
        raise ValueError(f"feature receipt does not match manifest/pipeline: {path}")
    return receipt


def edit_alignment(reference: list[str], hypothesis: list[str]) -> list[tuple[str, str | None, str | None]]:
    rows, columns = len(reference) + 1, len(hypothesis) + 1
    cost = np.zeros((rows, columns), dtype=np.int32)
    operation = np.full((rows, columns), "", dtype=object)
    for index in range(1, rows):
        cost[index, 0], operation[index, 0] = index, "deletion"
    for index in range(1, columns):
        cost[0, index], operation[0, index] = index, "insertion"
    for row in range(1, rows):
        for column in range(1, columns):
            if reference[row - 1] == hypothesis[column - 1]:
                cost[row, column] = cost[row - 1, column - 1]
                operation[row, column] = "correct"
                continue
            candidates = (
                (cost[row - 1, column - 1] + 1, "substitution"),
                (cost[row - 1, column] + 1, "deletion"),
                (cost[row, column - 1] + 1, "insertion"),
            )
            cost[row, column], operation[row, column] = min(candidates, key=lambda item: item[0])
    aligned = []
    row, column = len(reference), len(hypothesis)
    while row or column:
        choice = operation[row, column]
        aligned.append((choice, reference[row - 1] if choice != "insertion" else None,
                        hypothesis[column - 1] if choice != "deletion" else None))
        if choice in ("correct", "substitution"):
            row, column = row - 1, column - 1
        elif choice == "deletion":
            row -= 1
        else:
            column -= 1
    return list(reversed(aligned))


def edit_counts(reference: list[str], hypothesis: list[str]) -> dict[str, int]:
    counts = Counter(correct=0, substitution=0, deletion=0, insertion=0)
    counts.update(choice for choice, _, _ in edit_alignment(reference, hypothesis))
    return dict(counts)


def sequence_metrics(references: list[list[str]], hypotheses: list[list[str]]) -> dict[str, float | int]:
    if len(references) != len(hypotheses) or not references:
        raise ValueError("references and hypotheses must be non-empty and aligned")
    totals = Counter(correct=0, substitution=0, deletion=0, insertion=0)
    exact = 0
    for reference, hypothesis in zip(references, hypotheses):
        totals.update(edit_counts(reference, hypothesis))
        exact += int(reference == hypothesis)
    reference_tokens = totals["correct"] + totals["substitution"] + totals["deletion"]
    errors = totals["substitution"] + totals["deletion"] + totals["insertion"]
    return {
        "wer": errors / max(reference_tokens, 1),
        "substitutions": totals["substitution"],
        "deletions": totals["deletion"],
        "insertions": totals["insertion"],
        "reference_tokens": reference_tokens,
        "substitution_rate": totals["substitution"] / max(reference_tokens, 1),
        "deletion_rate": totals["deletion"] / max(reference_tokens, 1),
        "insertion_rate": totals["insertion"] / max(reference_tokens, 1),
        "sentence_exact_match": exact / len(references),
        "sentences": len(references),
    }


def _ngrams(tokens: list[str], order: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[index:index + order]) for index in range(len(tokens) - order + 1))


def text_translation_metrics(references: list[str], hypotheses: list[str]) -> dict[str, float]:
    ref_chars = [list("".join(text.split())) for text in references]
    hyp_chars = [list("".join(text.split())) for text in hypotheses]
    char_result = sequence_metrics(ref_chars, hyp_chars)
    clipped = [0] * 4
    totals = [0] * 4
    ref_length = hyp_length = 0
    for reference, hypothesis in zip(references, hypotheses):
        ref_tokens, hyp_tokens = reference.split(), hypothesis.split()
        ref_length += len(ref_tokens)
        hyp_length += len(hyp_tokens)
        for order in range(1, 5):
            ref_counts, hyp_counts = _ngrams(ref_tokens, order), _ngrams(hyp_tokens, order)
            clipped[order - 1] += sum(min(count, ref_counts[gram]) for gram, count in hyp_counts.items())
            totals[order - 1] += sum(hyp_counts.values())
    precisions = [(clipped[index] + 1.0) / (totals[index] + 1.0) for index in range(4)]
    brevity = 0.0 if hyp_length == 0 else min(1.0, math.exp(1.0 - ref_length / hyp_length))
    bleu4 = brevity * math.exp(sum(math.log(value) for value in precisions) / 4.0)
    return {
        "korean_cer": float(char_result["wer"]),
        "korean_exact_match": float(char_result["sentence_exact_match"]),
        "bleu4": bleu4,
    }


def read_gloss_vocabulary(path: Path) -> tuple[dict[str, int], dict[int, str]]:
    labels = [unicodedata.normalize("NFC", line.strip()) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("gloss vocabulary must contain unique, non-empty labels")
    gloss_to_id = {label: index + 1 for index, label in enumerate(labels)}  # CTC blank is 0.
    return gloss_to_id, {index: label for label, index in gloss_to_id.items()}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_sentence_manifest(path: Path, *, require_features: bool = True) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    required = {"sample_id", "signer_id", "split", "glosses"}
    if require_features:
        required.add("features_path")
    if not records or any(not required.issubset(record) for record in records):
        raise ValueError(f"sentence JSONL records require {sorted(required)}")
    if len({record["sample_id"] for record in records}) != len(records):
        raise ValueError("duplicate sentence sample_id")
    if require_features and len({r["features_path"] for r in records}) != len(records):
        raise ValueError("sentence samples must not share a features_path")
    for record in records:
        if record["split"] not in ("train", "val", "test"):
            raise ValueError(f"unknown sentence split: {record['split']}")
        if not record["sample_id"] or not record["signer_id"]:
            raise ValueError("empty sample or signer ID")
        glosses = record["glosses"]
        if not isinstance(glosses, list) or not glosses or any(not isinstance(g, str) or not g.strip() for g in glosses):
            raise ValueError("glosses must be a nonempty list of tokens")
        record["glosses"] = [unicodedata.normalize("NFC", g.strip()) for g in glosses]
    for key in ("signer_id", "utterance_group"):
        assignments: dict[str, str] = {}
        for record in records:
            value = record.get(key)
            if value is None:
                continue
            if value in assignments and assignments[value] != record["split"]:
                raise ValueError(f"sentence {key} leakage: {value}")
            assignments[value] = record["split"]
    for key in ("split_version", "schema_version", "feature_version"):
        values = {record.get(key) for record in records}
        if len(values) != 1:
            raise ValueError(f"mixed sentence {key}")
    return records


def sentence_provenance(manifest: Path, gloss_to_id: dict[str, int]) -> dict[str, Any]:
    from .canonical_schema import FEATURE_VERSION, SCHEMA_VERSION

    records = read_sentence_manifest(manifest)
    digest = vocabulary_digest(gloss_to_id)
    if any(r.get("vocabulary_sha256") != digest for r in records):
        raise ValueError("manifest vocabulary differs (including label order); rebuild a new dataset version")
    expected = {"schema_version": SCHEMA_VERSION, "feature_version": FEATURE_VERSION,
                "pipeline_version": SENTENCE_PIPELINE_VERSION, "time_policy": TIME_POLICY,
                "split_version": "aihub-sentence-official-test-v1"}
    if any(any(r.get(k) != v for k, v in expected.items()) for r in records):
        raise ValueError("manifest schema, time policy or pipeline version is incompatible")
    return {
        "manifest_sha256": file_sha256(manifest),
        "vocabulary_sha256": digest,
        "pipeline_version": SENTENCE_PIPELINE_VERSION,
        "time_policy": TIME_POLICY,
        "split_version": records[0].get("split_version"),
        "schema_version": records[0].get("schema_version"),
        "feature_version": records[0].get("feature_version"),
        "train_signers": sorted({r["signer_id"] for r in records if r["split"] == "train"}),
        "validation_signers": sorted({r["signer_id"] for r in records if r["split"] == "val"}),
        "test_signers": sorted({r["signer_id"] for r in records if r["split"] == "test"}),
    }


def verify_sentence_provenance(checkpoint: dict[str, Any], manifest: Path) -> dict[str, Any]:
    actual = sentence_provenance(manifest, checkpoint["gloss_to_id"])
    if checkpoint.get("provenance") != actual:
        raise ValueError("checkpoint/manifest vocabulary, split or content provenance differs")
    return actual


def ctc_required_frames(glosses: list[str]) -> int:
    return len(glosses) + sum(first == second for first, second in zip(glosses, glosses[1:]))


class SentenceFeatureDataset(Dataset[dict[str, Any]]):
    def __init__(self, manifest: Path, split: str, gloss_to_id: dict[str, int], *,
                 allow_oov: bool = False, allow_legacy_features: bool = False,
                 require_ctc_alignment: bool = True, cache_features: bool = False) -> None:
        self.manifest = manifest
        self.records = [record for record in read_sentence_manifest(manifest) if record["split"] == split]
        self.gloss_to_id = gloss_to_id
        digest = vocabulary_digest(gloss_to_id)
        for record in self.records:
            unknown = sorted(set(record["glosses"]) - gloss_to_id.keys())
            if (bool(record.get("in_vocabulary", not unknown)) == bool(unknown)
                    or record.get("vocabulary_sha256", digest) != digest):
                raise ValueError(f"vocabulary/OOV manifest contract differs: {record['sample_id']}")
        if not allow_oov:
            self.records = [record for record in self.records if record.get("in_vocabulary", True)]
        self.allow_oov = allow_oov
        self.allow_legacy_features = allow_legacy_features
        self.require_ctc_alignment = require_ctc_alignment
        self.cache_features = cache_features
        self._cache: dict[int, dict[str, Any]] = {}
        if not self.records:
            raise ValueError(f"no sentence samples for split={split}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index in self._cache:
            return self._cache[index]
        from .canonical_schema import FEATURE_VERSION, SCHEMA_VERSION

        record = self.records[index]
        feature_path = feature_path_for(self.manifest, record)
        receipt = None if self.allow_legacy_features else feature_receipt(self.manifest, record)
        expected_hash = receipt["feature_sha256"] if receipt else record.get("feature_sha256")
        if expected_hash and file_sha256(feature_path) != expected_hash:
            raise ValueError(f"feature content changed: {feature_path}")
        with np.load(feature_path, allow_pickle=False) as values:
            features = values["features"]
            raw_mask = values["frame_mask"]
            if not self.allow_legacy_features:
                for key, expected in (("schema_version", SCHEMA_VERSION), ("feature_version", FEATURE_VERSION)):
                    if key not in values or str(values[key].item()) != expected:
                        raise ValueError(f"{feature_path}: missing or incompatible {key}")
            if features.dtype != np.float32 or features.ndim != 2 or features.shape[1] != 465:
                raise ValueError(f"{feature_path}: expected float32 features [T,465]")
            if not np.isfinite(features).all() or not np.isfinite(raw_mask).all():
                raise ValueError(f"{feature_path}: NaN/Inf")
            if raw_mask.shape != (len(features),) or not np.isin(raw_mask, (0, 1)).all():
                raise ValueError(f"{feature_path}: invalid time mask")
            frame_mask = raw_mask.astype(bool)
        length = int(frame_mask.sum())
        if not length or not np.array_equal(frame_mask, np.arange(len(features)) < length):
            raise ValueError(f"{feature_path}: time mask must be a nonempty prefix; use landmark masks for detector gaps")
        if receipt and receipt["frames"] != length:
            raise ValueError(f"{feature_path}: receipt frame count differs")
        glosses = record["glosses"]
        unknown = [gloss for gloss in glosses if gloss not in self.gloss_to_id]
        if unknown and not self.allow_oov:
            raise ValueError(f"{record['sample_id']}: unknown glosses {unknown}")
        # Full-domain evaluation preserves OOV references without inventing target IDs.
        targets = torch.tensor([] if unknown else [self.gloss_to_id[g] for g in glosses], dtype=torch.long)
        if self.require_ctc_alignment and not unknown and length < ctc_required_frames(glosses):
            raise ValueError(f"{record['sample_id']}: CTC alignment needs extra blank frames between repeated glosses")
        sample = {
            "features": torch.from_numpy(features.copy()), "frame_mask": torch.from_numpy(frame_mask),
            "targets": targets, "glosses": glosses, "sample_id": record["sample_id"],
            "korean_text": record.get("korean_text"), "signer_id": record["signer_id"],
            "angle": record.get("angle", "unknown"), "oov": unknown,
            "feature_source": receipt["feature_source"] if receipt else "legacy",
        }
        if self.cache_features:
            self._cache[index] = sample
        return sample


def collate_sentences(samples: list[dict[str, Any]]) -> dict[str, Any]:
    max_frames = max(len(sample["features"]) for sample in samples)
    feature_dim = samples[0]["features"].shape[1]
    if any(sample["features"].shape[1] != feature_dim for sample in samples):
        raise ValueError("mixed sentence feature dimensions")
    features = torch.zeros(len(samples), max_frames, feature_dim, dtype=torch.float32)
    masks = torch.zeros(len(samples), max_frames, dtype=torch.bool)
    lengths = torch.zeros(len(samples), dtype=torch.long)
    for index, sample in enumerate(samples):
        frames = len(sample["features"])
        features[index, :frames] = sample["features"]
        masks[index, :frames] = sample["frame_mask"]
        lengths[index] = int(sample["frame_mask"].sum())
    return {
        "features": features, "frame_mask": masks, "input_lengths": lengths,
        "targets": torch.cat([sample["targets"] for sample in samples]),
        "target_lengths": torch.tensor([len(sample["targets"]) for sample in samples], dtype=torch.long),
        "glosses": [sample["glosses"] for sample in samples],
        "sample_ids": [sample["sample_id"] for sample in samples],
        "korean_texts": [sample.get("korean_text") for sample in samples],
        "signer_ids": [sample.get("signer_id", "unknown") for sample in samples],
        "angles": [sample.get("angle", "unknown") for sample in samples],
        "oov": [sample.get("oov", []) for sample in samples],
        "feature_sources": [sample.get("feature_source", "unknown") for sample in samples],
    }


class CTCSignRecognizer(nn.Module):
    def __init__(self, model_name: str, model_args: dict[str, Any], num_glosses: int) -> None:
        super().__init__()
        self.model_name = model_name
        self.model_args = dict(model_args)
        self.sentence_tcn = model_name == "tcn" and model_args.get("model_contract_version") == "sentence-tcn-ctc-v1"
        self.sentence_stgcn = model_name == "stgcn" and model_args.get("model_contract_version") == "sms-stgcn-ctc-v1"
        if self.sentence_stgcn:
            from .sentence_stgcn import SentenceSTGCNEncoder
            self.backbone = SentenceSTGCNEncoder(**model_args)
        elif self.sentence_tcn:
            from .sentence_tcn import SentenceTCNEncoder
            self.backbone = SentenceTCNEncoder(**model_args)
        else:
            self.backbone = build_model(model_name, num_classes=num_glosses, **model_args)
        self.ctc_head = nn.Linear(int(self.backbone.output_size), num_glosses + 1)
        # Pooling/classification parameters remain for checkpoint compatibility,
        # but are neither optimized nor used in the continuous recognition path.
        encoder_ids = {id(p) for p in self.encoder_parameters()}
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(id(parameter) in encoder_ids)

    def forward(self, features: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        encoder = self.backbone.encode_sequence if self.model_name == "bilstm" or self.sentence_tcn or self.sentence_stgcn else self.backbone.encode
        return self.ctc_head(encoder(features, frame_mask))

    def encoder_parameters(self):
        return self.backbone.encoder_parameters()

    def load_isolated_encoder(self, checkpoint: dict[str, Any]) -> list[str]:
        if str(checkpoint.get("model_name") or "bilstm") != self.model_name:
            raise ValueError("isolated checkpoint architecture differs from sentence model")
        source = checkpoint["model_state"]
        target = self.backbone.state_dict()
        required = {key for key in target if not key.startswith(("head.", "attention.", "pool."))}
        incompatible = [key for key in required if key not in source or target[key].shape != source[key].shape]
        if incompatible:
            raise ValueError(f"incompatible or incomplete isolated encoder: {sorted(incompatible)}")
        target.update({key: source[key] for key in required})
        self.backbone.load_state_dict(target)
        return sorted(required)



def greedy_ctc_decode(logits: torch.Tensor, lengths: torch.Tensor, id_to_gloss: dict[int, str]) -> list[list[str]]:
    token_ids = logits.argmax(dim=-1).cpu()
    decoded: list[list[str]] = []
    for row, length in zip(token_ids, lengths.cpu()):
        output: list[str] = []
        previous = -1
        for value in row[: int(length)].tolist():
            if value != 0 and value != previous:
                output.append(id_to_gloss[value])
            previous = value
        decoded.append(output)
    return decoded


def prefix_beam_ctc_decode(logits: torch.Tensor, lengths: torch.Tensor,
                           id_to_gloss: dict[int, str], beam_width: int = 10) -> list[list[str]]:
    """Log-space CTC prefix search, preserving blank-separated repeated glosses.

    Every class is considered; beam width limits prefixes, not vocabulary tokens.
    No language model or reference tokens enter the search.
    """
    if beam_width < 1:
        raise ValueError("beam_width must be positive")
    from numpy import logaddexp

    decoded = []
    for row, length in zip(logits.log_softmax(-1).detach().cpu().numpy(), lengths.cpu().tolist()):
        beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -math.inf)}
        for frame in row[:length]:
            next_beams: dict[tuple[int, ...], tuple[float, float]] = {}

            def add(prefix: tuple[int, ...], blank: float = -math.inf, nonblank: float = -math.inf) -> None:
                old_blank, old_nonblank = next_beams.get(prefix, (-math.inf, -math.inf))
                next_beams[prefix] = (float(logaddexp(old_blank, blank)), float(logaddexp(old_nonblank, nonblank)))

            for prefix, (blank, nonblank) in beams.items():
                total = float(logaddexp(blank, nonblank))
                add(prefix, blank=total + float(frame[0]))
                for token in range(1, len(frame)):
                    score = float(frame[token])
                    if prefix and token == prefix[-1]:
                        add(prefix, nonblank=nonblank + score)
                        add(prefix + (token,), nonblank=blank + score)
                    else:
                        add(prefix + (token,), nonblank=total + score)
            beams = dict(sorted(next_beams.items(), key=lambda item: float(logaddexp(*item[1])), reverse=True)[:beam_width])
        best = max(beams, key=lambda prefix: float(logaddexp(*beams[prefix])))
        decoded.append([id_to_gloss[token] for token in best])
    return decoded


def decode_glosses(logits: torch.Tensor, lengths: torch.Tensor, id_to_gloss: dict[int, str],
                   decoder: str = "greedy", beam_width: int = 10) -> list[list[str]]:
    if decoder == "greedy":
        return greedy_ctc_decode(logits, lengths, id_to_gloss)
    if decoder == "beam":
        return prefix_beam_ctc_decode(logits, lengths, id_to_gloss, beam_width)
    raise ValueError(f"unknown CTC decoder: {decoder}")
