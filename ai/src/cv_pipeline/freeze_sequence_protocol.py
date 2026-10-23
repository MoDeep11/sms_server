"""Freeze a validation-selected checkpoint and decoder before any final test."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .sequence import TASK, file_sha256
from .sentence_runtime import write_json, load_sentence_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True, help="selected val metrics.json")
    parser.add_argument("--scope", choices=("closed", "full", "both"), default="both", help="final test scope")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("a frozen protocol must not be overwritten")
    validation = json.loads(args.validation_report.read_text(encoding="utf-8"))
    if validation.get("diagnostic_overfit"):
        raise ValueError("diagnostic overfit checkpoints cannot enter final test")
    import torch
    _, checkpoint = load_sentence_checkpoint(args.checkpoint, torch.device("cpu"))
    expected = {"split": "val", "model_name": checkpoint["model_name"], "task": TASK,
                "checkpoint_sha256": file_sha256(args.checkpoint), "manifest_sha256": file_sha256(args.manifest)}
    if any(validation.get(k) != v for k, v in expected.items()):
        raise ValueError("validation report does not match the selected checkpoint/manifest")
    protocol = {**expected, "split": "test", "frozen": True, "scope": args.scope,
                "decoder": validation["decoder"], "beam_width": validation["beam_width"],
                "validation_report_sha256": file_sha256(args.validation_report),
                "frozen_at_utc": datetime.now(timezone.utc).isoformat()}
    write_json(args.output, protocol)
    print(json.dumps(protocol, ensure_ascii=False))


if __name__ == "__main__":
    main()
