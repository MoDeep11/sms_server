"""Aggregate validation-selected runs using content hashes and unique seed sets."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .sentence_runtime import write_json


def summarize(run_dirs: list[Path]) -> list[dict[str, object]]:
    records = []
    identities = set()
    common_contract = None
    for run_dir in run_dirs:
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        if not history or not config.get("provenance"):
            raise ValueError("runs need completed validation history and content provenance")
        if config.get("diagnostic_samples"):
            raise ValueError("diagnostic overfit runs are not validation benchmarks")
        best = min(history, key=lambda row: (float(row.get("val_multi_wer") if row.get("val_multi_wer") is not None else row["val_wer"]), float(row["val_wer"]), int(row["epoch"])))
        stage = "encoder_warm_start" if config.get("transfer") else "scratch"
        identity = (config["model"], stage, int(config["seed"]))
        if identity in identities:
            raise ValueError(f"duplicate model/stage/seed: {identity}")
        identities.add(identity)
        contract = {key: config[key] for key in (
            "provenance", "feature_sets", "decoder", "epochs", "batch_size", "lr", "weight_decay",
            "early_stopping", "model_args", "deterministic", "selection_policy",
        )}
        if common_contract is not None and contract != common_contract:
            raise ValueError("run content, decoder, architecture or learning budget differs")
        common_contract = contract
        records.append({"model": config["model"], "stage": stage, "seed": int(config["seed"]),
                        "val_wer": float(best["val_wer"]),
                        "val_sentence_exact_match": float(best["val_sentence_exact_match"]),
                        "parameter_count": int(config["parameter_count"]),
                        "source_checkpoint_sha256": (config.get("transfer") or {}).get("sha256"),
                        "freeze_encoder_epochs": config["freeze_encoder_epochs"]})
    if not records:
        raise ValueError("no runs supplied")
    groups = defaultdict(list)
    for record in records:
        groups[(record["model"], record["stage"])].append(record)
    seed_sets = {tuple(sorted(r["seed"] for r in members)) for members in groups.values()}
    if len(seed_sets) != 1:
        raise ValueError("comparison groups use different seed sets")
    results = []
    for (model, stage), members in sorted(groups.items()):
        if len({(r["source_checkpoint_sha256"], r["freeze_encoder_epochs"]) for r in members}) != 1:
            raise ValueError("a comparison group mixes transfer checkpoints or freeze schedules")
        wer = np.asarray([r["val_wer"] for r in members])
        exact = np.asarray([r["val_sentence_exact_match"] for r in members])
        results.append({"model": model, "stage": stage, "runs": len(members),
                        "seeds": ",".join(str(r["seed"]) for r in sorted(members, key=lambda r: r["seed"])),
                        "val_wer_mean": float(wer.mean()), "val_wer_std": float(wer.std(ddof=1)) if len(wer) > 1 else 0.0,
                        "val_sentence_exact_match_mean": float(exact.mean()),
                        "val_sentence_exact_match_std": float(exact.std(ddof=1)) if len(exact) > 1 else 0.0,
                        "parameter_count": members[0]["parameter_count"]})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    result = summarize(args.runs)
    write_json(args.output / "summary.json", result)
    with (args.output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
