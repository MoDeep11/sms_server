from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarize(run_dirs: list[Path]) -> list[dict[str, object]]:
    records = []
    for run_dir in run_dirs:
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        best = min(history, key=lambda row: float(row["val_wer"]))
        records.append({
            "model": config["model"], "seed": int(config["seed"]),
            "manifest": config["manifest"],
            "vocabulary": config["vocabulary"],
            "stage": "isolated_encoder_finetune" if config.get("init_isolated_checkpoint") else "from_scratch",
            "val_wer": float(best["val_wer"]),
            "val_sentence_exact_match": float(best["val_sentence_exact_match"]),
            "parameter_count": int(config["parameter_count"]),
            "epochs": int(config["epochs"]), "batch_size": int(config["batch_size"]),
            "early_stopping": int(config["early_stopping"]),
            "freeze_encoder_epochs": int(config.get("freeze_encoder_epochs", 0)),
        })
    for field in (
        "manifest", "vocabulary", "stage", "epochs", "batch_size",
        "early_stopping", "freeze_encoder_epochs",
    ):
        if len({record[field] for record in records}) != 1:
            raise ValueError(f"sentence runs are not comparable: {field} differs")
    seeds_by_model: dict[str, set[int]] = defaultdict(set)
    for record in records:
        seeds_by_model[str(record["model"])].add(int(record["seed"]))
    if len({tuple(sorted(seeds)) for seeds in seeds_by_model.values()}) != 1:
        raise ValueError(f"sentence models use different seed sets: {dict(seeds_by_model)}")
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[str(record["model"])].append(record)
    result = []
    for model, members in grouped.items():
        wer = np.asarray([member["val_wer"] for member in members], dtype=np.float64)
        exact = np.asarray([member["val_sentence_exact_match"] for member in members], dtype=np.float64)
        result.append({
            "model": model, "runs": len(members),
            "val_wer_mean": float(wer.mean()),
            "val_wer_std": float(wer.std(ddof=1)) if len(wer) > 1 else 0.0,
            "val_sentence_exact_match_mean": float(exact.mean()),
            "parameter_count": int(members[0]["parameter_count"]),
        })
    return sorted(result, key=lambda row: float(row["val_wer_mean"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate comparable continuous-sign CTC runs")
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = summarize(arguments.runs)
    arguments.output.mkdir(parents=True, exist_ok=True)
    (arguments.output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (arguments.output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
