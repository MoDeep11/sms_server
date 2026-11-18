from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def collect_runs(run_dirs: list[Path]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for run_dir in run_dirs:
        config_path = run_dir / "config.json"
        history_path = run_dir / "history.json"
        if not config_path.exists() or not history_path.exists():
            raise FileNotFoundError(f"{run_dir}: config.json and history.json are required")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        history = json.loads(history_path.read_text(encoding="utf-8"))
        if not history:
            raise ValueError(f"{run_dir}: empty history")
        best = max(history, key=lambda item: float(item["val_macro_f1"]))
        stage = "fine_tuned" if config.get("init_checkpoint") else "pretrained"
        rows.append({
            "run_dir": str(run_dir.resolve()),
            "stage": stage,
            "model": config.get("model_name") or config.get("model") or "bilstm",
            "data": str(Path(config["data"]).resolve()),
            "split_version": config.get("split_version"),
            "seed": int(config["seed"]),
            "target_frames": int(json.loads((Path(config["data"]) / "metadata.json").read_text())["target_frames"]),
            "epochs": int(config["epochs"]),
            "batch_size": int(config["batch_size"]),
            "early_stopping": int(config["early_stopping"]),
            "augmentation": not bool(config.get("no_augmentation", False)),
            "freeze_encoder_epochs": int(config.get("freeze_encoder_epochs", 0)),
            "best_epoch": int(best["epoch"]),
            "val_accuracy": float(best["val_accuracy"]),
            "val_macro_f1": float(best["val_macro_f1"]),
            "parameter_count": int(config.get("parameter_count", 0)),
        })
    return rows


def validate_comparability(rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("at least one run is required")
    for field in (
        "stage", "data", "split_version", "target_frames", "epochs", "batch_size",
        "early_stopping", "augmentation", "freeze_encoder_epochs",
    ):
        values = {row[field] for row in rows}
        if len(values) != 1:
            raise ValueError(f"runs are not comparable: {field} differs: {sorted(str(value) for value in values)}")
    model_seeds: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        model = str(row["model"])
        seed = int(row["seed"])
        if seed in model_seeds[model]:
            raise ValueError(f"duplicate run for model={model}, seed={seed}")
        model_seeds[model].add(seed)
    seed_sets = {tuple(sorted(seeds)) for seeds in model_seeds.values()}
    if len(seed_sets) != 1:
        raise ValueError(f"models use different seed sets: {dict(model_seeds)}")


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    validate_comparability(rows)
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["model"])].append(row)
    summaries = []
    for model, members in sorted(grouped.items()):
        f1 = np.asarray([row["val_macro_f1"] for row in members], dtype=np.float64)
        accuracy = np.asarray([row["val_accuracy"] for row in members], dtype=np.float64)
        summaries.append({
            "model": model,
            "runs": len(members),
            "seeds": ",".join(str(row["seed"]) for row in sorted(members, key=lambda item: int(item["seed"]))),
            "val_macro_f1_mean": float(f1.mean()),
            "val_macro_f1_std": float(f1.std(ddof=1)) if len(f1) > 1 else 0.0,
            "val_accuracy_mean": float(accuracy.mean()),
            "parameter_count": int(members[0]["parameter_count"]),
        })
    return sorted(summaries, key=lambda item: float(item["val_macro_f1_mean"]), reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and aggregate fair model-comparison runs")
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    rows = collect_runs(arguments.runs)
    summaries = summarize(rows)
    arguments.output.mkdir(parents=True, exist_ok=True)
    (arguments.output / "runs.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (arguments.output / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    with (arguments.output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(json.dumps(summaries, ensure_ascii=False))


if __name__ == "__main__":
    main()
