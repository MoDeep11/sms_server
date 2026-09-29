from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create signer-disjoint train/val/test splits")
    parser.add_argument("input", type=Path, help="CSV with path,label,signer_id,source_type")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_signer: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_signer[row["signer_id"]].append(row)
    signers = sorted(by_signer)
    random.Random(args.seed).shuffle(signers)
    n_test = max(1, round(len(signers) * args.test_ratio))
    n_val = max(1, round(len(signers) * args.val_ratio))
    assignment = {s: "test" for s in signers[:n_test]}
    assignment.update({s: "val" for s in signers[n_test : n_test + n_val]})
    assignment.update({s: "train" for s in signers[n_test + n_val :]})
    if not {"train", "val", "test"}.issubset(assignment.values()):
        raise ValueError("need enough distinct signers to create all three splits")
    output_rows = []
    for row in rows:
        output_rows.append({**row, "split": assignment[row["signer_id"]]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(output_rows[0])
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)


if __name__ == "__main__":
    main()
