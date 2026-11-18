from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from .aihub_openpose_adapter import load_aihub_keypoint_dir


HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)
BODY_EDGES = ((0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7), (8, 9), (8, 10))


def _draw_frame(xy: np.ndarray, mask: np.ndarray, title: str, size: tuple[int, int] = (560, 420)) -> np.ndarray:
    width, height = size
    canvas = np.full((height, width, 3), 250, dtype=np.uint8)
    valid_points = xy[mask > 0]
    if len(valid_points):
        lower = valid_points.min(axis=0)
        upper = valid_points.max(axis=0)
        span = np.maximum(upper - lower, 1.0)
        scale = min((width - 50) / span[0], (height - 70) / span[1])
        transformed = (xy - lower) * scale + np.array([25, 45], dtype=np.float32)
    else:
        transformed = xy

    def draw_edges(offset: int, edges: tuple[tuple[int, int], ...], color: tuple[int, int, int]) -> None:
        for first, second in edges:
            a, b = offset + first, offset + second
            if mask[a] and mask[b]:
                cv2.line(canvas, tuple(transformed[a].astype(int)), tuple(transformed[b].astype(int)), color, 2, cv2.LINE_AA)

    draw_edges(0, HAND_EDGES, (30, 30, 220))  # anatomical left: red
    draw_edges(21, HAND_EDGES, (220, 70, 30))  # anatomical right: blue
    draw_edges(62, BODY_EDGES, (40, 160, 40))
    for index in range(42, 62):
        if mask[index]:
            cv2.circle(canvas, tuple(transformed[index].astype(int)), 3, (20, 150, 220), -1, cv2.LINE_AA)
    for offset, color in ((0, (30, 30, 220)), (21, (220, 70, 30)), (62, (40, 160, 40))):
        count = 21 if offset < 42 else 12
        for index in range(offset, offset + count):
            if mask[index]:
                cv2.circle(canvas, tuple(transformed[index].astype(int)), 3, color, -1, cv2.LINE_AA)
    cv2.putText(canvas, title, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
    return canvas


def render(manifest: Path, output_dir: Path, sample_ids: list[str]) -> list[Path]:
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = {row["sample_id"]: row for row in csv.DictReader(handle)}
    missing = sorted(set(sample_ids) - set(rows))
    if missing:
        raise ValueError(f"sample IDs absent from manifest: {missing}")
    output_dir.mkdir(parents=True, exist_ok=True)
    pages: list[Path] = []
    for page_index in range(0, len(sample_ids), 5):
        page_samples = sample_ids[page_index : page_index + 5]
        strips = []
        for sample_id in page_samples:
            row = rows[sample_id]
            sequence = load_aihub_keypoint_dir(
                row["keypoint_dir"], start_sec=float(row["start_sec"]), end_sec=float(row["end_sec"]),
                fps=float(row["fps"]), duration_sec=float(row["duration_sec"]), context_frames=4,
            )
            positions = (0, len(sequence.xy) // 2, len(sequence.xy) - 1)
            panels = [
                _draw_frame(sequence.xy[position], sequence.landmark_mask[position], f"{sample_id} {name}")
                for position, name in zip(positions, ("crop-start", "crop-mid", "crop-end"))
            ]
            strips.append(np.concatenate(panels, axis=1))
        page = np.concatenate(strips, axis=0)
        output_path = output_dir / f"overlay-{page_index // 5 + 1}.png"
        if not cv2.imwrite(str(output_path), page):
            raise RuntimeError(f"failed to write {output_path}")
        pages.append(output_path)
    return pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Render audited canonical skeleton contact sheets")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("sample_ids", nargs="+")
    arguments = parser.parse_args()
    for path in render(arguments.manifest, arguments.output_dir, arguments.sample_ids):
        print(path)


if __name__ == "__main__":
    main()
