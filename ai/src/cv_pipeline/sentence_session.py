"""Reference-free sentence inference; return ordered gloss tokens after sentence end."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .canonical_schema import FEATURE_VERSION, SCHEMA_VERSION
from .sequence import decode_glosses
from .sentence_runtime import load_sentence_checkpoint, resolve_device, write_json


class SentenceSession:
    """Explicit start/append/finish interface. BiLSTM requires the full sentence.

    append_landmarks accepts pixel-equivalent canonical74 xy, not raw MediaPipe
    normalized coordinates. Missing detection belongs in landmark_mask, never in
    the time mask. The caller decides when a sentence begins and ends.
    """
    def __init__(self, checkpoint: Path, *, device: str = "auto", decoder: str = "greedy",
                 beam_width: int = 10, max_frames: int = 18000) -> None:
        if decoder not in ("greedy", "beam") or beam_width < 1 or max_frames < 1:
            raise ValueError("invalid decoder/session limits")
        self.device = resolve_device(device)
        self.model, self.checkpoint = load_sentence_checkpoint(checkpoint, self.device)
        self.id_to_gloss = {index: gloss for gloss, index in self.checkpoint["gloss_to_id"].items()}
        self.decoder, self.beam_width, self.max_frames = decoder, beam_width, max_frames
        self.sample_id: str | None = None
        self.xy: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []

    @torch.inference_mode()
    def predict_features(self, features: np.ndarray, sample_id: str = "sentence") -> dict:
        values = np.asarray(features)
        if (values.dtype != np.float32 or values.ndim != 2 or values.shape[1] != 465
                or not 1 <= len(values) <= self.max_frames or not np.isfinite(values).all()):
            raise ValueError("expected finite float32 [T,465] within session frame limits")
        tensor = torch.from_numpy(values.copy()).unsqueeze(0).to(self.device)
        logits = self.model(tensor, torch.ones(1, len(values), dtype=torch.bool, device=self.device))
        decoded = decode_glosses(logits, torch.tensor([len(values)]), self.id_to_gloss, self.decoder, self.beam_width)
        return {"sample_id": sample_id, "predicted_glosses": decoded[0]}

    def predict_file(self, path: Path, sample_id: str | None = None) -> dict:
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["schema_version"].item()) != SCHEMA_VERSION or str(archive["feature_version"].item()) != FEATURE_VERSION:
                raise ValueError("incompatible feature file schema/version")
            features, mask = archive["features"], archive["frame_mask"]
        length = int(mask.sum())
        if mask.shape != (len(features),) or not np.isin(mask, (0, 1)).all() or not np.array_equal(mask, np.arange(len(features)) < length):
            raise ValueError("invalid feature time mask")
        return self.predict_features(features[:length], sample_id or path.stem)

    def start(self, sample_id: str) -> None:
        if self.sample_id is not None or not sample_id:
            raise ValueError("finish/reset the active sentence before starting another")
        self.sample_id = sample_id
        self.xy, self.masks = [], []

    def append_landmarks(self, xy: np.ndarray, landmark_mask: np.ndarray) -> None:
        if self.sample_id is None:
            raise ValueError("call start(sample_id) first")
        coords, mask = np.asarray(xy, dtype=np.float32), np.asarray(landmark_mask, dtype=np.float32)
        if (coords.shape != (74, 2) or mask.shape != (74,)
                or not np.isfinite(coords).all() or not np.isin(mask, (0, 1)).all()):
            raise ValueError("expected canonical74 finite pixel xy [74,2] and binary landmark_mask [74]")
        if len(self.xy) >= self.max_frames:
            raise ValueError("sentence exceeds max_frames; inspect the boundary before retrying")
        self.xy.append(coords.copy())
        self.masks.append(mask.copy())

    def finish(self) -> dict:
        if self.sample_id is None or not self.xy:
            raise ValueError("no active sentence with frames")
        from .build_sentence_features import sentence_features
        features, _ = sentence_features(np.stack(self.xy), np.stack(self.masks))
        prediction = self.predict_features(features, self.sample_id)
        self.reset()
        return prediction

    def reset(self) -> None:
        self.sample_id, self.xy, self.masks = None, [], []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--features", type=Path)
    source.add_argument("--video", type=Path)
    parser.add_argument("--sample-id", default="sentence")
    parser.add_argument("--decoder", choices=("greedy", "beam"), default="greedy")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-frames", type=int, default=18000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    session = SentenceSession(args.checkpoint, device=args.device, decoder=args.decoder,
                              beam_width=args.beam_width, max_frames=args.max_frames)
    if args.features:
        result = session.predict_file(args.features, args.sample_id)
    else:
        from .extract_mediapipe import extract_video_timed
        xy, mask, _ = extract_video_timed(args.video, target_fps=30)
        session.start(args.sample_id)
        for coords, valid in zip(xy, mask):
            session.append_landmarks(coords, valid)
        result = session.finish()
    write_json(args.output, result)


if __name__ == "__main__":
    main()
