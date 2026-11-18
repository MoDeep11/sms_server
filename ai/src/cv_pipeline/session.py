from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .preprocess import preprocess_sequence


@dataclass
class GlossPrediction:
    gloss: str
    confidence: float
    window_index: int


@dataclass
class ControlledGlossSession:
    """Sentence-boundary-controlled isolated-gloss inference.

    UI start()/stop() owns sentence boundaries. Within a sentence, overlapping
    15-frame windows and consecutive-label collapse produce the gloss sequence.
    """

    model: torch.nn.Module
    id_to_label: dict[int, str]
    confidence_threshold: float = 0.60
    window_frames: int = 15
    hop_frames: int = 5
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    active: bool = False
    _xyz: list[np.ndarray] = field(default_factory=list)
    _mask: list[np.ndarray] = field(default_factory=list)
    _predictions: list[GlossPrediction] = field(default_factory=list)

    def start(self) -> None:
        self.active = True
        self._xyz.clear()
        self._mask.clear()
        self._predictions.clear()

    @torch.inference_mode()
    def push(self, xyz: np.ndarray, landmark_mask: np.ndarray) -> GlossPrediction | None:
        if not self.active:
            return None
        self._xyz.append(np.asarray(xyz, dtype=np.float32))
        self._mask.append(np.asarray(landmark_mask, dtype=np.float32))
        count = len(self._xyz)
        if count < self.window_frames or (count - self.window_frames) % self.hop_frames:
            return None
        sequence = preprocess_sequence(
            np.stack(self._xyz[-self.window_frames :]),
            np.stack(self._mask[-self.window_frames :]),
            target_frames=self.window_frames,
        )
        features = torch.from_numpy(sequence.features).unsqueeze(0).to(self.device)
        mask = torch.from_numpy(sequence.frame_mask).unsqueeze(0).bool().to(self.device)
        probabilities = self.model(features, mask).softmax(dim=-1)[0]
        confidence, label_id = probabilities.max(dim=-1)
        if confidence.item() < self.confidence_threshold:
            return None
        gloss = self.id_to_label[int(label_id)]
        prediction = GlossPrediction(gloss, float(confidence), len(self._predictions))
        # Collapse consecutive duplicate windows. A later sequence decoder can
        # replace this without changing the start/stop API.
        if not self._predictions or self._predictions[-1].gloss != gloss:
            self._predictions.append(prediction)
            return prediction
        if confidence.item() > self._predictions[-1].confidence:
            self._predictions[-1] = prediction
        return None

    def stop(self) -> list[GlossPrediction]:
        self.active = False
        return list(self._predictions)
