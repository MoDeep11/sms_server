"""Reference-free sentence inference; return ordered gloss tokens after sentence end."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .canonical_schema import FEATURE_VERSION, SCHEMA_VERSION
from .sequence import decode_glosses, file_sha256
from .sentence_runtime import load_sentence_checkpoint, resolve_device, write_json


class SentenceSession:
    """Explicit start/append/finish interface. BiLSTM requires the full sentence.

    append_landmarks accepts pixel-equivalent canonical74 xy, not raw MediaPipe
    normalized coordinates. Missing detection belongs in landmark_mask, never in
    the time mask. The caller decides when a sentence begins and ends.
    """
    def __init__(self, checkpoint: Path, *, device: str = "auto", decoder: str = "greedy",
                 beam_width: int = 10, max_frames: int = 18000,
                 profile: Path | None = None, input_source: str = 'unknown') -> None:
        if decoder not in ("greedy", "beam") or beam_width < 1 or max_frames < 1:
            raise ValueError("invalid decoder/session limits")
        self.device = resolve_device(device)
        self.model, self.checkpoint = load_sentence_checkpoint(checkpoint, self.device)
        self.id_to_gloss = {index: gloss for gloss, index in self.checkpoint["gloss_to_id"].items()}
        self.decoder, self.beam_width, self.max_frames = decoder, beam_width, max_frames
        candidate = profile or checkpoint.parent / 'inference-profile.json'
        self.profile = json.loads(candidate.read_text()) if candidate.is_file() else None
        if profile is not None and self.profile is None:
            raise FileNotFoundError(profile)
        if self.profile is not None:
            if self.profile['checkpoint_sha256'] != file_sha256(checkpoint) or self.profile['model_name'] != self.checkpoint['model_name']:
                raise ValueError('Auxiliary profile belongs to a different checkpoint')
            if decoder != 'greedy':
                raise ValueError('Scored CV Result currently requires the validated greedy decoder')
        self.input_source = input_source
        self.sample_id: str | None = None
        self.xy: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []
        self.timestamps: list[float] = []

    @torch.inference_mode()
    def predict_features(self, features: np.ndarray, sample_id: str = "sentence") -> dict:
        values = np.asarray(features)
        if (values.dtype != np.float32 or values.ndim != 2 or values.shape[1] != 465
                or not 1 <= len(values) <= self.max_frames or not np.isfinite(values).all()):
            raise ValueError("expected finite float32 [T,465] within session frame limits")
        if self.profile is not None:
            observed = (values[:, 296:370] > .5).any(1)
            hands = (values[:, 296:338] > .5).any(1)
            shoulders = (values[:, 358] > .5) & (values[:, 359] > .5)
            if observed.mean() < .8 or not hands.any() or not shoulders.any():
                return {'schema_version':'cv-result-v2','sample_id':sample_id,'status':'invalid_input',
                        'glosses':[],'predicted_glosses':[],'token_confidences':[],
                        'confidence':None,'sentence_confidence':None,'confidence_scope':'sentence_exact_match',
                        'calibration_status':'input_rejected','is_question':None,'question_score':None,
                        'question_confidence':None,'question_status':'input_rejected',
                        'input_source':self.input_source,'input_fps':15.0,
                        'reason':'insufficient observed frames, hands, or shoulder normalization reference'}
        model_values=values
        if self.profile is not None and self.profile.get('input_adaptation')=='restore30':
            from .cv_result import restore_training_timebase
            model_values=restore_training_timebase(values)
        tensor = torch.from_numpy(model_values.copy()).unsqueeze(0).to(self.device)
        logits = self.model(tensor, torch.ones(1, len(model_values), dtype=torch.bool, device=self.device))
        if self.profile is not None:
            from .cv_result import enriched_result
            return {'sample_id':sample_id,'input_frames':len(values),'model_frames':len(model_values),
                    **enriched_result(values,logits[0],self.id_to_gloss,self.profile,self.input_source)}
        decoded = decode_glosses(logits, torch.tensor([len(values)]), self.id_to_gloss, self.decoder, self.beam_width)
        return {"sample_id": sample_id, "predicted_glosses": decoded[0]}

    def predict_file(self, path: Path, sample_id: str | None = None) -> dict:
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["schema_version"].item()) != SCHEMA_VERSION or str(archive["feature_version"].item()) != FEATURE_VERSION:
                raise ValueError("incompatible feature file schema/version")
            features, mask = archive["features"], archive["frame_mask"]
            timestamps = archive['timestamp_sec'].copy() if 'timestamp_sec' in archive else None
            policy = str(archive['time_policy'].item()) if 'time_policy' in archive else None
            source = str(archive['input_source'].item()) if 'input_source' in archive else None
        length = int(mask.sum())
        if mask.shape != (len(features),) or not np.isin(mask, (0, 1)).all() or not np.array_equal(mask, np.arange(len(features)) < length):
            raise ValueError("invalid feature time mask")
        if self.profile is not None:
            from .cv_result import resample_cached_features, TIME_POLICY_15
            if policy != TIME_POLICY_15:
                if timestamps is None:
                    raise ValueError('Scored feature inference requires timestamps or the validated15fps policy')
                features, timestamps = resample_cached_features(features[:length],timestamps[:length])
                length = len(features)
            if source is None and path.with_suffix('.meta.json').is_file():
                source = json.loads(path.with_suffix('.meta.json').read_text()).get('feature_source')
        previous = self.input_source
        try:
            if source: self.input_source = source
            result=self.predict_features(features[:length], sample_id or path.stem)
            if self.profile is not None and timestamps is not None and length>1:
                result['observed_input_fps'] = float((length-1)/(timestamps[length-1]-timestamps[0]))
            return result
        finally:
            self.input_source = previous

    def start(self, sample_id: str) -> None:
        if self.sample_id is not None or not sample_id:
            raise ValueError("finish/reset the active sentence before starting another")
        self.sample_id = sample_id
        self.xy, self.masks, self.timestamps = [], [], []

    def append_landmarks(self, xy: np.ndarray, landmark_mask: np.ndarray,
                         timestamp_sec: float | None = None) -> None:
        if self.sample_id is None:
            raise ValueError("call start(sample_id) first")
        coords, mask = np.asarray(xy, dtype=np.float32), np.asarray(landmark_mask, dtype=np.float32)
        if (coords.shape != (74, 2) or mask.shape != (74,)
                or not np.isfinite(coords).all() or not np.isin(mask, (0, 1)).all()):
            raise ValueError("expected canonical74 finite pixel xy [74,2] and binary landmark_mask [74]")
        if len(self.xy) >= self.max_frames:
            raise ValueError("sentence exceeds max_frames; inspect the boundary before retrying")
        timestamp = float(timestamp_sec) if timestamp_sec is not None else len(self.xy)/15.
        if not np.isfinite(timestamp) or (self.timestamps and timestamp <= self.timestamps[-1]):
            raise ValueError('Landmark timestamps must be finite and increasing')
        self.xy.append(coords.copy())
        self.masks.append(mask.copy())
        self.timestamps.append(timestamp)

    def finish(self) -> dict:
        if self.sample_id is None or not self.xy:
            raise ValueError("no active sentence with frames")
        from .build_sentence_features import sentence_features
        try:
            coordinates, masks = np.stack(self.xy), np.stack(self.masks)
            if self.profile is not None and not masks.any():
                return self.predict_features(np.zeros((len(masks),465),np.float32),self.sample_id)
            if self.profile is not None:
                from .cv_result import sample_indices
                indices = sample_indices(np.asarray(self.timestamps),15.)
                coordinates, masks = coordinates[indices], masks[indices]
            features, _ = sentence_features(coordinates,masks)
            result=self.predict_features(features, self.sample_id)
            times=np.asarray(self.timestamps)[indices] if self.profile is not None else np.asarray(self.timestamps)
            if len(times)>1:result['observed_input_fps']=float((len(times)-1)/(times[-1]-times[0]))
            return result
        finally:
            self.reset()

    def reset(self) -> None:
        self.sample_id, self.xy, self.masks, self.timestamps = None, [], [], []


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
    parser.add_argument('--profile',type=Path)
    parser.add_argument('--fps',type=float,default=15.0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    session = SentenceSession(args.checkpoint, device=args.device, decoder=args.decoder,
                              beam_width=args.beam_width, max_frames=args.max_frames,
                              profile=args.profile,input_source='mediapipe' if args.video else 'unknown')
    if args.fps != 15 and session.profile is not None:
        parser.error('The validated auxiliary profile requires15fps')
    if args.features:
        result = session.predict_file(args.features, args.sample_id)
    else:
        from .extract_mediapipe import extract_video_timed
        xy, mask, times = extract_video_timed(args.video, target_fps=args.fps)
        session.start(args.sample_id)
        for coords, valid, timestamp in zip(xy, mask, times):
            session.append_landmarks(coords, valid, float(timestamp))
        result = session.finish()
    write_json(args.output, result)


if __name__ == "__main__":
    main()
