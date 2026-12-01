"""One immutable model/profile per process; bounded, deadline-aware inference."""
from __future__ import annotations

import json
from copy import copy
from pathlib import Path
from threading import BoundedSemaphore, Lock
import time

import numpy as np

from .sentence_session import SentenceSession
from .sequence import file_sha256


class InferenceBusy(RuntimeError):pass
class InferenceDeadline(RuntimeError):pass


class InferenceWorker:
    def __init__(self, checkpoint: Path, profile: Path, *, device='cpu', max_inflight=8,
                 input_source='mediapipe') -> None:
        native = json.loads(profile.read_text()).get('schema_version') == 'sms-native15-profile-v1'
        if native:
            from sign_recognition.inference import NativeSession
            self.base = NativeSession(checkpoint, profile=profile, device=device, input_source=input_source)
        else:
            self.base = SentenceSession(checkpoint, profile=profile, device=device, input_source=input_source)
        if not native and (self.base.checkpoint['model_name'] != 'tcn' or self.base.profile.get('seed') != 42
                or self.base.profile.get('input_adaptation') != 'restore30'):
            raise ValueError('Service v1 requires the evaluated TCN/restore30 deployment')
        self.checkpoint_sha256, self.profile_sha256 = file_sha256(checkpoint), file_sha256(profile)
        self.model_version = self.base.checkpoint['model_name'] + (
            '-native15-' if native else '-seed42-') + self.checkpoint_sha256[:12]
        self.time_policy = (f'{input_source}-capture15-nearest-grid-v1-native15' if native
                            else f'{input_source}-capture15-nearest-grid-v1-restore30')
        self.capacity = BoundedSemaphore(max_inflight)
        self.lock = Lock()
        self.priority = Lock()
        self.final_waiters = 0

    def predict(self, features: np.ndarray, *, non_manual: bool, deadline: float, preview=False,
                quality: np.ndarray | None=None) -> dict:
        queued = time.monotonic()
        if not self.capacity.acquire(blocking=False):raise InferenceBusy('Inference queue is full')
        try:
            if preview:
                with self.priority:
                    if self.final_waiters or not self.lock.acquire(blocking=False):
                        raise InferenceBusy('Final inference has priority over preview')
            else:
                with self.priority:self.final_waiters += 1
                try:
                    if not self.lock.acquire(timeout=max(0., deadline - time.monotonic())):
                        raise InferenceDeadline('Inference queue deadline exceeded')
                finally:
                    with self.priority:self.final_waiters -= 1
            try:
                if time.monotonic() >= deadline:raise InferenceDeadline('Inference deadline exceeded')
                started = time.monotonic()
                session = copy(self.base)  # shared eval model; per-call metadata/profile overrides
                if not non_manual or preview:
                    if hasattr(session, 'question_enabled'):
                        session.question_enabled = False
                    else:
                        session.profile = {**self.base.profile, 'question':{
                            **self.base.profile['question'], 'model':None, 'calibrator':None}}
                result = session.predict_features(features,**({'quality':quality} if quality is not None else {}))
                result.setdefault('input_frames', len(features))
                result.setdefault('model_frames', 0)  # rejected inputs never ran the model
                result['time_policy'] = self.time_policy
                if not non_manual or preview:
                    result.update(is_question=None, question_confidence=None, question_score=None,
                                  question_status='disabled')
                if preview:
                    result.update(calibration_status='partial_not_calibrated', status='needs_review')
                if time.monotonic() > deadline:raise InferenceDeadline('Inference completed after deadline')
                result.update(queue_wait_ms=(started-queued)*1000,
                              inference_latency_ms=(time.monotonic()-started)*1000,
                              model_version=self.model_version, profile_sha256=self.profile_sha256)
                return result
            finally:self.lock.release()
        finally:self.capacity.release()
