"""Training-matched YOLOX-M + RTMW-x 384x288, with utterance-local tracking.

Preprocessing/SimCC decoding uses the same rtmlib 0.0.16 implementation as
rtmw-extract15-v1. No hand refiner, MediaPipe fallback, mirroring or smoothing.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from threading import Lock

import numpy as np

RTMW_MAPPING_VERSION = 'coco133-canonical74-v1'
PERSON_SHA256 = '3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23'
POSE_SHA256 = 'bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054'
FACE_INDICES = (26, 25, 23, 22, 21, 20, 18, 17, *range(48, 60))
BODY_INDICES = (5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2)
CANONICAL_INDICES = [*range(91, 112), *range(112, 133), *(23 + i for i in FACE_INDICES), *BODY_INDICES]


def rtmw_to_canonical(points, scores, shape, threshold=.3):
    """Return xy, mask, raw scores exactly as the frozen extraction adapter."""
    points, scores = np.asarray(points, np.float32), np.asarray(scores, np.float32)
    if points.shape != (133, 2) or scores.shape != (133,):
        raise ValueError('RTMW requires [133,2] coordinates and [133] scores')
    if not np.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError('RTMW threshold must be in (0,1]')
    xy, confidence = np.zeros((74, 2), np.float32), np.zeros(74, np.float32)
    xy[:73], confidence[:73] = points[CANONICAL_INDICES], scores[CANONICAL_INDICES]
    xy[73] = (xy[62] + xy[63]) / 2
    confidence[73] = min(confidence[62], confidence[63])
    height, width = shape[:2]
    valid = (np.isfinite(xy).all(1) & np.isfinite(confidence) & (confidence >= threshold)
             & (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height))
    confidence[~np.isfinite(confidence)] = 0
    xy[~valid] = 0
    return xy, valid.astype(np.float32), confidence


def _verify(path, expected):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError('RTMW assets missing; run ai/scripts/download_rtmw_models.py')
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f'RTMW training asset SHA256 mismatch: {path.name}')
    return path


def _network(kind, path, provider, threads):
    import onnxruntime as ort
    from rtmlib import RTMPose, YOLOX
    requested = 'CUDAExecutionProvider' if provider == 'cuda' else 'CPUExecutionProvider'
    if requested not in ort.get_available_providers():
        raise RuntimeError(f'RTMW provider unavailable: {requested}')
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    options.log_severity_level = 3
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    cls = YOLOX if kind == 'person' else RTMPose
    model = cls.__new__(cls)
    model.onnx_model = str(path)
    model.model_input_size = (640, 640) if kind == 'person' else (288, 384)
    model.backend, model.device = 'onnxruntime', provider
    model.mean = None if kind == 'person' else (123.675, 116.28, 103.53)
    model.std = None if kind == 'person' else (58.395, 57.12, 57.375)
    if kind == 'person':
        model.nms_thr, model.score_thr = .45, .5
        model.det_mode, model.det_categories = 'human', [0]
    else:
        model.to_openpose = False
    model.session = ort.InferenceSession(str(path), sess_options=options, providers=[requested])
    if requested not in model.session.get_providers():
        raise RuntimeError(f'RTMW provider did not activate: {requested}')
    expected = [1, 3, 640, 640] if kind == 'person' else [1, 3, 384, 288]
    actual=model.session.get_inputs()[0].shape
    if len(actual)!=4 or actual[1:]!=expected[1:] or (isinstance(actual[0],int) and actual[0]!=1):
        raise ValueError(f'RTMW {kind} ONNX input must be {expected}')
    return model


class RtmwRuntime:
    """Shared ONNX sessions; tracking state belongs to individual utterances."""
    def __init__(self, detector, pose, *, provider='cpu', threads=2):
        if provider not in ('cpu', 'cuda') or threads < 1:
            raise ValueError('Invalid RTMW provider/threads')
        self.detector = _network('person', _verify(detector, PERSON_SHA256), provider, threads)
        self.pose = _network('rtmw', _verify(pose, POSE_SHA256), provider, threads)
        self.lock = Lock()

    def infer(self, image, select_box):
        with self.lock:
            box = select_box(self.detector(image))
            if box is None: return None, None
            points, scores = self.pose(image, bboxes=[box])
            return points[0], scores[0]


class RtmwStreamExtractor:
    mapping_version = RTMW_MAPPING_VERSION
    def __init__(self, runtime, *, confidence_threshold=.3):
        if not np.isfinite(confidence_threshold) or not 0 < confidence_threshold <= 1:
            raise ValueError('Invalid RTMW threshold')
        self.runtime, self.threshold = runtime, confidence_threshold
        self.previous_box, self.lost, self.closed = None, 0, False

    def _select_box(self, boxes):
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        if not len(boxes):
            self.lost += 1
            if self.lost > 30: self.previous_box = None
            return None
        areas = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(1)
        if self.previous_box is None:
            selected = int(np.argmax(areas))
        else:
            old = self.previous_box
            intersection = np.maximum(0, np.minimum(boxes[:, 2:], old[2:]) - np.maximum(boxes[:, :2], old[:2])).prod(1)
            overlap = intersection / np.maximum(areas + np.prod(old[2:] - old[:2]) - intersection, 1)
            selected = int(np.argmax(overlap))
            if overlap[selected] < .1:
                self.lost += 1
                if self.lost > 30: self.previous_box = None
                return None
        self.previous_box, self.lost = boxes[selected].copy(), 0
        return self.previous_box

    def process(self, image):
        if self.closed: raise RuntimeError('Extractor is closed')
        points, scores = self.runtime.infer(image, self._select_box)
        if points is None:
            return np.zeros((74, 2), np.float32), np.zeros(74, np.float32), np.zeros(74, np.float32)
        return rtmw_to_canonical(points, scores, image.shape, self.threshold)

    def close(self):
        self.closed = True
        self.previous_box, self.lost = None, 0
