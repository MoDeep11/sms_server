"""Bounded JPEG validation and one-utterance MediaPipe tracking."""
from __future__ import annotations

from datetime import datetime, timezone
import re
import struct

import cv2
import numpy as np

from .preprocess import assemble_74, MEDIAPIPE_MAPPING_VERSION

UTC = re.compile(r'^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?Z$')
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def sample_capture_indices(times: np.ndarray, fps: float = 15.) -> np.ndarray:
    """Nearest frame in each capture-time bin; tolerate timestamp rounding/jitter.

    A strict search for the first frame AFTER each grid point drops nominal15fps
    frames rounded a microsecond before the grid. Never duplicate/upsample here.
    """
    times=np.asarray(times,np.float64)
    if times.ndim!=1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError('Increasing capture timestamps required')
    if not np.isfinite(fps) or fps<=0:raise ValueError('Positive target FPS required')
    relative=(times-times[0])*fps
    bins=np.floor(relative+.5).astype(np.int64)
    starts=np.r_[0,np.flatnonzero(np.diff(bins))+1]
    ends=np.r_[starts[1:],len(times)]
    return np.asarray([start+np.argmin(np.abs(relative[start:end]-bins[start]))
                       for start,end in zip(starts,ends)],np.int64)


def utc_nanoseconds(value: str) -> int:
    match = UTC.fullmatch(value)
    if not match:
        raise ValueError('Expected ISO 8601 UTC with Z suffix (up to nanoseconds)')
    stamp = datetime.strptime(match[1], '%Y-%m-%dT%H:%M:%S').replace(tzinfo=timezone.utc)
    delta = stamp - EPOCH
    return (delta.days * 86400 + delta.seconds) * 1_000_000_000 + int((match[2] or '').ljust(9, '0'))


def jpeg_dimensions(data: bytes) -> tuple[int, int]:
    """Read SOF before allocating decoded pixels. Reject excessive header scans."""
    if not data.startswith(b'\xff\xd8'):
        raise ValueError('Expected JPEG SOI')
    cursor = 2
    sof = {0xc0, 0xc1, 0xc2}  # baseline, extended sequential, progressive
    while cursor < min(len(data), 65536):
        if data[cursor] != 0xff:
            raise ValueError('Invalid JPEG marker')
        while cursor < len(data) and data[cursor] == 0xff:
            cursor += 1
        if cursor >= len(data):break
        marker = data[cursor];cursor += 1
        if marker in (0xda, 0xd9):break
        if marker in (0x01, *range(0xd0, 0xd8)):continue
        if cursor + 2 > len(data):break
        size = struct.unpack_from('>H', data, cursor)[0]
        if size < 2 or cursor + size > len(data):break
        if marker in sof:
            if size < 8:break
            height, width = struct.unpack_from('>HH', data, cursor + 3)
            return width, height
        cursor += size
    raise ValueError('Missing/unsupported JPEG SOF')


def decode_jpeg(data: bytes, width: int, height: int, *, max_bytes: int, max_pixels: int) -> np.ndarray:
    if not data or len(data) > max_bytes:
        raise ValueError('JPEG byte limit exceeded or empty')
    if not data.endswith(b'\xff\xd9'):
        raise ValueError('JPEG end marker missing')
    if width < 1 or height < 1 or width * height > max_pixels:
        raise ValueError('Invalid image dimensions/pixel limit')
    if jpeg_dimensions(data) != (width, height):
        raise ValueError('JPEG dimensions differ from declared dimensions')
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.shape != (height, width, 3):
        raise ValueError('JPEG could not be decoded to the declared BGR image')
    return image


class StreamExtractor:
    """Never share an instance between utterances; process ordered BGR images."""
    mapping_version = MEDIAPIPE_MAPPING_VERSION

    def __init__(self) -> None:
        import mediapipe as mp
        self.tracker = mp.solutions.holistic.Holistic(
            static_image_mode=False, model_complexity=1, smooth_landmarks=True,
            refine_face_landmarks=True, min_detection_confidence=.5,
            min_tracking_confidence=.5)
        self.closed = False

    def process(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.closed:raise RuntimeError('Extractor is closed')
        result = self.tracker.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        def array(group):
            return np.asarray([(p.x, p.y, p.z) for p in group.landmark], np.float32) if group else None
        pose = result.pose_landmarks
        xy, mask = assemble_74(array(result.left_hand_landmarks), array(result.right_hand_landmarks),
                               array(result.face_landmarks), array(pose),
                               mapping_version=self.mapping_version,
                               pose_visibility=np.asarray([p.visibility for p in pose.landmark]) if pose else None)
        xy[:, 0] *= image.shape[1];xy[:, 1] *= image.shape[0]
        return xy, mask

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.tracker.close()
