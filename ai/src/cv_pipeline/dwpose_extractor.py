"""DWPose whole-body ONNX inference mapped to the canonical74 schema."""
from __future__ import annotations

from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from .aihub_openpose_adapter import FACE_70_INDICES
from .canonical_schema import N_LANDMARKS


DWPOSE_MAPPING_VERSION = "dwpose-coco-wholebody133-canonical74-v1"
LEFT_HAND = np.arange(91, 112)
RIGHT_HAND = np.arange(112, 133)
FACE = np.asarray([23 + index for index in FACE_70_INDICES])
BODY = np.asarray((5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2))


def dwpose_to_canonical(
    keypoints: np.ndarray,
    scores: np.ndarray,
    *,
    confidence_threshold: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """Map COCO-WholeBody 133 keypoints to hands/face/body canonical74."""
    points = np.asarray(keypoints, dtype=np.float32)
    confidence = np.asarray(scores, dtype=np.float32)
    if points.shape != (133, 2) or confidence.shape != (133,):
        raise ValueError("DWPose must return keypoints [133,2] and scores [133]")
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("DWPose confidence threshold must be between 0 and 1")

    selected = np.concatenate((LEFT_HAND, RIGHT_HAND, FACE, BODY))
    selected_xy = points[selected]
    selected_confidence = confidence[selected]
    valid = (
        np.isfinite(selected_xy).all(axis=1)
        & np.isfinite(selected_confidence)
        & (selected_confidence >= confidence_threshold)
    )
    xy = np.zeros((N_LANDMARKS, 2), dtype=np.float32)
    mask = np.zeros(N_LANDMARKS, dtype=np.float32)
    valid_indices = np.flatnonzero(valid)
    xy[valid_indices] = selected_xy[valid]
    mask[valid_indices] = 1.0
    if mask[62] and mask[63]:
        xy[73] = (xy[62] + xy[63]) / 2.0
        mask[73] = 1.0
    return xy, mask


class DwPoseRuntime:
    """Shared, thread-safe detector and pose sessions for all utterances."""

    def __init__(self, detector: Path, pose: Path, *, provider: str = "cuda") -> None:
        detector = Path(detector)
        pose = Path(pose)
        if not detector.is_file() or not pose.is_file():
            raise FileNotFoundError(
                "DWPose ONNX assets are missing; run ai/scripts/download_dwpose_models.sh"
            )
        if provider not in ("cuda", "cpu"):
            raise ValueError("DWPose provider must be 'cuda' or 'cpu'")

        # The CUDA/cuDNN pip wheels must be on LD_LIBRARY_PATH (see Dockerfile.cv);
        # importing torch does not make onnxruntime-gpu find them.
        import onnxruntime as ort

        available = set(ort.get_available_providers())
        requested = "CUDAExecutionProvider" if provider == "cuda" else "CPUExecutionProvider"
        if requested not in available:
            raise RuntimeError(f"DWPose provider {requested} is unavailable: {sorted(available)}")
        providers = [requested]
        if requested != "CPUExecutionProvider":
            providers.append("CPUExecutionProvider")
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.detector = ort.InferenceSession(str(detector), sess_options=options, providers=providers)
        self.pose = ort.InferenceSession(str(pose), sess_options=options, providers=providers)
        if provider == "cuda" and "CUDAExecutionProvider" not in self.detector.get_providers():
            raise RuntimeError("DWPose detector did not activate the CUDA execution provider")
        if provider == "cuda" and "CUDAExecutionProvider" not in self.pose.get_providers():
            raise RuntimeError("DWPose pose model did not activate the CUDA execution provider")
        self.lock = Lock()

    def infer(
        self, image: np.ndarray, previous_center: np.ndarray | None = None
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Return one tracked person's raw COCO-WholeBody keypoints."""
        with self.lock:
            boxes = _detect(self.detector, image)
            box = _select_box(boxes, previous_center, image.shape[1], image.shape[0])
            if box is None:
                return None, None, None
            keypoints, scores = _pose(self.pose, image, box)
        center = np.asarray(((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0), np.float32)
        return keypoints, scores, center


class DwPoseStreamExtractor:
    """Utterance-local person tracking over a shared DWPose runtime."""

    mapping_version = DWPOSE_MAPPING_VERSION

    def __init__(self, runtime: DwPoseRuntime, *, confidence_threshold: float = 0.3) -> None:
        self.runtime = runtime
        self.confidence_threshold = confidence_threshold
        self.center: np.ndarray | None = None
        self.closed = False

    def process(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.closed:
            raise RuntimeError("Extractor is closed")
        keypoints, scores, center = self.runtime.infer(image, self.center)
        if keypoints is None or scores is None:
            return np.zeros((N_LANDMARKS, 2), np.float32), np.zeros(N_LANDMARKS, np.float32)
        self.center = center
        return dwpose_to_canonical(
            keypoints, scores, confidence_threshold=self.confidence_threshold
        )

    def close(self) -> None:
        self.closed = True
        self.center = None


def _detector_input(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float]:
    height, width = size
    canvas = np.full((height, width, 3), 114, dtype=np.uint8)
    ratio = min(height / image.shape[0], width / image.shape[1])
    resized = cv2.resize(
        image,
        (int(image.shape[1] * ratio), int(image.shape[0] * ratio)),
        interpolation=cv2.INTER_LINEAR,
    )
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    return np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32), ratio


def _detector_predictions(output: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    grids = []
    strides = []
    for stride in (8, 16, 32):
        height, width = size[0] // stride, size[1] // stride
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        grid = np.stack((x, y), axis=2).reshape(1, -1, 2)
        grids.append(grid)
        strides.append(np.full((*grid.shape[:2], 1), stride))
    grid = np.concatenate(grids, axis=1)
    expanded = np.concatenate(strides, axis=1)
    result = output.copy()
    result[..., :2] = (result[..., :2] + grid) * expanded
    result[..., 2:4] = np.exp(result[..., 2:4]) * expanded
    return result


def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0.0, x2 - x1 + 1) * np.maximum(0.0, y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        index = int(order[0])
        keep.append(index)
        xx1 = np.maximum(x1[index], x1[order[1:]])
        yy1 = np.maximum(y1[index], y1[order[1:]])
        xx2 = np.minimum(x2[index], x2[order[1:]])
        yy2 = np.minimum(y2[index], y2[order[1:]])
        intersection = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        union = areas[index] + areas[order[1:]] - intersection
        overlap = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        order = order[np.flatnonzero(overlap <= threshold) + 1]
    return keep


def _detect(session: object, image: np.ndarray) -> np.ndarray:
    shape = (640, 640)
    values, ratio = _detector_input(image, shape)
    output = session.run(None, {session.get_inputs()[0].name: values[None]})[0]
    prediction = _detector_predictions(output, shape)[0]
    boxes = prediction[:, :4]
    scores = prediction[:, 4:5] * prediction[:, 5:]
    person_scores = scores[:, 0]
    valid = person_scores > 0.3
    if not valid.any():
        return np.empty((0, 5), np.float32)
    boxes = boxes[valid]
    person_scores = person_scores[valid]
    xyxy = np.empty_like(boxes)
    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    xyxy /= ratio
    keep = _nms(xyxy, person_scores, 0.45)
    return np.concatenate((xyxy[keep], person_scores[keep, None]), axis=1).astype(np.float32)


def _select_box(
    boxes: np.ndarray, previous_center: np.ndarray | None, width: int, height: int
) -> np.ndarray | None:
    if not len(boxes):
        return None
    if previous_center is None:
        areas = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
        return boxes[int(np.argmax(areas * boxes[:, 4]))]
    centers = np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2))
    distances = np.linalg.norm((centers - previous_center) / np.asarray((width, height)), axis=1)
    return boxes[int(np.argmin(distances))]


def _fix_aspect_ratio(scale: np.ndarray, ratio: float) -> np.ndarray:
    width, height = scale
    if width > height * ratio:
        height = width / ratio
    else:
        width = height * ratio
    return np.asarray((width, height), np.float32)


def _third_point(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    direction = first - second
    return second + np.asarray((-direction[1], direction[0]), np.float32)


def _pose_input(
    image: np.ndarray, box: np.ndarray, size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    width, height = size
    center = np.asarray(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), np.float32)
    scale = _fix_aspect_ratio(
        np.asarray((box[2] - box[0], box[3] - box[1]), np.float32) * 1.25,
        width / height,
    )
    source_direction = np.asarray((0.0, -scale[0] / 2.0), np.float32)
    destination_direction = np.asarray((0.0, -width / 2.0), np.float32)
    source = np.stack((center, center + source_direction, _third_point(center, center + source_direction)))
    destination_center = np.asarray((width / 2.0, height / 2.0), np.float32)
    destination = np.stack((
        destination_center,
        destination_center + destination_direction,
        _third_point(destination_center, destination_center + destination_direction),
    ))
    matrix = cv2.getAffineTransform(source.astype(np.float32), destination.astype(np.float32))
    warped = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR)
    normalized = (
        warped.astype(np.float32) - np.asarray((123.675, 116.28, 103.53))
    ) / np.asarray((58.395, 57.12, 57.375))
    return np.ascontiguousarray(normalized.transpose(2, 0, 1), np.float32), center, scale


def _pose(session: object, image: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    input_shape = session.get_inputs()[0].shape
    height, width = int(input_shape[2]), int(input_shape[3])
    values, center, scale = _pose_input(image, box, (width, height))
    outputs = session.run(None, {session.get_inputs()[0].name: values[None]})
    if len(outputs) != 2:
        raise RuntimeError("DWPose model must return SimCC x/y outputs")
    simcc_x, simcc_y = outputs
    x_index = np.argmax(simcc_x, axis=-1)
    y_index = np.argmax(simcc_y, axis=-1)
    scores = np.minimum(np.max(simcc_x, axis=-1), np.max(simcc_y, axis=-1))[0]
    keypoints = np.stack((x_index, y_index), axis=-1).astype(np.float32)[0] / 2.0
    keypoints = keypoints / np.asarray((width, height), np.float32) * scale + center - scale / 2.0
    if keypoints.shape != (133, 2):
        raise RuntimeError(f"DWPose model returned unexpected keypoint shape {keypoints.shape}")
    return keypoints.astype(np.float32), scores.astype(np.float32)
