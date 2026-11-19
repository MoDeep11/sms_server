from __future__ import annotations

from dataclasses import dataclass
import os


@dataclass(frozen=True, slots=True)
class CvSettings:
    target: str = "cv:50052"
    final_timeout_seconds: float = 7.0
    pending_frame_limit: int = 24
    backpressure_timeout_seconds: float = 5.0

    @classmethod
    def from_env(cls) -> "CvSettings":
        target = os.getenv("CV_GRPC_TARGET", "cv:50052").strip()
        if not target:
            raise ValueError("CV_GRPC_TARGET must not be empty")
        return cls(target=target)
