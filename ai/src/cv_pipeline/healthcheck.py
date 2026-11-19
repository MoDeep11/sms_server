"""Container healthcheck for the CV service's custom Health RPC."""

from __future__ import annotations

import os
import sys

import grpc

from .proto.cv.v1 import cv_service_pb2 as pb
from .proto.cv.v1 import cv_service_pb2_grpc as rpc


def main() -> int:
    target = os.getenv("CV_HEALTH_TARGET", "127.0.0.1:50052")
    try:
        with grpc.insecure_channel(target) as channel:
            response = rpc.CvServiceStub(channel).Health(pb.HealthRequest(), timeout=2.0)
        return 0 if response.ready else 1
    except grpc.RpcError:
        return 1


if __name__ == "__main__":
    sys.exit(main())
