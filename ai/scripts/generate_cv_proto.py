"""Regenerate checked-in bindings. Use grpcio-tools==1.62.3 (protobuf4 compatible)."""
from pathlib import Path
import subprocess, sys
ROOT = Path(__file__).resolve().parents[2]
out = ROOT/'ai/src/cv_pipeline/proto'
subprocess.run([sys.executable, '-m', 'grpc_tools.protoc', f'-I{ROOT / "contracts/proto"}',
                f'--python_out={out}', f'--pyi_out={out}', f'--grpc_python_out={out}',
                str(ROOT/'contracts/proto/cv/v1/cv_service.proto')], check=True)
for path in (out/'cv/v1').glob('cv_service_pb2*.py'):
    value = path.read_text().replace('from cv.v1 import cv_service_pb2',
                                     'from cv_pipeline.proto.cv.v1 import cv_service_pb2')
    value = value.replace("'cv.v1.cv_service_pb2'", "'cv_pipeline.proto.cv.v1.cv_service_pb2'")
    path.write_text(value)
