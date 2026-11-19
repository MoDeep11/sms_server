#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
AI_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
REPOSITORY_DIR="$(cd -- "${AI_DIR}/.." && pwd)"
GENERATED_DIR="${AI_DIR}/src/app/generated"

rm -rf -- "${GENERATED_DIR}"
mkdir -p -- "${GENERATED_DIR}"

"${AI_DIR}/.venv/bin/python" -m grpc_tools.protoc \
  -I "${REPOSITORY_DIR}/contracts/proto" \
  --python_out="${GENERATED_DIR}" \
  --pyi_out="${GENERATED_DIR}" \
  --grpc_python_out="${GENERATED_DIR}" \
  "${REPOSITORY_DIR}/contracts/proto/sms/ai/v1/sms_ai.proto" \
  "${REPOSITORY_DIR}/contracts/proto/cv/v1/cv_service.proto"
