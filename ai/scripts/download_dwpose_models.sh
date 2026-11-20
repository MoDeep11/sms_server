#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="$(cd -- "${SCRIPT_DIR}/../sign_recognition/dwpose_models" && pwd)"

download() {
  local name="$1"
  local sha256="$2"
  local url="https://huggingface.co/yzd-v/DWPose/resolve/main/${name}"
  local target="${TARGET_DIR}/${name}"
  local partial="${target}.partial"
  if [[ -f "${target}" ]] && echo "${sha256}  ${target}" | sha256sum --check --status; then
    echo "${name}: already verified"
    return
  fi
  if ! [[ -f "${partial}" ]] || ! echo "${sha256}  ${partial}" | sha256sum --check --status; then
    curl --fail --location --retry 3 --output "${partial}" "${url}"
  fi
  echo "${sha256}  ${partial}" | sha256sum --check --status
  mv -- "${partial}" "${target}"
  echo "${name}: downloaded and verified"
}

download "yolox_l.onnx" "7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411"
download "dw-ll_ucoco_384.onnx" "724f4ff2439ed61afb86fb8a1951ec39c6220682803b4a8bd4f598cd913b1843"
