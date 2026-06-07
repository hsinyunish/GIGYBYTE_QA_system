#!/usr/bin/env bash
set -e

mkdir -p models

MODEL_REPO="${MODEL_REPO:-Qwen/Qwen2.5-1.5B-Instruct-GGUF}"
MODEL_FILE="${MODEL_FILE:-qwen2.5-1.5b-instruct-q4_k_m.gguf}"
LOCAL_DIR="${LOCAL_DIR:-models}"

echo "[download_model] Downloading ${MODEL_REPO}/${MODEL_FILE}"
echo "[download_model] Target directory: ${LOCAL_DIR}"

huggingface-cli download "${MODEL_REPO}" "${MODEL_FILE}" \
  --local-dir "${LOCAL_DIR}" \
  --local-dir-use-symlinks False

echo "[download_model] Model path: ${LOCAL_DIR}/${MODEL_FILE}"
