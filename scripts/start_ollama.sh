#!/usr/bin/env bash
# Start Ollama server from project .ollama (no sudo). Run from repo root.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OLLAMA_DIR="${ROOT}/.ollama"
if [[ ! -x "${OLLAMA_DIR}/bin/ollama" ]]; then
  echo "Ollama not found at ${OLLAMA_DIR}. Install with:"
  echo "  mkdir -p .ollama && cd .ollama"
  echo "  curl -fsSL https://ollama.com/download/ollama-linux-amd64.tar.zst -o ollama.tar.zst"
  echo "  zstd -d -c ollama.tar.zst | tar -xv"
  exit 1
fi
export OLLAMA_MODELS="${OLLAMA_DIR}/models"
export LD_LIBRARY_PATH="${OLLAMA_DIR}/lib/ollama:${LD_LIBRARY_PATH:-}"
exec "${OLLAMA_DIR}/bin/ollama" serve
