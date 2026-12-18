#!/bin/bash
# One-time setup for Subtext live captions (macOS 14.4+, Apple Silicon).
# Builds the native engine and caption window, and downloads the models into $SUBTEXT_MODELS:
# Parakeet v3 + Silero VAD (~0.7 GB), Whisper tiny for language ID (0.1 GB), Whisper turbo for
# languages Parakeet does not speak (0.6 GB) and NLLB-200 600M int8 (0.6 GB).
# SUBTEXT_ENGINE=python also sets up the older Python engine (live.py, whisper.cpp).
set -euo pipefail
cd "$(dirname "$0")"
REPO=$(cd ../.. && pwd)
HOME_DIR=${SUBTEXT_HOME:-$HOME/.subtext}
MODELS=${SUBTEXT_MODELS:-$HOME_DIR/models}
REL=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models
mkdir -p "$MODELS"

fetch_tar() { # sherpa-onnx model archive -> $MODELS/<name>/
  [ -d "$MODELS/$1" ] && [ -n "$(ls -A "$MODELS/$1")" ] && return
  echo "Downloading $1"
  curl -L --fail --retry 3 -o "$MODELS/$1.tar.bz2" "$REL/$1.tar.bz2"
  tar xjf "$MODELS/$1.tar.bz2" -C "$MODELS" && rm "$MODELS/$1.tar.bz2"
}

fetch_tar sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8
fetch_tar sherpa-onnx-whisper-tiny
fetch_tar sherpa-onnx-whisper-turbo
[ -s "$MODELS/silero_vad.onnx" ] || curl -L --fail -o "$MODELS/silero_vad.onnx" "$REL/silero_vad.onnx"

# NLLB-200 600M, converted once to CTranslate2 int8 (needs uv; pulls torch for the conversion only).
N="$MODELS/nllb-600m-ct2"
if [ ! -s "$N/model.bin" ]; then
  command -v uv >/dev/null || { echo "Please install uv (https://docs.astral.sh/uv/) for the one-time NLLB conversion"; exit 1; }
  uv sync --group convert
  uv run ct2-transformers-converter --model facebook/nllb-200-distilled-600M --quantization int8 --output_dir "$N"
fi
[ -s "$N/tokenizer.json" ] || curl -L --fail -o "$N/tokenizer.json" \
  https://huggingface.co/facebook/nllb-200-distilled-600M/resolve/main/tokenizer.json

(cd "$REPO" && cargo build --release -p subtext-live -p subtext-desktop)

if [ "${SUBTEXT_ENGINE:-rust}" = python ]; then
  command -v whisper-server >/dev/null || brew install whisper-cpp
  W="$MODELS/ggml-large-v3-turbo-q5_0.bin"
  [ -s "$W" ] || curl -L --fail -o "$W" https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin
  uv sync
  (cd "$REPO" && cargo build --release -p subtext-ears --example ears-stream --no-default-features --features ort-download)
fi

echo "Setup done. Start captions from Terminal.app with: $PWD/run.sh"
