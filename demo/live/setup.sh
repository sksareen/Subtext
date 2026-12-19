#!/bin/bash
# One-time setup for Subtext live captions (macOS 14.4+, Apple Silicon).
# Builds the native engine and caption window, and downloads the models into $SUBTEXT_MODELS:
# Parakeet v3 + Silero VAD (0.7 GB), Qwen3-ASR 0.6B for Chinese, Japanese, Korean, Hindi and other
# languages Parakeet does not speak (0.9 GB) and Hy-MT2 1.8B for translation (1.1 GB).
# Optional: NLLB-200 600M (better into Hindi), converted once if uv is installed.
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
fetch_tar sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25
[ -s "$MODELS/silero_vad.onnx" ] || curl -L --fail -o "$MODELS/silero_vad.onnx" "$REL/silero_vad.onnx"

H="$MODELS/hymt2/Hy-MT2-1.8B-Q4_K_M.gguf"
mkdir -p "$MODELS/hymt2"
[ -s "$H" ] || curl -L --fail --retry 3 -o "$H" \
  https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF/resolve/main/Hy-MT2-1.8B-Q4_K_M.gguf

# Spoken output: macOS uses its own voices (nothing to download). Kokoro 82M (English, Chinese)
# is the open-model voice elsewhere, or on macOS with SUBTEXT_VOICE=kokoro.
TTS_REL=https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models
if [ "$(uname)" != Darwin ] || [ "${SUBTEXT_VOICE:-}" = kokoro ]; then
  if [ ! -s "$MODELS/kokoro-int8-multi-lang-v1_0/model.int8.onnx" ]; then
    curl -L --fail --retry 3 -o "$MODELS/kokoro.tar.bz2" "$TTS_REL/kokoro-int8-multi-lang-v1_0.tar.bz2"
    tar xjf "$MODELS/kokoro.tar.bz2" -C "$MODELS" && rm "$MODELS/kokoro.tar.bz2"
  fi
fi

# Optional Omnilingual ASR (1,600+ spoken languages, ~360 MB): SUBTEXT_OMNI=1 demo/live/setup.sh
if [ "${SUBTEXT_OMNI:-}" = 1 ]; then
  fetch_tar sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12
fi

# Optional NLLB-200 600M, converted once to CTranslate2 int8 (pulls torch for the conversion only).
N="$MODELS/nllb-600m-ct2"
if [ ! -s "$N/model.bin" ] && command -v uv >/dev/null; then
  uv sync --group convert
  uv run ct2-transformers-converter --model facebook/nllb-200-distilled-600M --quantization int8 --output_dir "$N"
fi
if [ -s "$N/model.bin" ] && [ ! -s "$N/tokenizer.json" ]; then
  curl -L --fail -o "$N/tokenizer.json" https://huggingface.co/facebook/nllb-200-distilled-600M/resolve/main/tokenizer.json
fi

(cd "$REPO" && cargo build --release -p subtext-live -p subtext-hymt -p subtext-desktop)

if [ "${SUBTEXT_ENGINE:-rust}" = python ]; then
  command -v whisper-server >/dev/null || brew install whisper-cpp
  W="$MODELS/ggml-large-v3-turbo-q5_0.bin"
  [ -s "$W" ] || curl -L --fail -o "$W" https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin
  uv sync
  (cd "$REPO" && cargo build --release -p subtext-ears --example ears-stream --no-default-features --features ort-download)
fi

echo "Setup done. Start captions from Terminal.app with: $PWD/run.sh"
