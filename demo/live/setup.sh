#!/bin/bash
# One-time setup for the Subtext v0.1 live demo (macOS, Apple Silicon).
# Downloads two models (about 1.2 GB on disk, 3 GB of temporary downloads) into $SUBTEXT_MODELS.
set -euo pipefail
cd "$(dirname "$0")"
REPO=$(cd ../.. && pwd)
HOME_DIR=${SUBTEXT_HOME:-$HOME/.subtext}
MODELS=${SUBTEXT_MODELS:-$HOME_DIR/models}
mkdir -p "$MODELS"

command -v whisper-server >/dev/null || { echo "Installing whisper.cpp (brew)"; brew install whisper-cpp; }
command -v uv >/dev/null || { echo "Please install uv: https://docs.astral.sh/uv/"; exit 1; }

W="$MODELS/ggml-large-v3-turbo-q5_0.bin"
[ -s "$W" ] || curl -L --fail -o "$W" https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin

uv sync --group convert
[ -s "$MODELS/nllb-600m-ct2/model.bin" ] || uv run ct2-transformers-converter \
  --model facebook/nllb-200-distilled-600M --quantization int8 --output_dir "$MODELS/nllb-600m-ct2"

(cd "$REPO" && cargo build --release -p subtext-desktop \
  && cargo build --release -p subtext-ears --example ears-stream --no-default-features --features ort-download)

echo "Setup done. Start captions from Terminal.app with: $PWD/run.sh"
