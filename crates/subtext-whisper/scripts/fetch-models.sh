#!/usr/bin/env bash
# Fetches whisper.cpp ggml models from huggingface.co/ggerganov/whisper.cpp.
# Usage: fetch-models.sh [dest-dir]   (default: $SUBTEXT_MODELS/whisper or bench/models/whisper)
set -euo pipefail
dest="${1:-${SUBTEXT_MODELS:-bench/models}/whisper}"
mkdir -p "$dest"
base=https://huggingface.co/ggerganov/whisper.cpp/resolve/main
for f in ggml-large-v3-turbo-q5_0.bin ggml-small.bin; do
  if [ -s "$dest/$f" ]; then echo "have $f"; continue; fi
  curl -fL --retry 3 -o "$dest/$f.part" "$base/$f"
  mv "$dest/$f.part" "$dest/$f"
done
ls -lh "$dest"
