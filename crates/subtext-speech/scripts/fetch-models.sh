#!/usr/bin/env bash
# Downloads the sherpa-onnx ASR models used by the subtext-speech backends into
# bench/models/ (override with the first argument or SUBTEXT_MODELS). Safe to re-run:
# models that already unpacked are skipped. Needs curl and tar with bzip2 support.
# Source: https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dest="${1:-${SUBTEXT_MODELS:-$here/../../../bench/models}}"
mkdir -p "$dest"
dest="$(cd "$dest" && pwd)"
base="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"

# directory name == archive name without .tar.bz2; second field is a file that must exist
models=(
  "sherpa-onnx-moonshine-base-en-int8 tokens.txt"                  # moonshine-base
  "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8 tokens.txt"          # parakeet-v3
  "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25 decoder.int8.onnx"   # qwen3-asr-0.6b
)

for entry in "${models[@]}"; do
  read -r name probe <<<"$entry"
  if [ -f "$dest/$name/$probe" ]; then echo "have $name"; continue; fi
  echo "fetching $name"
  tmp="$(mktemp -d "$dest/.dl.XXXXXX")"
  curl -fL --retry 3 -o "$tmp/$name.tar.bz2" "$base/$name.tar.bz2"
  tar -xjf "$tmp/$name.tar.bz2" -C "$tmp"
  rm -rf "$dest/$name"
  mv "$tmp/$name" "$dest/$name"
  rm -rf "$tmp"
done

# The sherpa-onnx-sys build script downloads its static library itself, but with its own TLS
# roots, which fails behind an intercepting proxy. This pre-fetches it; then build with
#   export SHERPA_ONNX_ARCHIVE_DIR=$dest/.sherpa-lib
lib=sherpa-onnx-v2.0.4-linux-x64-static-lib.tar.bz2
if [ "$(uname -sm)" = "Linux x86_64" ] && [ ! -f "$dest/.sherpa-lib/$lib" ]; then
  mkdir -p "$dest/.sherpa-lib"
  curl -fL --retry 3 -o "$dest/.sherpa-lib/$lib" "https://github.com/k2-fsa/sherpa-onnx/releases/download/v2.0.4/$lib"
fi
echo "models in $dest"
