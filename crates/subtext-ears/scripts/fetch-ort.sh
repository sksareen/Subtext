#!/usr/bin/env bash
# Fetches libonnxruntime from the official PyPI wheel into a directory (default ./ort-lib)
# and prints the path to export as ORT_DYLIB_PATH. Linux x86_64 / macOS / Windows wheels alike.
set -euo pipefail
dir="${1:-ort-lib}"
mkdir -p "$dir/wheel"
python3 -m pip download onnxruntime --no-deps -d "$dir/wheel" -q
(cd "$dir/wheel" && python3 -m zipfile -e ./*.whl .)
lib=$(find "$dir/wheel/onnxruntime/capi" -name 'libonnxruntime*.so*' -o -name 'libonnxruntime*.dylib' -o -name 'onnxruntime.dll' | head -1)
echo "export ORT_DYLIB_PATH=$(cd "$(dirname "$lib")" && pwd)/$(basename "$lib")"
