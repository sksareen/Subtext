#!/usr/bin/env bash
# Downloads the translation models used by subtext-translate into a shared directory.
#
#   hymt2/Hy-MT2-1.8B-Q4_K_M.gguf          ~1.1 GB  tencent/Hy-MT2-1.8B-GGUF
#   nllb/encoder_model_quantized.onnx      ~420 MB  Xenova/nllb-200-distilled-600M (int8)
#   nllb/decoder_model_merged_quantized.onnx ~475 MB  (decoder with KV-cache branch)
#   nllb/tokenizer.json, config.json, generation_config.json
#
# Usage: fetch-models.sh [DEST]   (default: <repo>/bench/models/translate, or $SUBTEXT_TRANSLATE_MODELS)
# Worktrees can share one copy: set SUBTEXT_TRANSLATE_MODELS or pass DEST
# (e.g. /home/user/subtext/bench/models/translate). Resumes partial downloads.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dest="${1:-${SUBTEXT_TRANSLATE_MODELS:-$here/../../../bench/models/translate}}"
mkdir -p "$dest/hymt2" "$dest/nllb"

get() { # url file
  if [ -s "$2" ]; then echo "have $2"; return; fi
  echo "get $1"
  curl -fL --retry 3 -C - -o "$2.part" "$1"
  mv "$2.part" "$2"
}

hy=https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF/resolve/main
get "$hy/Hy-MT2-1.8B-Q4_K_M.gguf" "$dest/hymt2/Hy-MT2-1.8B-Q4_K_M.gguf"

nl=https://huggingface.co/Xenova/nllb-200-distilled-600M/resolve/main
get "$nl/onnx/encoder_model_quantized.onnx" "$dest/nllb/encoder_model_quantized.onnx"
get "$nl/onnx/decoder_model_merged_quantized.onnx" "$dest/nllb/decoder_model_merged_quantized.onnx"
for f in tokenizer.json config.json generation_config.json; do get "$nl/$f" "$dest/nllb/$f"; done

echo "models in $dest"
echo "NLLB also needs ONNX Runtime: eval \"\$(crates/subtext-ears/scripts/fetch-ort.sh)\" or set ORT_DYLIB_PATH"
