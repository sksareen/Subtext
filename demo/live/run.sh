#!/bin/bash
# Subtext v0.1: live translated captions for any audio on this Mac, fully local.
# Run from Terminal.app (it needs Screen & System Audio Recording permission). Ctrl+C stops it.
# Optional: pass a process id to caption one app only: ./run.sh <pid>
set -uo pipefail
cd "$(dirname "$0")"
REPO=$(cd ../.. && pwd)
export SUBTEXT_HOME=${SUBTEXT_HOME:-$HOME/.subtext}
export SUBTEXT_MODELS=${SUBTEXT_MODELS:-$SUBTEXT_HOME/models}
mkdir -p "$SUBTEXT_HOME"

for f in "$REPO/target/release/subtext-desktop" "$REPO/target/release/examples/ears-stream" \
         "$SUBTEXT_MODELS/ggml-large-v3-turbo-q5_0.bin" "$SUBTEXT_MODELS/nllb-600m-ct2/model.bin" \
         "$SUBTEXT_MODELS/silero_vad.onnx"; do
  [ -e "$f" ] || { echo "Missing $f. Run ./setup.sh first."; exit 1; }
done

if ! curl -s -o /dev/null 127.0.0.1:8178; then
  echo "Starting whisper-server..."
  whisper-server -m "$SUBTEXT_MODELS/ggml-large-v3-turbo-q5_0.bin" --port 8178 --host 127.0.0.1 -l auto \
    >"$SUBTEXT_HOME/whisper-server.log" 2>&1 &
  for _ in $(seq 1 30); do curl -s -o /dev/null 127.0.0.1:8178 && break; sleep 0.5; done
fi

touch "$SUBTEXT_HOME/feed.jsonl"
[ -s "$SUBTEXT_HOME/target_lang" ] || echo spa_Latn >"$SUBTEXT_HOME/target_lang"
[ -s "$SUBTEXT_HOME/source_lang" ] || echo auto >"$SUBTEXT_HOME/source_lang"
pkill -f "target/release/subtext-desktop" 2>/dev/null
SUBTEXT_FEED="$SUBTEXT_HOME/feed.jsonl" SUBTEXT_LANG_FILE="$SUBTEXT_HOME/target_lang" SUBTEXT_SRC_FILE="$SUBTEXT_HOME/source_lang" SUBTEXT_SHOW_ORIGINAL=1 \
  "$REPO/target/release/subtext-desktop" >"$SUBTEXT_HOME/overlay.log" 2>&1 &
OVERLAY=$!
trap 'kill $OVERLAY 2>/dev/null' EXIT

echo "Captions are on screen. Pick the language from the Subtext menu bar icon. Ctrl+C to stop."
uv run --quiet python live.py "$@"
