#!/bin/bash
# Builds Subtext.app and Subtext_*.dmg for Apple Silicon. Run on an arm64 Mac.
#   apps/subtext-desktop/scripts/package-mac.sh
# Output: target/aarch64-apple-darwin/release/bundle/{macos,dmg}/
set -euo pipefail
cd "$(dirname "$0")/../../.."
TARGET=aarch64-apple-darwin
APP=apps/subtext-desktop

# sherpa-onnx / ct2rs need an arm64 cmake (an x86 /usr/local/bin/cmake under Rosetta fails).
cargo build --release --target "$TARGET" -p subtext-live -p subtext-hymt

# Tauri externalBin wants binaries/<name>-<target-triple>; it copies them to Contents/MacOS/<name>.
mkdir -p "$APP/binaries"
for bin in subtext-live subtext-hymt; do
  cp "target/$TARGET/release/$bin" "$APP/binaries/$bin-$TARGET"
done

# Tauri CLI: `cargo install tauri-cli --version '^2' --locked` (or `npm i -g @tauri-apps/cli`).
cd "$APP"
cargo tauri build --target "$TARGET" --config tauri.bundle.conf.json
