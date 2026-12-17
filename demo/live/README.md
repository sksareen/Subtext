# Subtext v0.1: live captions demo

Translated captions for any audio playing on your Mac, in a floating click-through window. Everything runs on your machine: no network calls after setup.

```
system audio ──► ears-stream ──► whisper.cpp ──► NLLB-200 ──► caption window
 (Core Audio tap)  16 kHz mono   large-v3-turbo   600M int8    (Tauri, feed mode)
```

## Run it

Needs macOS 14.4+ on Apple Silicon, Rust, [uv](https://docs.astral.sh/uv/) and Homebrew.

```sh
demo/live/setup.sh   # once: whisper.cpp, two models (~1.2 GB), release builds
demo/live/run.sh     # from Terminal.app; Ctrl+C stops it
```

The first run asks for **Screen & System Audio Recording** permission for Terminal. If audio stays silent, turn Terminal on in System Settings › Privacy & Security › Screen & System Audio Recording and restart Terminal.

Pick languages from the **Subtext** menu bar icon:

- **Translate to**: English, Spanish (default), Hindi, French, German, Italian, Portuguese, Japanese, Korean, Chinese, Arabic, Russian, Turkish.
- **Spoken language**: Auto-detect (default) or a fixed language. Auto-detect lets you caption any of about 40 languages into any target, e.g. a Spanish show into English. When the speech is already in the target language it is shown as is.

Changes apply from the next caption. `./run.sh <pid>` captions a single app.

## How it works

- `crates/subtext-ears/examples/ears-stream.rs` streams system audio as raw 16 kHz mono f32 on stdout.
- `live.py` cuts it into 4 s chunks (`CHUNK_S`), skips silence, transcribes each with a local `whisper-server`, drops music tags and stock hallucinations, translates with NLLB-200 through CTranslate2, and appends a JSON line per caption to `~/.subtext/feed.jsonl`.
- `subtext-desktop` started with `SUBTEXT_FEED` tails that file instead of running the fake demo pipeline; `SUBTEXT_LANG_FILE` and `SUBTEXT_SRC_FILE` are where its menus write the target and spoken language.

State lives in `~/.subtext` (`SUBTEXT_HOME`), models in `~/.subtext/models` (`SUBTEXT_MODELS`).

## Measured on an M2 MacBook Air (24 GB)

| Step | Time per 4 s chunk |
|---|---|
| whisper large-v3-turbo q5_0 (Metal) | about 1.7 s |
| NLLB-200 600M int8 (CPU) | about 0.2 s |

Captions land roughly 2 s after each 4 s chunk ends.

## Known limits (v0.1)

- Fixed 4 s chunks, not the Silero-gated, LocalAgreement streaming pipeline in `subtext-core`; words can be split across chunks.
- whisper detects the language per 4 s chunk, so mixed-language audio can flip between captions; pin it under Spoken language.
- Song lyrics are weak; spoken dialogue is good.
- macOS only; the Windows capture path exists but this demo is untested there.
