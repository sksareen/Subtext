# Subtext v0.2: live captions demo

Translated captions for any audio playing on your Mac, in a floating click-through window. Everything runs on your machine: no network calls after setup.

```
system audio ──► ears-stream ──► Silero VAD ──► Parakeet v3 ─┬─► NLLB-200 ──► caption window
 (Core Audio tap)  16 kHz mono   utterances   (or whisper.cpp  │   600M int8    (Tauri, feed mode)
                                              for other langs) └─ draft every 0.4 s, final at each pause
```

## Run it

Needs macOS 14.4+ on Apple Silicon, Rust, [uv](https://docs.astral.sh/uv/) and Homebrew.

```sh
demo/live/setup.sh   # once: whisper.cpp, three models (~1.9 GB), release builds
demo/live/run.sh     # from Terminal.app; Ctrl+C stops it
```

The first run asks for **Screen & System Audio Recording** permission for Terminal. If audio stays silent, turn Terminal on in System Settings › Privacy & Security › Screen & System Audio Recording and restart Terminal.

Pick languages from the **Subtext** menu bar icon:

- **Translate to**: English, Spanish (default), Hindi, French, German, Italian, Portuguese, Japanese, Korean, Chinese, Arabic, Russian, Turkish.
- **Spoken language**: Auto-detect (default) or a fixed language. Auto-detect lets you caption any of about 40 languages into any target, e.g. a Spanish show into English. When the speech is already in the target language it is shown as is.

Changes apply from the next caption. `./run.sh <pid>` captions a single app.

## How it works

- `crates/subtext-ears/examples/ears-stream.rs` streams system audio as raw 16 kHz mono f32 on stdout.
- `live.py` runs Silero VAD on it. While someone is speaking it decodes every 0.4 s (`DECODE_MS`, backing
  off if decoding gets slow) and shows a draft. Words that two decodes in a row agree on, and that are not
  in the last second, are locked (LocalAgreement-2), so each draft only re-decodes the unlocked tail plus
  0.6 s of context: drafts stay cheap however long someone talks. At the first 0.35 s pause
  (`MIN_SILENCE_S`) the caption is committed, straight from the last draft when it already heard the end.
- Speech runs on Parakeet TDT 0.6B v3 (sherpa-onnx, int8, CPU) for its 25 European languages. Every other
  language goes to the local `whisper-server` (large-v3-turbo). In auto-detect mode whisper only identifies
  the language of each utterance in the background, so it never holds up the words.
- Translation (NLLB-200, CTranslate2, greedy) runs on its own thread: finals first, then the newest draft.
  Source words appear immediately; the translation replaces them as soon as it is ready.
- Captions are JSON lines in `~/.subtext/feed.jsonl`; a draft and its final share an `id`.
  `subtext-desktop` started with `SUBTEXT_FEED` tails that file; `SUBTEXT_LANG_FILE` and `SUBTEXT_SRC_FILE`
  are where its menus write the target and spoken language.

State lives in `~/.subtext` (`SUBTEXT_HOME`), models in `~/.subtext/models` (`SUBTEXT_MODELS`).

## Latency

`live.py` logs each caption's latency and prints p50 / p95 in milliseconds when you stop it:

- **first words**: speech starts until its first words are on screen,
- **first translation**: speech starts until translated words are on screen,
- **final**: speech ends until the committed translation is on screen (includes the 0.35 s pause that ends it).

To measure without capture permission, replay a recording at real-time speed:

```sh
SUBTEXT_EARS_CMD="python replay.py talk.wav" uv run python live.py   # 16 kHz mono WAV
```

| | v0.1 (M2 Air) | v0.2 (4 vCPU cloud Xeon, no GPU) |
|---|---|---|
| First words on screen | 3,900 ms average, 5,900 ms worst (wait for the 4 s chunk, then 1,700 ms whisper + 200 ms NLLB) | 630 ms p50, 1,020 ms p95 |
| First translation | same as above | 920 ms p50, 3,340 ms p95 |
| Final after speech ends | 0 to 5,900 ms depending on where the chunk boundary fell | 1,480 ms p50, 3,290 ms p95 |

v0.2 was measured on 22 LibriSpeech utterances (2.6 min, English to Spanish) on a 4-core cloud CPU where
speech, translation and drafts compete for the same cores, so the tail is CPU starvation. Run it on the Mac for real numbers.

## Known limits (v0.1)

- The Rust `subtext-core` pipeline is the long-term home for this loop; `live.py` is the fast way to try it.
- In auto-detect mode the first utterance after a language switch waits for whisper's language check before it is translated; pin the language under Spoken language to skip that.
- Song lyrics are weak; spoken dialogue is good.
- macOS only; the Windows capture path exists but this demo is untested there.
