# Subtext v0.3: live captions demo

Translated captions for any audio playing on your Mac, in a floating click-through window. Everything runs on your machine: no network calls after setup.

```
system audio ──► Silero VAD ──► Parakeet v3 ──────────┬─► Hy-MT2 1.8B ──► caption window
 (Core Audio tap)  utterances   (Qwen3-ASR 0.6B for    │   (NLLB-200 for   (Tauri, feed mode)
                                other languages)       │    Hindi)
                                                       └─ draft every 0.4 s, final at each pause
```

As of v0.3 the whole pipeline is one native binary, `subtext-live` (`crates/subtext-live`): no Python,
no uv at run time, no whisper-server. Speech and VAD run on sherpa-onnx; translation on Hy-MT2 1.8B
(llama.cpp, Metal on Macs) in a small helper process, `subtext-hymt` (llama.cpp and ONNX Runtime crash
when linked into one binary), with NLLB-200 on CTranslate2 as the optional Hindi fallback. The Python engine
(`live.py`) is still here: `SUBTEXT_ENGINE=python ./run.sh`.

## Run it

Needs macOS 14.4+ on Apple Silicon and Rust. [uv](https://docs.astral.sh/uv/) is only needed once, to convert NLLB.

```sh
demo/live/setup.sh   # once: models (~2 GB), release builds
demo/live/run.sh     # from Terminal.app; Ctrl+C stops it
```

The first run asks for **Screen & System Audio Recording** permission for Terminal. If audio stays silent, turn Terminal on in System Settings › Privacy & Security › Screen & System Audio Recording and restart Terminal.

Pick languages from the **Subtext** menu bar icon:

- **Translate to**: English, Spanish (default), Hindi, French, German, Italian, Portuguese, Japanese, Korean, Chinese, Arabic, Russian, Turkish.
- **Spoken language**: Auto-detect (default) or a fixed language. Auto-detect lets you caption any of about 40 languages into any target, e.g. a Spanish show into English. "Other language" hears 1,600+ more (Omnilingual ASR, downloaded on first pick). When the speech is already in the target language it is shown as is.

- **Speak translations**: reads each final translation aloud. macOS voices by default; `SUBTEXT_VOICE=kokoro` uses Kokoro 82M (English and Chinese; `setup.sh` downloads it when set). `./run.sh --speak`, or `echo on > ~/.subtext/speak`, does the same without the menu.

Changes apply from the next caption. `./run.sh <pid>` captions a single app.

## How it works

- `subtext-live` captures system audio in-process (`subtext-ears`, Core Audio process tap) and runs Silero
  VAD on it. While someone is speaking it decodes every 0.4 s (`DECODE_MS`, backing off if decoding gets
  slow) and shows a draft. Words that two decodes in a row agree on, and that are not in the last second,
  are locked (LocalAgreement-2), so each draft only re-decodes the unlocked tail plus 0.6 s of context:
  drafts stay cheap however long someone talks. At the first 0.35 s pause (`MIN_SILENCE_S`) the caption
  is committed, straight from the last draft when it already heard the end.
- Speech runs on Parakeet TDT 0.6B v3 (int8) for its 25 European languages. Every other language goes to
  Qwen3-ASR 0.6B. In auto-detect mode the first 3 s of each utterance are checked in the background
  (Qwen3-ASR's transcript script: kana, Hangul, Han, Devanagari, Arabic, ...), so it never holds up the words.
- Translation (Hy-MT2 1.8B, greedy; NLLB-200 into Hindi when installed) runs on its own thread: finals
  first, then the newest draft. Hy-MT2 needs no source language.
  Source words appear immediately; the translation replaces them as soon as it is ready.
- Captions are JSON lines in `~/.subtext/feed.jsonl`; a draft and its final share an `id`.
  `subtext-desktop` started with `SUBTEXT_FEED` tails that file; `SUBTEXT_LANG_FILE` and `SUBTEXT_SRC_FILE`
  are where its menus write the target and spoken language.
- Threads: `ASR_THREADS` (default 4) for speech, `MT_THREADS` (default the same) for translation.
- `SUBTEXT_MT=hymt|nllb` picks the translator. Default: Hy-MT2 on macOS (Metal); NLLB elsewhere when
  installed, since Hy-MT2 on a CPU alone takes seconds per sentence (cloud replay: 14 s to first translation).

State lives in `~/.subtext` (`SUBTEXT_HOME`), models in `~/.subtext/models` (`SUBTEXT_MODELS`).

## Conversation mode

Two engines can share one feed. The default one captions system audio (the other person). A second one,
`subtext-live --mic --target eng_Latn --speak --tag you`, translates your microphone into their language and
speaks it. Give it `SUBTEXT_ID_BASE=1000000000` and the same `SUBTEXT_FEED` so caption ids do not clash;
records from `--tag you` carry `"speaker":"you"` and the overlay prefixes them with "You: ". `--mic` works on
macOS and Windows only. The menu bar app starts both from **Conversation mode** and **Their language**. Use
headphones, or your own spoken translation is captured back by the system-audio engine.

## Latency

Both engines log each caption's latency and print p50 / p95 in milliseconds when you stop them:

- **first words**: speech starts until its first words are on screen,
- **first translation**: speech starts until translated words are on screen,
- **final**: speech ends until the committed translation is on screen (includes the 0.35 s pause that ends it).

To measure without capture permission, replay a recording (16 kHz mono WAV) at real-time speed:

```sh
target/release/subtext-live --replay talk.wav --source en --report latency.json
SUBTEXT_EARS_CMD="python replay.py talk.wav" uv run python live.py   # the Python engine
target/release/subtext-live --bench-mt sentences.txt                 # translation alone, per sentence
```

| | v0.1 (M2 MacBook Pro) | v0.2 Python (cloud) | v0.3 Rust (cloud) |
|---|---|---|---|
| First words on screen | 3,900 ms avg, 5,900 ms worst | 723 ms p50, 1,519 ms p95 | 580 to 627 ms p50, 1,055 to 1,070 ms p95 |
| First translation | same as above | 1,222 ms p50, 3,792 ms p95 | 5,048 to 6,407 ms p50 |
| Final after speech ends | 0 to 5,900 ms | 1,741 ms p50, 3,774 ms p95 | 4,243 to 5,633 ms p50 |
| Translation alone, per sentence | | 853 ms p50 | 1,447 ms p50 |

Cloud = 4 vCPU Intel Xeon, no GPU, same replay for both engines: 15 LibriSpeech utterances (160 s,
English to Spanish, spoken language pinned). First words are now faster than Python's: the first draft of a caption
no longer waits for the slow-decode back-off (live.py has the same fix now). Translation is slower on this box
only because the Python CTranslate2 wheel ships Intel MKL and the Rust build uses ruy; on Apple Silicon
both use Apple Accelerate. On an M2 MacBook Pro, before the first-words fix: translation alone 998 ms (Rust) vs
1,089 ms (Python) per sentence; first words 1,169 ms vs 508 ms p50. Re-measure with:
`demo/live/run.sh --replay talk.wav --source en`.

## Known limits

- In auto-detect mode the spoken language changes only after two lines in a row agree (one misheard line can't flip a video), so the first line after a real switch may keep the old label; pin the language under Spoken language to skip detection.
- Qwen3-ASR re-decodes the whole utterance for each draft (no word timestamps), so Chinese, Japanese and Korean drafts are slower than European ones.
- Without Whisper's language head, a transcript's language comes from its script or, for Latin and Cyrillic, a text classifier (whatlang). Very short lines can be mislabeled ("Esta prenda es amplia" came back as Portuguese once).
- Spoken output reads finals only, so it trails the captions by a sentence. When lines arrive faster than it can read them, it skips to the newest one (and reads at 1.2x while behind).
- Song lyrics are weak; spoken dialogue is good.
- macOS only; the Windows capture path exists but this demo is untested there.
