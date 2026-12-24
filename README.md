# Subtext

Live translated captions for any audio playing on your Mac. On-device, free, open source.

![Subtext captioning a video](docs/demo.gif)

<!-- docs/demo.gif is to be recorded. -->

## What it does

Subtext listens to whatever your Mac is playing and shows translated captions in a floating window. The window is click-through, so it never gets in your way.

It works with Zoom, YouTube, Twitch, games, or a show in a browser. It taps system audio, so the app does not need to cooperate.

- Captions appear as people speak. Words show up first, and the translation replaces them as soon as it is ready.
- Pick the target language from the menu bar icon. Spoken language can be auto-detected or pinned.
- Turn on **Speak translations** and each translated line is read aloud too, by an on-device voice.
- Turn on **Conversation mode** and your own microphone is translated into the other person's language (pick it under **Their language**) and spoken aloud, while their audio keeps being captioned for you. Your lines show as "You: ...".
- Everything runs on your machine. No account, no API key, no time cap.

## How it compares

| | Subtext | Gemini Live Translate | Apple Live Translation | Windows Live Captions | Chrome Live Translate |
| --- | --- | --- | --- | --- | --- |
| Any app's audio on a desktop | **Yes** | No | No | Yes (Copilot+ PCs) | Chrome tabs |
| On-device, offline | **Yes** | No, cloud | Yes | Yes | No |
| First words on screen | **524 ms** p50 (measured) | "under 2 s" | not published | not published | not published |
| Translates into | **202 languages** | 70+ | 11 | English | 100+ |
| Hears | **1,600+ languages** (about 40 auto-detected) | 70+ | 11 | 44 | Live Caption languages |
| Spoken translation | Yes; English can sound like the speaker (experimental) | Yes, in the speaker's voice | Yes, AirPods | No | No |
| Two-way conversation | Yes | One direction per session | Yes | No | No |
| Price | **Free, no caps** | Paid plans for Meet | Apple devices | Copilot+ PCs | Free |
| Open source | **Yes** | No | No | No | No |

Full scorecard, with Pixel, open-source tools, accuracy numbers, sources and where we are still behind:
[docs/scorecard.md](docs/scorecard.md).

## Install

1. Download `Subtext.dmg` from [GitHub Releases](https://github.com/sksareen/subtext/releases) and drag Subtext to Applications. Needs macOS 14.4 or later on Apple silicon.
2. The build isn't notarized yet, so the first time, right-click Subtext in Applications and choose **Open** (or run `xattr -dr com.apple.quarantine /Applications/Subtext.app`).
3. Click the menu bar icon and choose **Start captions**. The first start downloads about 1.7 GB of models, with progress in the caption window; captions start when that's done. Chinese, Japanese, Korean and Hindi need one more download (about 950 MB) that runs in the background.
4. macOS asks to let Subtext record system audio. Allow it. If you said no, the caption window tells you where to turn it back on.

From source, you need macOS 14.4 or later, Apple Silicon, and Rust:

```sh
demo/live/setup.sh   # once: downloads models (about 2.7 GB) and builds release binaries
demo/live/run.sh     # run from Terminal.app; Ctrl+C stops it
demo/live/run.sh --speak   # same, and read each translation aloud
```

The first run asks for Screen & System Audio Recording permission for Terminal. If audio stays silent, turn Terminal on under System Settings > Privacy & Security > Screen & System Audio Recording, then restart Terminal.

`demo/live/run.sh <pid>` captions a single app.

## How it works

```
system audio --> Silero VAD --> Parakeet TDT 0.6B v3 --+--> Hy-MT2 1.8B --> caption window
(Core Audio tap)  utterances    (Qwen3-ASR 0.6B for     |    (llama.cpp,     (click-through)
                                 other languages)        |     Metal)         + menu bar picker
                                                         |    NLLB-200 for Hindi (optional)
                                                         +-- draft every 0.4 s, final at each pause
```

- One native Rust engine, `crates/subtext-live`, runs capture, VAD, speech and translation. No Python at run time.
- Translation runs in a small helper, `crates/subtext-hymt`. llama.cpp and ONNX Runtime crash when linked into one binary, so they live in separate processes.
- While someone speaks, Subtext decodes every 0.4 s and shows a draft. Words that two decodes in a row agree on are locked (LocalAgreement-2). At the first 0.35 s pause, the caption is committed.
- Speech models run on sherpa-onnx. Parakeet covers 25 European languages. Everything else goes to Qwen3-ASR.
- Spoken output uses the macOS system voices (every target language, nothing to download), or Kokoro 82M, an open model, for English and Chinese with `SUBTEXT_VOICE=kokoro`. **Voice like the speaker** (menu bar, English only, experimental) reads English in a voice cloned from the person talking, with Kyutai's Pocket TTS (100M, a one-time 190 MB download; weights CC-BY-4.0). The system tap leaves Subtext's own process out, so the voice is never captioned again.
- Hy-MT2 beat NLLB-200 overall in our translation bake-off (chrF 59.19 vs 58.28, 360 FLEURS sentence pairs). NLLB is better into Hindi, so it stays as an option there.

More detail: [demo/live/README.md](demo/live/README.md), [docs/speech-bakeoff.md](docs/speech-bakeoff.md), [docs/translate-bakeoff.md](docs/translate-bakeoff.md).

## Latency

Measured on an M2 MacBook Pro, replaying a 160 s English clip into Spanish. Milliseconds, p50 / p95:

| | p50 | p95 |
| --- | ---: | ---: |
| First words on screen | 524 | 1,132 |
| First translation on screen | 688 | 1,914 |
| Final, after speech ends | 1,265 | 2,073 |

Parakeet for speech, Hy-MT2 on Metal for translation. Turning on the voice adds almost nothing (first words 550 ms p50); the voice itself is ready about 840 ms after a line is translated. The final figure includes the 0.35 s pause that ends a caption. Hindi, Chinese, Japanese and Korean go through Qwen3-ASR and are slower: expect a few seconds to first words.

Measure it yourself:

```sh
target/release/subtext-live --replay talk.wav --source en --report latency.json
```

## Languages

- Translate to: 202 languages. 32 are built in through Hy-MT2 (English, Spanish, French, German, Portuguese, Italian, Hindi, Chinese, Japanese, Korean, Arabic, Russian, Turkish, Vietnamese, Thai, Indonesian and more). Picking any of the other 170 downloads NLLB-200 once (about 620 MB).
- Speech in: Auto-detect covers about 40 languages. Parakeet handles 25 European languages. Qwen3-ASR handles Chinese, Japanese, Korean, Hindi and others. For anything else, pick Spoken language › Other language: Meta's Omnilingual ASR (a one-time 360 MB download) hears 1,600+ languages, without punctuation, and translates into the 32 built-in targets.
- If the speech is already in the target language, it is shown as is.

Known limits:

- Chinese, Japanese and Korean drafts are slower than European ones. Qwen3-ASR re-decodes the whole utterance for each draft.
- In auto-detect mode the spoken language changes only after two lines in a row agree, so one misheard line can't flip a whole video. The first line after a real switch may still be labeled with the old language. Pin the language under Spoken language to skip detection entirely.
- Qwen3-ASR sometimes writes Hindi words in Latin letters (Hinglish); those lines translate less well.
- Spoken output uses the voices installed in macOS. Arabic needs one added under System Settings > Accessibility > Spoken Content.
- Song lyrics are weak. Spoken dialogue is good.

## Privacy

Audio never leaves your machine. The only network calls are model downloads on first run.

Captions are written as JSON lines to `~/.subtext/feed.jsonl` on your disk. Models live in `~/.subtext/models`.

## Roadmap

- Windows, using WASAPI loopback capture.
- Two-way conversation mode.
- Faster Chinese, Japanese and Korean drafts.

## Contributing

Issues and pull requests are welcome. Every change is checked against a small set of golden clips with the evaluation harness in `crates/subtext-bench`:

```sh
cargo run --release -p subtext-bench -- run --manifest bench/golden/manifest.jsonl --backend fake --out results.json --quick
cargo run --release -p subtext-bench -- compare bench/baseline/fake.json results.json
```

`compare` exits non-zero if any headline metric (accuracy, accent gap, latency, flicker, hallucination, translation quality) gets worse than its noise band in `bench/thresholds.json`.

| Path | What |
| --- | --- |
| `crates/subtext-live` | The native engine |
| `crates/subtext-hymt` | Translation helper process |
| `crates/subtext-core` | Stage traits, LocalAgreement stabilizer, pipeline runner |
| `crates/subtext-bench` | Evaluation harness and merge gate |
| `bench/` | Golden clips, dataset fetch scripts, thresholds |
| `docs/contracts.md` | The rules every backend follows |

## License

MIT or Apache-2.0, at your option.
