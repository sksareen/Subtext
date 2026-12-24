# Scorecard: Subtext vs the alternatives

December 2026. Our numbers are measured (methods linked below). Competitor numbers are what the vendors
publish; "not published" means we could not find a figure, not that it is bad.

## The short version

Subtext is the only tool here that translates **any audio on a desktop**, **fully on-device**, **free with
no time caps**, **open source**, with **published latency and accuracy**. It is best or tied for best in 10 of 12 rows. It is behind on voices that sound like the original speaker and
on platforms (Mac only).

## Scorecard

✅ best in row · ➖ partial · ❌ no

| Measure | **Subtext** | Gemini Live Translate | Pixel Live Translate | Apple Live Translation | Windows 11 Live Captions | Chrome Live Translate |
| --- | --- | --- | --- | --- | --- | --- |
| Any app's audio on a desktop | ✅ any Mac app, or one app | ❌ Translate app, Meet, API | ❌ phone calls, chats | ❌ Phone, FaceTime, Messages, AirPods | ✅ any app (translation on Copilot+ PCs only) | ➖ Chrome tabs only |
| Runs on-device, works offline | ✅ | ❌ cloud | ➖ 10 languages offline, to/from English | ✅ | ✅ | ❌ captions local, translation in the cloud |
| First words on screen | ✅ **524 ms** p50, 1,132 ms p95 | "under 2 s" | not published | not published | not published | not published |
| Speech accuracy, published | ✅ 3.8% WER clean, 26.3% on 18 accents (EdAcc) | charts only, no numbers | not published | not published | not published | not published |
| Translation quality, published | ✅ chrF 59.2 on 360 FLEURS pairs | charts only | not published | not published | not published | not published |
| Translates into | ✅ **202 languages**: 32 built in, 170 more after a one-time 620 MB download | 70+ | 49 (10 offline) | 11 | ➖ English (Chinese on Snapdragon) | 100+ |
| Hears | ✅ **1,600+**: about 40 auto-detected, 1,600+ when you pick "Other language" (one-time 360 MB download) | 70+ | 49 | 11 | 44 | Live Caption languages |
| Spoken translation | ➖ yes; English can sound like the speaker (experimental), other languages macOS voices | ✅ yes, in the speaker's own voice | ➖ yes on calls | ➖ yes, via AirPods | ❌ | ❌ |
| Two-way conversation | ✅ conversation mode (your mic, spoken for them) | ➖ one direction per session | ✅ | ✅ | ❌ | ❌ |
| Price and limits | ✅ free, no caps | Meet: paid plans, 90 min a meeting on Pro; API sessions end at 60 min | free on Pixel 9+ | free on iPhone 15 Pro+ and recent AirPods | free on Copilot+ PCs | free |
| Open source | ✅ MIT or Apache-2.0 | ❌ | ❌ | ❌ | ❌ | ❌ |
| Platforms | ➖ macOS 14.4+, Apple silicon; Windows builds and passes tests in CI, untested on hardware | ✅ Android, iOS, web, Meet | Pixel only | Apple only | Windows only | ✅ every desktop |

Open-source tools that caption system audio (LiveCaptions-Translator, WhisperLive, Buzz) are close cousins:
LiveCaptions-Translator rides on Windows Live Captions and sends text to a translation service of your
choice, WhisperLive and Buzz focus on microphone and file input. None of them publishes latency.

## How we measured

- **Latency**: `subtext-live --replay talk.wav` on an M2 MacBook Pro, 160 s of English read speech
  (LibriSpeech) into Spanish, Parakeet TDT 0.6B v3 for speech, Hy-MT2 1.8B on Metal for translation.
  First translation 688 ms p50 / 1,914 p95, final caption 1,265 / 2,073 ms after speech ends. Run it yourself:
  `target/release/subtext-live --replay talk.wav --source en --report latency.json`.
- **Speech accuracy**: [speech bake-off](speech-bakeoff.md). 60 clips each of LibriSpeech test-clean and
  EdAcc (conversational English, 18 accents). Whisper large-v3 turbo, run the same way, scored 30.1% on EdAcc.
- **Translation quality**: [translation bake-off](translate-bakeoff.md). Corpus chrF2 on 360 FLEURS sentence
  pairs across 12 directions.
- Hindi, Chinese, Japanese and Korean go through Qwen3-ASR 0.6B and are slower than European languages:
  expect a couple of seconds to first words on an M2.

## Where we are behind, and the plan

- **Languages heard (closed, with caveats).** Auto-detect covers about 40 (Parakeet's 25 European languages
  plus Qwen3-ASR's Asian and Middle Eastern ones). Picking "Other language" switches to Meta's Omnilingual ASR
  (300M, CTC, int8), which hears 1,600+ languages. On four FLEURS Swahili sentences, replayed in real time on a
  4-core cloud CPU, first words came 513 ms p50 after speech started, final 950 ms after it ended. Its
  transcripts have no punctuation or capitals, it does not detect the language, and it translates into Hy-MT2's
  32 languages (into the other 170 it shows the original).
- **Voice.** Gemini speaks in a voice that sounds like the speaker. Ours does that for English, opt-in and
  experimental: "Voice like the speaker" clones each caption's own audio with Kyutai's Pocket TTS (100M, a
  one-time 190 MB download). Measured with a WeSpeaker ResNet34 speaker model (cosine similarity to the person
  speaking, 8 s references, 1.0 = identical): an English speaker 0.55 vs 0.39 for a fixed voice; nine Hindi,
  Swahili and French speakers 0.12 on average vs 0.01 for a fixed voice, closer in 8 of 9. Two clips of the
  same person usually score above 0.6, so across languages the clone is only a hint of the speaker. On a 4-core
  cloud CPU it synthesizes at 0.6 to 1.1x real time; not yet measured on a Mac. Other target languages use the
  macOS voices.
- **Platforms.** Windows (WASAPI loopback capture, SAPI voices) builds and passes the test suite in CI, but has not run on real hardware and has no release yet; Linux is not started.

## Sources

- Gemini Live Translate: [Google blog, Dec 2026](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-live-gemini-4-live-translate/), [Live API docs](https://ai.google.dev/gemini-api/docs/live-api/live-translate)
- Pixel: [TechRadar on offline Live Translate](https://techradar.com/phones/google-pixel-phones/googles-new-offline-live-translate-tool-looks-like-my-new-vacation-essential-but-it-only-works-on-these-pixels-models)
- Apple: [9to5Mac, iOS 26.1 languages](https://9to5mac.com/2025/09/22/ios-26-1-beta-adds-new-languages-for-airpods-live-translation-and-apple-intelligence/), [MacRumors, iOS 26.2](https://www.macrumors.com/2025/11/04/ios-26-2-expands-live-translation-on-airpods-to-eu/)
- Windows: [Microsoft Support, Live Captions translation](https://support.microsoft.com/windows/b52da59c-14b8-4031-aeeb-f6a47e6055df), [ASUS FAQ](https://www.asus.com/au/support/faq/1053499/)
- Chrome: [Chrome Help, Live Caption and Live Translate](https://support.google.com/chrome/answer/10538231)
- Open source: [LiveCaptions-Translator](https://github.com/SakiRinn/LiveCaptions-Translator), [WhisperLive](https://github.com/collabora/WhisperLive), [Buzz](https://github.com/chidiwilliams/buzz)
