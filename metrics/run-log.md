# Build run log

Tracks agent tokens and time per phase, so we have real numbers on what a swarm build costs.

How numbers are collected: worker agents report their token count, tool calls and duration
when they finish (from the agent runtime). The orchestrating session's own tokens are not
visible to it, so they are listed as "not measured" until we have a usage export.

## Phase 1: Foundations (Spine + Bench)

Started 2026-12-16 21:19:57 UTC, local build green at 21:33 UTC (about 13 minutes wall time).

| Swarm / role | Model | Work | Tokens | Tool calls | Wall time |
| --- | --- | --- | --- | --- | --- |
| Spine architect (orchestrator) | Opus 5.5 | Stage traits, types, LocalAgreement stabilizer, pipeline runner, telemetry, integration, docs | not measured | about 25 | whole phase |
| Bench worker | Sonnet 5.5 | subtext-fakes and subtext-bench crates, golden clips, baseline | 150,593 | 21 | 7 min 27 s |
| Datasets and CI worker | Haiku 5.5 | 5 dataset fetch scripts, licence table, CI workflow | 104,607 | 20 | 2 min 44 s |
| **Workers total** | | | **255,200** | **41** | |

Output: 3 crates, 60 tests passing, clippy clean, merge gate verified (fails on a 5-point WER
regression, passes on a clean rerun).

Gate 1 baseline (fake backend, golden clips):
`quick-eval wer=0.00% wer_accent_worst=0.00% lat_p95=1.22s flicker=48.8% halluc_per_h=0.0 rtf=0.00`
(Flicker is high on purpose: the fake transcriber misspells each newest word once to exercise the stabilizer.)

## Phase 2a: Bake-offs, Ears and Overlay (week 1, part 1)

Started 2026-12-16 23:51 UTC, merged and green locally 00:10 UTC (about 19 minutes wall time).
Speech and Translate need model downloads, which this sandbox blocks; they move to a new thread
on the subtext cloud environment.

| Swarm / role | Model | Work | Tokens | Tool calls | Wall time |
| --- | --- | --- | --- | --- | --- |
| Orchestrator | Opus 5.5 | Briefs, merges, CI fixes, environment setup | not measured | about 15 | whole phase |
| Ears worker | Sonnet 5.5 | Silero VAD gate (ort), resampler, ring buffer, macOS process tap, Windows WASAPI loopback, ears-probe | 178,124 | 56 | 14 min 32 s |
| Overlay worker | Sonnet 5.5 | Overlay view-model, Tauri 2 app (renderer A), winit + softbuffer renderer B, bake-off doc | 119,766 | 19 | 8 min 50 s |
| **Workers total** | | | **297,890** | **75** | |

Running total, workers only: 553,090 tokens across 4 worker runs.

Output: 101 tests passing on Linux, clippy clean. macOS and Windows capture and the macOS overlay
code type-check but have not run on real hardware yet (checklists in src/capture/macos.rs,
src/capture/windows.rs and docs/overlay-bakeoff.md).

## Phase 2b: Speech and Translate bake-offs (week 1, part 2)

Started 2026-12-17 00:10 UTC on the Subtext cloud environment, results and PR at about 05:45 UTC
(about 5 h 35 min wall time). About 1 h of that was lost to a session restart before the workers
started, and about 2 h 50 min was the race itself: models run one at a time on a 4-vCPU box so speed
numbers are comparable. Agents were idle during the race, so it cost almost no tokens.

| Swarm / role | Model | Work | Tokens | Tool calls | Wall time |
| --- | --- | --- | --- | --- | --- |
| Orchestrator | Opus 5.5 | Network setup (4 Hugging Face hosts), datasets, briefs, merges, native-lib clash fix, race runs, write-ups | not measured | about 75 | whole phase |
| Speech worker (sherpa-onnx) | Sonnet 5.5 | subtext-speech: Moonshine, Parakeet TDT v3, Qwen3-ASR 0.6B backends | 111,721 | 26 | 25 min 16 s |
| Speech worker (whisper.cpp) | Sonnet 5.5 | subtext-whisper: Whisper small and large-v3 turbo backends | 101,994 | 24 | 71 min 30 s |
| Translate worker | Sonnet 5.5 | subtext-translate: Hy-MT2 1.8B (llama.cpp) and NLLB-200 (ORT), FLEURS text pairs, `subtext-bench translate` with chrF | 156,575 | 46 | 28 min 34 s |
| **Workers total** | | | **370,290** | **96** | |

Running total, workers only: 923,380 tokens across 7 worker runs.

Machine time for the race: speech accuracy pass 1 h 52 min (Whisper turbo alone took 1 h 18 min),
streaming pass 6 min, translation 50 min.

Results: docs/speech-bakeoff.md and docs/translate-bakeoff.md. Picks: Parakeet TDT v3 for speech
(EdAcc WER 26.3% vs 30%+ for the rest, 15x faster than real time), Qwen3-ASR 0.6B as the clean-speech and
CJK candidate; Hy-MT2 1.8B for translation (chrF 59.2 vs 58.3, much stronger into zh/ja/ko).

## Phase 3: Native engine (subtext-live, Rust port of live.py v0.2)

2026-12-18 01:46 to 02:35 UTC (about 50 minutes wall time). No worker agents: one Opus 5.5 thread did
the port, the replay comparison and the thread-count sweep, to keep tokens down.

Latency on the 4 vCPU cloud box, same 160 s replay, spoken language pinned (p50 / p95):

| | Python v0.2 | Rust v0.3 |
| --- | --- | --- |
| First words | 723 / 1,519 ms | 1,089 / 2,702 ms (732 / 1,727 ms with 2 speech threads) |
| First translation | 1,222 / 3,792 ms | 4,486 / 7,626 ms |
| Translation alone | 853 ms | 1,447 ms |

The translation gap is CTranslate2's backend on Intel (MKL in the Python wheel, ruy in the Rust build).
Both use Apple Accelerate on a Mac; the Mac run decides whether `run.sh` keeps the native engine as default.

Mac (M2 MacBook Pro) run, 2026-12-18 07:2x UTC, before the fix below (p50 / p95 ms): Rust first words 1,169 / 2,952,
first translation 1,479 / 3,325; Python 508 / 2,596 and 1,118 / 3,188. Translation alone: Rust 998, Python 1,089.
Cause of the first-words gap: the draft back-off (2x the smoothed decode cost) also delayed the *first* draft of
each caption. Fix: no back-off until a caption's first words are on screen (both engines). Cloud Rust first
words after the fix: 580 to 627 / 1,055 to 1,070 ms (two runs).
