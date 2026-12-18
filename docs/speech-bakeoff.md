# Speech bake-off (week 1, part 2)

Run 2026-12-17 on the project cloud box: 4 vCPU Intel Xeon @ 2.1 GHz (AVX-512), no GPU, 15 GB RAM.
This is much slower than an Apple M-series laptop, so read speeds as relative, not absolute.
Each model ran alone (one at a time), with 4 threads, Silero VAD gate, same clips.

## Decision (2026-12-18)

Locked in by Vas: ship **Parakeet TDT 0.6B v3** as the default live transcriber and **Qwen3-ASR 0.6B**
alongside it for languages Parakeet v3 does not cover (Chinese, Japanese, Korean at launch). Whisper is
not shipped; no Mac rerun planned.

## Data

| Set | Clips | Audio | Notes |
| --- | --- | --- | --- |
| LibriSpeech test-clean | 60 (seeded from a 300-clip subset) | about 7 min | read audiobook speech, the easy case |
| EdAcc test | 60 (seeded from a 300-clip subset) | about 6 min | conversational English, 18 accents |

`bench/data/<set>/race60.jsonl`, built by shuffling each `manifest.jsonl` with seed 7 and keeping 60.

## Accuracy and compute (one decode per utterance)

`SUBTEXT_DECODE_INTERVAL_MS=3600000`, so each model decodes each utterance once at the end. This isolates
accuracy and raw compute cost from streaming re-decode overhead. RTF is transcribe time over audio time
(below 1 is faster than real time).

| Model | Runtime | LibriSpeech WER | EdAcc WER (all) | EdAcc WER (refs of 5+ words) | RTF LibriSpeech | RTF EdAcc |
| --- | --- | --- | --- | --- | --- | --- |
| Moonshine base (en) | sherpa-onnx, int8 | 2.92% | 37.68% | 27.87% | 0.04 | 0.05 |
| **Parakeet TDT 0.6B v3** | sherpa-onnx, int8 | 3.77% | **26.33%** | **16.67%** | 0.06 | 0.07 |
| Qwen3-ASR 0.6B | sherpa-onnx, int8 | **1.63%** | 30.76% | 21.57% | 0.26 | 0.26 |
| Whisper small | whisper.cpp, f16 | 4.29% | 33.51% | 24.63% | 0.66 | 1.25 |
| Whisper large-v3 turbo | whisper.cpp, q5_0 | 1.89% | 30.05% | 21.30% | 4.11 | 6.15 |

EdAcc caveats: many EdAcc segments are one to three words ("yeah", "hmm"), and some segments contain
crosstalk that is not in the reference, so a handful of clips produce large insertion counts (the
per-accent "worst" figure goes over 200% for every model because of one Mainstream US clip). Per-accent
groups have 1 to 11 clips each, too few to rank accents. The overall EdAcc WER is still a fair
comparison because every model saw the same clips. The 5+ word column drops the shortest backchannels.

## Streaming (re-decode every 0.5 s)

Default pipeline settings: decode every 500 ms of new speech, LocalAgreement stabilizer.
LibriSpeech, first 30 clips of race60. Only the two fast models; the others cannot keep up in real time
on this box.

| Model | WER | Caption latency p50 | p95 | Flicker | RTF |
| --- | --- | --- | --- | --- | --- |
| Moonshine base | 3.69% | 0.92 s | 1.90 s | 28.1% | 0.45 |
| Parakeet TDT 0.6B v3 | 3.25% | 1.09 s | 1.59 s | 25.4% | 0.61 |

Whisper small with streaming re-decode ran at RTF about 20 in the worker's validation (every decode pays a
full 30 s encoder window), and Qwen3-ASR at about 5. Neither is usable as a live captioner on this CPU
without a smarter streaming strategy (incremental encoder, shorter window, or decode-on-pause).

## Reading

- **Parakeet v3 is the best default.** Best accent robustness by a clear margin (26% vs 30%+ on EdAcc),
  near-best LibriSpeech, about 15x faster than real time on a weak CPU, and it keeps up with 0.5 s
  streaming re-decode at 1.6 s p95 caption latency. It also covers 25 European languages.
- **Qwen3-ASR 0.6B is the accuracy pick for clean speech** (best LibriSpeech, 1.63%) and is multilingual
  including Chinese, Japanese and Korean, which Parakeet v3 is not. At RTF 0.26 it fits a "decode on
  pause" mode, or a GPU/Metal path. Worth a second look for CJK launch languages.
- **Moonshine base** is the fastest and fine on clean speech, but weakest on accents. English only. Good
  low-power fallback.
- **Whisper turbo** matches Qwen3 on accuracy but is 4 to 6x slower than real time through whisper.cpp
  on this CPU. Whisper small is beaten on every axis. On a Mac with Metal both will be much faster, so
  rerun there before ruling them out for multilingual coverage.
- The headline claim from the plan (Qwen3-ASR beats Whisper v3 on accents) did not hold at 0.6B on
  EdAcc: 30.8% vs 30.1%, a tie. The plan's figure was for Qwen3-ASR 1.7B.

## Known issues found

- Linking whisper.cpp, llama.cpp (both bundle ggml) and sherpa-onnx (static ONNX Runtime) into one binary
  crashed the sherpa backends (`munmap_chunk(): invalid pointer`). subtext-bench now has cargo features
  `sherpa`, `whisper` and `mt` (all off by default); the race built one binary per family. The app must
  avoid shipping two ggml copies in one process: pick one runtime per process, or run ASR and MT in
  separate processes.
- The whisper backend reloads the model per clip in the bench (`build_stages` per clip). Load time is
  outside the transcribe RTF figures above but adds wall time.
- sherpa-onnx-sys downloads its static library with its own TLS roots, which fails behind a proxy. Set
  `SHERPA_ONNX_ARCHIVE_DIR` to a pre-downloaded copy (crates/subtext-speech/scripts/fetch-models.sh
  fetches it).

## Reproduce

```sh
crates/subtext-speech/scripts/fetch-models.sh bench/models
crates/subtext-whisper/scripts/fetch-models.sh bench/models/whisper
python3 bench/datasets/librispeech_test_clean.py --limit 300
python3 bench/datasets/edacc.py --limit 300
# race60.jsonl: shuffle each manifest.jsonl with Python random.Random(7) and keep 60 lines
export SHERPA_ONNX_ARCHIVE_DIR=$PWD/bench/models/.sherpa-lib ORT_DYLIB_PATH=/path/to/libonnxruntime.so
export SUBTEXT_MODELS=bench/models SUBTEXT_THREADS=4
cargo build --release -p subtext-bench --features sherpa   # or whisper
SUBTEXT_DECODE_INTERVAL_MS=3600000 target/release/subtext-bench run \
  --manifest bench/data/edacc/race60.jsonl --backend parakeet-v3 --out bench/results/parakeet-edacc.json
```

Scorecards for every run are in `bench/baseline/bakeoff-2026-12-17/`.
