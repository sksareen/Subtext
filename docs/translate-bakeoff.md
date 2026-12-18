# Translation bake-off (week 1, part 2)

Run 2026-12-17 on the project cloud box: 4 vCPU Intel Xeon @ 2.1 GHz, no GPU. Each model ran alone,
4 threads, greedy decoding, one sentence at a time (no batching), same 360 sentence pairs.

## Decision (2026-12-18)

Locked in by Vas: **Hy-MT2 1.8B** (Q4_K_M, llama.cpp) is the translator; **NLLB-200 distilled 600M**
is the fallback for targets Hy-MT2 covers poorly or not at all (Hindi today).

## Data

FLEURS test is n-way parallel, so `bench/datasets/fleurs_mt.py` joins the 10 launch languages on the
FLEURS sentence id and writes 18 directions (en to 9 languages and back) x 50 sentences to
`bench/data/fleurs_mt/pairs.jsonl`, shuffled so `--limit` mixes directions. The race used the first 360
pairs (about 20 per direction). Text comes from the per-language `test.tsv` in the Hugging Face repo,
because the datasets-server rows API refuses google/fleurs ("scan size limit exceeded").

Metric: corpus chrF2 (char n-gram 6, beta 2, sacrebleu defaults; unit-tested against sacrebleu 2.6.0).
chrF is character based, so it works for Chinese and Japanese without a word segmenter.

## Results

| Model | Runtime | chrF overall | Latency p50 | p95 | Size on disk |
| --- | --- | --- | --- | --- | --- |
| **Hy-MT2 1.8B** | llama.cpp (llama-cpp-2), Q4_K_M GGUF | **59.19** | **2.21 s** | **4.03 s** | 1.13 GB |
| NLLB-200 distilled 600M | ONNX Runtime, int8 (Xenova export) | 58.28 | 5.43 s | 9.12 s | about 0.9 GB |

Per direction:

| Direction | NLLB | Hy-MT2 | | Direction | NLLB | Hy-MT2 |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| en-de | 63.00 | 60.38 | | de-en | 61.62 | 67.36 |
| en-es | 53.84 | 54.73 | | es-en | 61.93 | 61.45 |
| en-fr | 64.39 | 66.78 | | fr-en | 69.81 | 70.88 |
| en-hi | **56.60** | 47.28 | | hi-en | 62.24 | 61.57 |
| en-it | 57.61 | 58.60 | | it-en | 59.53 | 59.12 |
| en-ja | 20.10 | **34.31** | | ja-en | 54.94 | 54.40 |
| en-ko | 30.29 | **37.65** | | ko-en | 56.51 | 60.43 |
| en-pt | 71.77 | 71.28 | | pt-en | 72.64 | 68.26 |
| en-zh | 23.07 | **36.63** | | zh-en | 45.12 | 52.24 |

About 20 sentences per direction, so single-direction gaps under about 3 points are noise.

## Reading

- **Hy-MT2 1.8B wins** overall and is the default. Its edge is concentrated where it matters for a
  live translator: English into Chinese, Japanese and Korean (+7 to +14 chrF), and Chinese and Korean
  into English. It is also 2.5x faster here, though see the NLLB note below.
- **NLLB is better into Hindi** (+9 chrF) and slightly better into German and Portuguese. Keep it as a
  fallback for low-resource targets Hy-MT2's 33 languages do not cover (NLLB covers 200).
- NLLB's latency is partly our implementation: the decoder copies the whole KV cache into a new tensor
  every step (`kv.data.clone()` in crates/subtext-translate/src/nllb.rs). Reusing ORT output buffers
  should close much of the gap. Hy-MT2 is not tuned either (no prompt caching between sentences).
- Neither model is fast enough for word-by-word captions on this CPU. 2 to 4 s per sentence fits
  "translate on commit" (when the stabilizer settles a clause), which is the pipeline's default mode.

## Reproduce

```sh
crates/subtext-translate/scripts/fetch-models.sh bench/models/translate
python3 bench/datasets/fleurs_mt.py --out-dir bench/data/fleurs_mt
export SUBTEXT_TRANSLATE_MODELS=bench/models/translate ORT_DYLIB_PATH=/path/to/libonnxruntime.so SUBTEXT_THREADS=4
cargo build --release -p subtext-bench --features mt
target/release/subtext-bench translate --pairs bench/data/fleurs_mt/pairs.jsonl --backend hymt2 --limit 360 --out bench/results/mt-hymt2.json
```

Scorecards: `bench/baseline/bakeoff-2026-12-17/mt-*.json`.
