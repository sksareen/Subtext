# subtext-bench

The evaluation harness. Every pull request is judged by its scorecard.

## Run

```sh
# one line for agents
cargo run -q -p subtext-bench -- run --manifest bench/golden/manifest.jsonl --backend fake --quick
# full run with a scorecard file and markdown on stdout
cargo run -q -p subtext-bench -- run --manifest M.jsonl --backend fake --out results.json [--limit N]
# markdown from a saved scorecard
cargo run -q -p subtext-bench -- render results.json
# merge gate: exit 1 on any regression
cargo run -q -p subtext-bench -- compare bench/baseline/fake.json results.json
# regenerate the synthetic golden clips
cargo run -q -p subtext-bench -- make-golden --out bench/golden
```

Quick line: `quick-eval wer=0.00% wer_accent_worst=0.00% lat_p95=1.22s flicker=48.8% halluc_per_h=0.0 rtf=0.00`

Manifest: JSONL, one clip per line: `id, audio` (relative to the manifest), `text` (reference), `lang, set`, and optionally `accent, target_lang, translation_ref, speech` (`[[start_s, end_s], ...]`; `[]` means no speech at all).

Backends are chosen in `runner::build_stages`; `fake` needs no models (WAV + energy gate + scripted transcriber that knows the reference text). Add an arm there for real backends.

## Metrics

Percent unless noted. Scoring text goes through `normalize` (lowercase, punctuation stripped, apostrophes inside words kept).

- `wer`, `cer`: Levenshtein errors (substitutions + deletions + insertions) over reference units, pooled over the whole corpus. zh, ja, ko, th clips count as characters (`cer`), all others as words (`wer`).
- `wer_accent_worst`, `accent_worst_over_median` (and `wer_lang_worst`, `lang_worst_over_median`): error rate of the worst group, and worst over the median group. See the `groups` section of the scorecard.
- `lat_p50/p95/max` (seconds): speech end to committed text on screen, per committed word. `tr_lat_*`: same for the translation.
- `flicker`: share of draft words that differ from the final word at the same position.
- `halluc_count`, `halluc_per_h`: committed words that end outside every `speech` segment (0.5 s tolerance), per hour of non-speech audio. Only clips with a `speech` field.
- `rtf`, `rtf_<stage>`: wall or stage compute time over audio time.
- `chrf`: chrF (character 6-grams, beta 2, 0 to 100) against `translation_ref`. COMET is not computed here; an external script can add a `comet` metric to the scorecard and a band for it in `bench/thresholds.json`.

## The gate

`compare BASE NEW` reads `bench/thresholds.json` (override with `--thresholds`). Each gated metric has a noise band, absolute (`abs`) or relative to the base value (`rel`); the metric regresses when it gets worse by more than the band (`higher_is_better` flips the direction, used for chrF). Ungated metrics, such as `rtf`, are informational. A gated metric that disappears from the new scorecard is a regression. Exit code 1 on any regression. After an intentional change, regenerate `bench/baseline/fake.json` and commit it with the change.

## Translation eval (text only)

```sh
python3 bench/datasets/fleurs_mt.py --out-dir /home/user/subtext/bench/data/fleurs_mt   # pairs.jsonl
subtext-bench translate --pairs bench/data/fleurs_mt/pairs.jsonl --backend hymt2|nllb [--limit N] [--out FILE]
```

Prints chrF per direction and overall plus per-sentence latency. `--out` saves a normal scorecard (`metrics.chrf`, `chrf_<src>-<tgt>`, `tr_lat_p50/p95/max/mean`), so `compare BASE NEW` gates `chrf` unchanged; hypotheses go to `FILE.hyp.jsonl`. Env: `SUBTEXT_THREADS` (default 4), `SUBTEXT_TRANSLATE_MODELS`, `ORT_DYLIB_PATH` (nllb). Use a `--release` build for timing.
