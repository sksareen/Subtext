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
