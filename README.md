# Subtext (working name)

Live translated captions for any app on your computer: calls, videos, streams, games.
Fully on-device. Nothing leaves your machine.

**Status:** Foundations. The stage contracts, pipeline runner and evaluation harness exist;
real capture, speech and translation backends come next. Not usable yet.

## Layout

| Path | What |
| --- | --- |
| `crates/subtext-core` | Stage traits, shared types, LocalAgreement stabilizer, pipeline runner, telemetry |
| `crates/subtext-fakes` | Fake backends for tests and demos (synthetic audio, energy gate, scripted transcriber) |
| `crates/subtext-bench` | The evaluation harness and merge gate |
| `bench/golden` | Small synthetic clips every change is checked against |
| `bench/datasets` | Scripts that fetch the public test sets (LibriSpeech, EdAcc, L2-ARCTIC, FLEURS, CoVoST 2) |
| `docs/contracts.md` | The rules every backend follows |

## The merge gate

```sh
cargo run --release -p subtext-bench -- run --manifest bench/golden/manifest.jsonl --backend fake --out results.json --quick
cargo run --release -p subtext-bench -- compare bench/baseline/fake.json results.json
```

`compare` exits non-zero if any headline metric (accuracy, accent gap, latency, flicker,
hallucination, translation quality) gets worse than its noise band in `bench/thresholds.json`.

## License

MIT or Apache-2.0, at your option.
