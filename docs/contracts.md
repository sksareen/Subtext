# Stage contracts

The six stage traits in `crates/subtext-core/src/stages.rs` are frozen. Every swarm builds against them.

```text
AudioSource -> SpeechGate -> Transcriber -> Stabilizer -> Translator -> CaptionSink
  capture        VAD          speech to text   LocalAgreement   MT          overlay
```

Rules that hold for every backend:

- Audio between stages is mono f32 at 16 kHz (`SAMPLE_RATE`). Capture backends resample.
- All timestamps are stream time (seconds of audio since the source started), never wall time.
  Wall time only appears in telemetry, so offline eval and live capture give the same numbers.
- A `Hypothesis` always covers the whole current utterance, not a delta.
- Committed words never change. Only the draft tail may change.
- Stages run on one pipeline thread. A backend that needs its own threads owns them.

## Changing a contract

Write a short proposal below (what, why, which swarms it affects) and get Spine to accept it
before changing any trait or shared type. Proposals:

_None yet._
