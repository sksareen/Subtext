//! Subtext Bench: the evaluation harness every pull request is judged by.
//!
//! * [`manifest`]: clip lists (JSONL).
//! * [`normalize`]: text normalisation rules for scoring.
//! * [`metrics`]: WER/CER, latency, flicker, hallucination, chrF.
//! * [`scorecard`]: per-run JSON, the quick line, markdown.
//! * [`compare`]: the regression gate against `bench/thresholds.json`.
//! * [`runner`]: backend registry and clip runner.
//! * [`translate`]: text-only translation eval (chrF per direction, latency).
//! * [`golden`]: synthetic golden clips.
//! * [`cli`]: the `subtext-bench` command line.

pub mod cli;
pub mod compare;
pub mod golden;
pub mod manifest;
pub mod metrics;
pub mod normalize;
pub mod runner;
pub mod scorecard;
pub mod translate;
