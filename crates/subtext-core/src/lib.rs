//! Subtext core: the contracts between pipeline stages.
//!
//! ```text
//! AudioSource -> SpeechGate -> Transcriber -> Stabilizer -> Translator -> CaptionSink
//!   capture        VAD          speech to text   LocalAgreement   MT          overlay
//! ```
//!
//! Backends live in their own crates and implement the traits in [`stages`].
//! [`pipeline::Pipeline`] wires them together and returns a
//! [`telemetry::RunReport`], which the Bench harness scores.

pub mod error;
pub mod pipeline;
pub mod stabilizer;
pub mod stages;
pub mod telemetry;
pub mod types;

pub use error::{Error, Result};
pub use pipeline::{Pipeline, PipelineConfig, Stages, TranslateMode};
pub use stabilizer::LocalAgreement;
pub use stages::{AudioSource, CaptionSink, SpeechGate, Stabilizer, Transcriber, Translator};
pub use telemetry::{RunReport, Stage, StageCall, WordTiming};
pub use types::*;
