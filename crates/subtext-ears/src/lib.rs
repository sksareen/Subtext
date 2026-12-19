//! Subtext "ears": speech gating (Silero VAD) and OS audio capture.
//!
//! * [`SileroGate`] is a [`subtext_core::SpeechGate`] backed by the Silero VAD ONNX model.
//! * [`CaptureSource`] is a [`subtext_core::AudioSource`] that records system or
//!   per-app audio (Core Audio process tap on macOS, WASAPI loopback on Windows),
//!   resampled to 16 kHz mono.

pub mod capture;
pub mod resample;
pub mod ring;
pub mod vad;

pub use capture::{list_sources, CaptureSource, SourceInfo, Target};
pub use vad::{GateConfig, SileroGate, SileroModel, VadGate, VadModel};
