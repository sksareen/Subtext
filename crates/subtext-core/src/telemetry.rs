//! Timing telemetry. Every pipeline run produces a [`RunReport`] that Bench
//! scores: what was shown, when, and how long each stage took.
//!
//! Latency is reported in *simulated real time*: a caption produced by the
//! decode at stream time `t` appears at `t` plus the compute time that decode
//! and its translation took. That equals what a user would see live, as long
//! as the machine keeps up (real-time factor below 1), and it makes offline
//! eval runs on files give the same numbers as live capture.

use crate::types::{duration_secs, Caption};
use serde::{Deserialize, Serialize};
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Capture,
    Gate,
    Transcribe,
    Stabilize,
    Translate,
    Show,
}

/// One timed call into a stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageCall {
    pub stage: Stage,
    /// Stream time when the call was made.
    #[serde(with = "duration_secs")]
    pub stream_time: Duration,
    /// Wall-clock compute time of the call.
    #[serde(with = "duration_secs")]
    pub compute: Duration,
}

/// When one committed word reached the screen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WordTiming {
    pub utterance_id: u64,
    pub text: String,
    /// When the speaker finished saying the word (stream time, from the
    /// transcriber's word timing).
    #[serde(with = "duration_secs")]
    pub spoken_end: Duration,
    /// When the word appeared as committed original text (simulated real time).
    #[serde(with = "duration_secs")]
    pub shown_original: Duration,
    /// When a translation including the word appeared, if one did.
    #[serde(with = "duration_secs::option", default, skip_serializing_if = "Option::is_none")]
    pub shown_translation: Option<Duration>,
}

impl WordTiming {
    /// Speech end to committed original on screen.
    pub fn original_latency(&self) -> Duration {
        self.shown_original.saturating_sub(self.spoken_end)
    }

    /// Speech end to translation on screen.
    pub fn translation_latency(&self) -> Option<Duration> {
        self.shown_translation.map(|t| t.saturating_sub(self.spoken_end))
    }
}

/// Everything a pipeline run produced. Bench consumes this as JSON.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RunReport {
    /// Backend name per stage, for the scoreboard.
    pub backends: Vec<(Stage, String)>,
    /// Total stream time processed.
    #[serde(with = "duration_secs")]
    pub audio_duration: Duration,
    /// Total wall-clock time of the run.
    #[serde(with = "duration_secs")]
    pub wall_time: Duration,
    /// Every caption state sent to the sink, in order. Used for flicker and
    /// hallucination metrics.
    pub captions: Vec<Caption>,
    /// Final text per utterance (original), in order.
    pub transcript: Vec<String>,
    /// Final translation per utterance, in order, when translation ran.
    pub translations: Vec<String>,
    pub words: Vec<WordTiming>,
    pub calls: Vec<StageCall>,
}

impl RunReport {
    /// Wall time divided by audio time. Below 1.0 means faster than real time.
    pub fn real_time_factor(&self) -> f64 {
        if self.audio_duration.is_zero() {
            return 0.0;
        }
        self.wall_time.as_secs_f64() / self.audio_duration.as_secs_f64()
    }

    /// Final transcript of the whole run as one string.
    pub fn full_transcript(&self) -> String {
        self.transcript
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Final translation of the whole run as one string.
    pub fn full_translation(&self) -> String {
        self.translations
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Total compute spent in one stage.
    pub fn stage_compute(&self, stage: Stage) -> Duration {
        self.calls.iter().filter(|c| c.stage == stage).map(|c| c.compute).sum()
    }
}
