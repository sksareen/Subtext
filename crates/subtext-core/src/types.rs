//! Data that flows between pipeline stages.
//!
//! Every timestamp in this module is *stream time*: seconds of audio since the
//! source started, measured from the samples themselves. Stream time is
//! deterministic, so evaluation runs are reproducible. Wall-clock time only
//! appears in telemetry (see [`crate::telemetry`]).

use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Every stage after capture works on mono f32 audio at this rate.
pub const SAMPLE_RATE: u32 = 16_000;

/// Converts a number of samples at [`SAMPLE_RATE`] to a duration.
pub fn samples_to_duration(samples: usize) -> Duration {
    Duration::from_secs_f64(samples as f64 / SAMPLE_RATE as f64)
}

/// A chunk of mono, 16 kHz, f32 audio in the range [-1.0, 1.0].
#[derive(Debug, Clone, PartialEq)]
pub struct AudioFrame {
    /// Stream time of the first sample.
    pub start: Duration,
    pub samples: Vec<f32>,
}

impl AudioFrame {
    pub fn new(start: Duration, samples: Vec<f32>) -> Self {
        Self { start, samples }
    }

    pub fn duration(&self) -> Duration {
        samples_to_duration(self.samples.len())
    }

    /// Stream time just after the last sample.
    pub fn end(&self) -> Duration {
        self.start + self.duration()
    }

    /// Root mean square level, used by simple gates and by tests.
    pub fn rms(&self) -> f32 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let sum: f32 = self.samples.iter().map(|s| s * s).sum();
        (sum / self.samples.len() as f32).sqrt()
    }
}

/// What the speech gate (VAD) says about the audio it was given.
#[derive(Debug, Clone, PartialEq)]
pub enum SpeechEvent {
    /// Speech started at this stream time.
    Start(Duration),
    /// Audio that belongs to the current utterance. Only sent between
    /// `Start` and `End`.
    Speech(AudioFrame),
    /// Speech ended at this stream time; the utterance is complete.
    End(Duration),
}

/// A BCP-47-ish language code such as "en", "ja" or "pt-BR".
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Lang(pub String);

impl Lang {
    pub fn new(code: impl Into<String>) -> Self {
        Self(code.into())
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for Lang {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// One recognised word with its timing in stream time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Word {
    pub text: String,
    #[serde(with = "duration_secs")]
    pub start: Duration,
    #[serde(with = "duration_secs")]
    pub end: Duration,
    /// 0.0 to 1.0 when the backend reports it.
    pub confidence: Option<f32>,
}

impl Word {
    pub fn new(text: impl Into<String>, start: Duration, end: Duration) -> Self {
        Self {
            text: text.into(),
            start,
            end,
            confidence: None,
        }
    }
}

/// A transcriber's current best guess for the utterance in progress.
///
/// Each hypothesis covers the *whole* current utterance, not a delta. The
/// stabilizer works out which words are settled.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Hypothesis {
    pub words: Vec<Word>,
    /// Detected language, if the backend detects one.
    pub lang: Option<Lang>,
    /// True when the utterance has ended and this is the final pass.
    pub is_final: bool,
}

impl Hypothesis {
    pub fn text(&self) -> String {
        join_words(&self.words)
    }
}

/// Joins words with single spaces.
pub fn join_words(words: &[Word]) -> String {
    words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ")
}

/// What the stabilizer decided after one hypothesis.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StableUpdate {
    /// Words that became final in this update. Once committed, a word never
    /// changes.
    pub newly_committed: Vec<Word>,
    /// Every committed word in the current utterance so far.
    pub committed: Vec<Word>,
    /// The not-yet-settled tail, shown as draft text.
    pub draft: Vec<Word>,
    /// True when the utterance has ended and everything is committed.
    pub utterance_done: bool,
}

/// A request to the translator.
#[derive(Debug, Clone, PartialEq)]
pub struct TranslationRequest {
    pub text: String,
    /// None means "detect it".
    pub source: Option<Lang>,
    pub target: Lang,
    /// Earlier sentences of the same conversation, oldest first, in the
    /// source language. Lets the model keep names and pronouns consistent.
    pub context: Vec<String>,
    /// User glossary: source term to preferred target term.
    pub glossary: Vec<(String, String)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Translation {
    pub text: String,
}

/// What the overlay should show for one utterance (one caption line).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Caption {
    /// Increments once per utterance.
    pub utterance_id: u64,
    pub original_committed: String,
    pub original_draft: String,
    /// The translation of `original_committed`, when one is available.
    pub translation: Option<String>,
    /// True when the utterance has ended and this caption will not change.
    pub is_final: bool,
    /// Stream time this caption state was produced at.
    #[serde(with = "duration_secs")]
    pub stream_time: Duration,
}

/// Serde helper: durations as f64 seconds, which is what eval files use.
pub mod duration_secs {
    use serde::{Deserialize, Deserializer, Serializer};
    use std::time::Duration;

    pub fn serialize<S: Serializer>(d: &Duration, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64(d.as_secs_f64())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Duration, D::Error> {
        let secs = f64::deserialize(d)?;
        if !secs.is_finite() || secs < 0.0 {
            return Err(serde::de::Error::custom(
                "duration must be a finite, non-negative number of seconds",
            ));
        }
        Ok(Duration::from_secs_f64(secs))
    }

    /// Same, for `Option<Duration>`.
    pub mod option {
        use serde::{Deserialize, Deserializer, Serializer};
        use std::time::Duration;

        pub fn serialize<S: Serializer>(d: &Option<Duration>, s: S) -> Result<S::Ok, S::Error> {
            match d {
                Some(d) => s.serialize_some(&d.as_secs_f64()),
                None => s.serialize_none(),
            }
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Duration>, D::Error> {
            match Option::<f64>::deserialize(d)? {
                None => Ok(None),
                Some(secs) if secs.is_finite() && secs >= 0.0 => Ok(Some(Duration::from_secs_f64(secs))),
                Some(_) => Err(serde::de::Error::custom(
                    "duration must be a finite, non-negative number of seconds",
                )),
            }
        }
    }
}
