//! Fake backends: no ML, fully deterministic. They exist so the pipeline, the
//! stabilizer and the Bench harness can be tested and demoed without models.
//!
//! * [`SyntheticSource`] renders a script of silence and "spoken" words
//!   (tones) and knows the true word timings.
//! * [`WavSource`] reads any WAV file as 16 kHz mono frames.
//! * [`EnergyGate`] is an RMS threshold voice gate with a hangover.
//! * [`ScriptedTranscriber`] "hears" words from a known script.
//! * [`DictionaryTranslator`] translates word by word.
//! * [`MemorySink`] and [`StdoutSink`] receive captions.

mod demo;
mod frames;
mod gate;
mod sinks;
mod synthetic;
mod transcriber;
mod translator;
mod wav;

pub use demo::{demo_stages, demo_stages_with_sink};
pub use gate::EnergyGate;
pub use sinks::{MemorySink, StdoutSink};
pub use synthetic::{Segment, SyntheticSource, TONE_AMPLITUDE, TONE_HZ, WORD_GAP};
pub use transcriber::ScriptedTranscriber;
pub use translator::DictionaryTranslator;
pub use wav::{write_wav, write_wav_f32, WavSource};
