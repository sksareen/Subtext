//! The six stage traits. These are the contracts every swarm builds against.
//!
//! Frozen as of the Foundations phase. To change one, write a short proposal
//! in `docs/contracts.md` and get it accepted by Spine first.
//!
//! All stages are driven from a single pipeline thread and must not block for
//! long; a backend that needs its own threads (a GPU queue, an OS audio
//! callback) owns them internally.

use crate::error::Result;
use crate::types::{AudioFrame, Caption, Hypothesis, SpeechEvent, StableUpdate, Translation, TranslationRequest};

/// Stage 1: produces mono 16 kHz audio. Backends: Core Audio process taps,
/// ScreenCaptureKit, WASAPI loopback, WAV files (eval), synthetic (tests).
pub trait AudioSource: Send {
    fn name(&self) -> &str;

    /// Returns the next frame, blocking until one is ready. `Ok(None)` means
    /// the stream has ended (a file finished, the user stopped capture).
    /// Frames must be contiguous: each frame's `start` equals the previous
    /// frame's `end()`.
    fn next_frame(&mut self) -> Result<Option<AudioFrame>>;
}

/// Stage 2: decides which audio is speech (voice activity detection).
pub trait SpeechGate: Send {
    fn name(&self) -> &str;

    /// Feeds one frame; returns zero or more events in stream order.
    fn push(&mut self, frame: &AudioFrame) -> Result<Vec<SpeechEvent>>;

    /// Called when the source ends; closes any open utterance.
    fn flush(&mut self) -> Result<Vec<SpeechEvent>>;
}

/// Stage 3: streaming speech to text over one utterance at a time.
///
/// The runner calls `push_audio` with speech, `decode` every decode interval
/// while the utterance is open, `finish` once when it ends, then `reset`.
/// Implementations decide internally how much audio context to re-decode.
pub trait Transcriber: Send {
    fn name(&self) -> &str;

    fn push_audio(&mut self, frame: &AudioFrame) -> Result<()>;

    /// Best guess for the whole utterance so far. `is_final` must be false.
    fn decode(&mut self) -> Result<Hypothesis>;

    /// Final pass for the utterance. `is_final` must be true.
    fn finish(&mut self) -> Result<Hypothesis>;

    /// Drops all utterance state, ready for the next one.
    fn reset(&mut self);
}

/// Stage 4: turns a stream of changing hypotheses into settled words plus a
/// draft tail, so captions do not flicker. See [`crate::stabilizer`].
pub trait Stabilizer: Send {
    fn name(&self) -> &str;
    fn update(&mut self, hyp: &Hypothesis) -> StableUpdate;
    fn reset(&mut self);
}

/// Stage 5: text translation.
pub trait Translator: Send {
    fn name(&self) -> &str;
    fn translate(&mut self, req: &TranslationRequest) -> Result<Translation>;
}

/// Stage 6: shows captions. Backends: the overlay window, stdout, an
/// in-memory recorder for eval.
pub trait CaptionSink: Send {
    fn name(&self) -> &str;
    fn show(&mut self, caption: &Caption) -> Result<()>;
}
