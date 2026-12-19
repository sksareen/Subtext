//! Whisper speech-to-text for Subtext, via whisper.cpp (`whisper-rs`).
//!
//! [`WhisperTranscriber`] buffers one utterance. `decode` re-decodes the whole
//! buffer, but only when at least [`REDECODE_INTERVAL_SAMPLES`] of new audio
//! arrived since the last decode; otherwise it returns the previous hypothesis.
//! `finish` always decodes everything.
//!
//! Decoding settings: greedy sampling (best_of 1), no temperature fallback,
//! no cross-segment context, blank and non-speech tokens suppressed, language
//! fixed from the clip (auto-detect when `None`), never translate. Word timings
//! come from whisper.cpp token timestamps. Setting `SUBTEXT_WHISPER_AUDIO_CTX=1` shrinks the
//! encoder window to the buffered audio (about 4x faster, but noticeably worse WER and flicker).

use std::time::Duration;
use subtext_core::{AudioFrame, Error, Hypothesis, Lang, Result, Transcriber, Word, SAMPLE_RATE};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState};

/// New audio needed (0.5 s at 16 kHz) before `decode` runs the model again.
pub const REDECODE_INTERVAL_SAMPLES: usize = SAMPLE_RATE as usize / 2;
/// whisper.cpp rejects input under 1 s; shorter buffers are zero padded.
const MIN_SAMPLES: usize = SAMPLE_RATE as usize + 1600;

pub struct WhisperTranscriber {
    name: String,
    // Declared before `ctx`; the state holds a reference-counted handle to the context.
    state: WhisperState,
    _ctx: WhisperContext,
    threads: i32,
    lang: Option<Lang>,
    fast_ctx: bool,
    buf: Vec<f32>,
    decoded_at: usize,
    last: Hypothesis,
}

fn err(name: &str, e: impl std::fmt::Display) -> Error {
    Error::backend("transcriber", name, e.to_string())
}

impl WhisperTranscriber {
    /// Loads a ggml model file. `lang` is the clip language (None = auto-detect).
    pub fn new(
        name: impl Into<String>,
        model_path: impl AsRef<std::path::Path>,
        threads: usize,
        lang: Option<Lang>,
    ) -> Result<Self> {
        let name = name.into();
        let path = model_path.as_ref();
        if !path.exists() {
            return Err(Error::Config(format!(
                "whisper model not found: {} (run crates/subtext-whisper/scripts/fetch-models.sh)",
                path.display()
            )));
        }
        let mut cp = WhisperContextParameters::default();
        cp.use_gpu(false);
        let ctx = WhisperContext::new_with_params(path, cp).map_err(|e| err(&name, e))?;
        let state = ctx.create_state().map_err(|e| err(&name, e))?;
        Ok(Self {
            name,
            state,
            _ctx: ctx,
            threads: threads.max(1) as i32,
            lang,
            fast_ctx: std::env::var("SUBTEXT_WHISPER_AUDIO_CTX").is_ok_and(|v| v == "1"),
            buf: Vec::new(),
            decoded_at: 0,
            last: Hypothesis::default(),
        })
    }

    fn run(&mut self, is_final: bool) -> Result<Hypothesis> {
        let mut audio = self.buf.clone();
        if audio.len() < MIN_SAMPLES {
            audio.resize(MIN_SAMPLES, 0.0);
        }
        let mut p = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        p.set_n_threads(self.threads);
        p.set_translate(false);
        p.set_language(self.lang.as_ref().map(|l| l.as_str()).or(Some("auto")));
        p.set_no_context(true);
        p.set_temperature_inc(0.0);
        p.set_suppress_blank(true);
        p.set_suppress_nst(true);
        p.set_no_speech_thold(0.6);
        p.set_token_timestamps(true);
        if self.fast_ctx {
            // Shrink the encoder window to the audio actually present (50 frames/s) plus slack
            // instead of always encoding a padded 30 s window: the main latency lever.
            let frames = (audio.len() / 320 + 64).div_ceil(64) * 64;
            p.set_audio_ctx(frames.min(1500) as i32);
        }
        p.set_print_progress(false);
        p.set_print_realtime(false);
        p.set_print_special(false);
        p.set_print_timestamps(false);
        self.state.full(p, &audio).map_err(|e| err(&self.name, e))?;

        let eot = self._ctx.token_eot();
        let mut words: Vec<Word> = Vec::new();
        for seg in self.state.as_iter() {
            for i in 0..seg.n_tokens() {
                let Some(tok) = seg.get_token(i) else { continue };
                let data = tok.token_data();
                if data.id >= eot {
                    continue; // special / timestamp token
                }
                let Ok(piece) = tok.to_str_lossy() else { continue };
                let start = Duration::from_millis(data.t0.max(0) as u64 * 10);
                let end = Duration::from_millis(data.t1.max(data.t0).max(0) as u64 * 10);
                let new_word = piece.starts_with(' ') || words.is_empty();
                let text = piece.trim();
                if text.is_empty() {
                    continue;
                }
                if new_word {
                    let mut w = Word::new(text, start, end);
                    w.confidence = Some(data.p);
                    words.push(w);
                } else if let Some(w) = words.last_mut() {
                    w.text.push_str(text);
                    w.end = end.max(w.end);
                    w.confidence = w.confidence.map(|c| c.min(data.p));
                }
            }
        }
        // Drop padding-induced timings beyond the real audio.
        let real = Duration::from_secs_f64(self.buf.len() as f64 / SAMPLE_RATE as f64);
        for w in &mut words {
            w.end = w.end.min(real.max(w.start));
        }
        self.decoded_at = self.buf.len();
        self.last = Hypothesis {
            words,
            lang: self.lang.clone(),
            is_final,
        };
        Ok(self.last.clone())
    }
}

impl Transcriber for WhisperTranscriber {
    fn name(&self) -> &str {
        &self.name
    }

    fn push_audio(&mut self, frame: &AudioFrame) -> Result<()> {
        self.buf.extend_from_slice(&frame.samples);
        Ok(())
    }

    fn decode(&mut self) -> Result<Hypothesis> {
        if self.buf.len() < self.decoded_at + REDECODE_INTERVAL_SAMPLES {
            let mut h = self.last.clone();
            h.is_final = false;
            return Ok(h);
        }
        self.run(false)
    }

    fn finish(&mut self) -> Result<Hypothesis> {
        if self.buf.is_empty() {
            return Ok(Hypothesis {
                words: Vec::new(),
                lang: self.lang.clone(),
                is_final: true,
            });
        }
        self.run(true)
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.decoded_at = 0;
        self.last = Hypothesis::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_model_is_a_config_error() {
        let e = WhisperTranscriber::new("w", "/nonexistent/ggml.bin", 1, None)
            .err()
            .unwrap();
        assert!(e.to_string().contains("not found"), "{e}");
    }

    /// Needs ggml-small.bin: `SUBTEXT_MODELS=... cargo test -p subtext-whisper -- --ignored`
    #[test]
    #[ignore]
    fn small_model_decodes_silence_without_panicking() {
        let dir = std::env::var("SUBTEXT_MODELS").unwrap_or_else(|_| "bench/models".into());
        let mut t =
            WhisperTranscriber::new("w", format!("{dir}/whisper/ggml-small.bin"), 2, Some(Lang::new("en"))).unwrap();
        let frame = AudioFrame::new(Duration::ZERO, vec![0.0; 16_000]);
        t.push_audio(&frame).unwrap();
        assert!(!t.decode().unwrap().is_final);
        t.push_audio(&frame).unwrap();
        assert!(t.finish().unwrap().is_final);
        t.reset();
    }
}
