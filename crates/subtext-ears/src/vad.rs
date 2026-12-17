//! Streaming voice activity detection: a model-agnostic state machine
//! ([`VadGate`]) plus the Silero model behind it ([`SileroGate`]).

use std::collections::VecDeque;
use std::time::Duration;
use subtext_core::{AudioFrame, Error, Result, SpeechEvent, SpeechGate, SAMPLE_RATE};

/// Samples per model window at 16 kHz (32 ms).
pub const WINDOW: usize = 512;

/// A per-window speech probability source. Silero implements it; tests script it.
pub trait VadModel: Send {
    /// Probability (0..1) that `window` (exactly [`WINDOW`] samples) is speech.
    fn probability(&mut self, window: &[f32]) -> Result<f32>;
    /// Clears recurrent state.
    fn reset(&mut self);
}

#[derive(Debug, Clone)]
pub struct GateConfig {
    /// Probability at or above which a window counts as speech.
    pub threshold: f32,
    /// Probability below which a window counts as silence (hysteresis).
    pub neg_threshold: f32,
    /// Speech shorter than this is ignored (no events at all).
    pub min_speech: Duration,
    /// Continuous silence that closes an utterance (hangover).
    pub min_silence: Duration,
    /// Audio kept before the detected start so the first word is not clipped.
    pub speech_pad: Duration,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            neg_threshold: 0.35,
            min_speech: Duration::from_millis(250),
            min_silence: Duration::from_millis(300),
            speech_pad: Duration::from_millis(100),
        }
    }
}

fn samples_of(d: Duration) -> usize {
    (d.as_secs_f64() * SAMPLE_RATE as f64).round() as usize
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum State {
    Idle,
    /// Speech seen at window index `since` (in samples) but not yet long enough.
    Pending {
        since: usize,
    },
    /// Utterance open; `silence_from` is the sample where the current quiet run began.
    Open {
        silence_from: Option<usize>,
    },
}

/// Silero-style state machine over a [`VadModel`].
///
/// Events: `Start` is emitted once speech has lasted `min_speech`, backdated by
/// `speech_pad`; the pre-roll audio follows as `Speech`. `End` is emitted at the
/// end of the window in which `min_silence` of quiet completed (so the speech
/// pad after the last word is covered by the hangover), or at the end of the
/// stream on `flush`.
pub struct VadGate<M: VadModel> {
    name: &'static str,
    model: M,
    cfg: GateConfig,
    /// Stream time of sample 0.
    base: Option<Duration>,
    /// Samples received but not yet a full window.
    carry: Vec<f32>,
    /// Total samples consumed into complete windows.
    consumed: usize,
    /// Recent windows (start sample, samples) kept for pre-roll.
    recent: VecDeque<(usize, Vec<f32>)>,
    state: State,
}

impl<M: VadModel> VadGate<M> {
    pub fn with_model(name: &'static str, model: M, cfg: GateConfig) -> Self {
        Self {
            name,
            model,
            cfg,
            base: None,
            carry: Vec::new(),
            consumed: 0,
            recent: VecDeque::new(),
            state: State::Idle,
        }
    }

    fn time(&self, sample: usize) -> Duration {
        self.base.unwrap_or_default() + Duration::from_secs_f64(sample as f64 / SAMPLE_RATE as f64)
    }

    fn frame(&self, start: usize, samples: Vec<f32>) -> SpeechEvent {
        SpeechEvent::Speech(AudioFrame::new(self.time(start), samples))
    }

    fn process_window(&mut self, window: Vec<f32>, out: &mut Vec<SpeechEvent>) -> Result<()> {
        let start = self.consumed;
        let end = start + WINDOW;
        self.consumed = end;
        let p = self.model.probability(&window)?;
        let speech = p >= self.cfg.threshold;
        let quiet = p < self.cfg.neg_threshold;
        let pad = samples_of(self.cfg.speech_pad);
        let keep = pad + samples_of(self.cfg.min_speech) + 2 * WINDOW;

        match self.state {
            State::Open { silence_from } => {
                out.push(self.frame(start, window));
                let silence_from = if speech {
                    None
                } else if quiet {
                    silence_from.or(Some(start))
                } else {
                    silence_from
                };
                if matches!(silence_from, Some(s) if end - s >= samples_of(self.cfg.min_silence)) {
                    out.push(SpeechEvent::End(self.time(end)));
                    self.state = State::Idle;
                    self.recent.clear();
                } else {
                    self.state = State::Open { silence_from };
                }
                return Ok(());
            }
            State::Idle => {
                self.recent.push_back((start, window));
                if speech {
                    self.state = State::Pending { since: start };
                }
            }
            State::Pending { since } => {
                self.recent.push_back((start, window));
                if quiet {
                    self.state = State::Idle;
                } else if end - since >= samples_of(self.cfg.min_speech) {
                    // Commit: backdate by the pad, replay buffered windows.
                    let from = since.saturating_sub(pad);
                    let mut first = true;
                    while let Some((s, w)) = self.recent.pop_front() {
                        if s + WINDOW <= from {
                            continue;
                        }
                        if first {
                            out.push(SpeechEvent::Start(self.time(s)));
                            first = false;
                        }
                        out.push(self.frame(s, w));
                    }
                    self.state = State::Open { silence_from: None };
                    return Ok(());
                }
            }
        }
        while self.recent.len() > 1 && self.recent.iter().map(|_| WINDOW).sum::<usize>() > keep {
            self.recent.pop_front();
        }
        Ok(())
    }
}

impl<M: VadModel> SpeechGate for VadGate<M> {
    fn name(&self) -> &str {
        self.name
    }

    fn push(&mut self, frame: &AudioFrame) -> Result<Vec<SpeechEvent>> {
        if self.base.is_none() {
            self.base = Some(frame.start);
        }
        self.carry.extend_from_slice(&frame.samples);
        let mut out = Vec::new();
        let mut pos = 0;
        while self.carry.len() - pos >= WINDOW {
            let w = self.carry[pos..pos + WINDOW].to_vec();
            pos += WINDOW;
            self.process_window(w, &mut out)?;
        }
        self.carry.drain(..pos);
        Ok(out)
    }

    fn flush(&mut self) -> Result<Vec<SpeechEvent>> {
        let mut out = Vec::new();
        if matches!(self.state, State::Open { .. }) {
            if !self.carry.is_empty() {
                let rest = std::mem::take(&mut self.carry);
                let n = rest.len();
                out.push(self.frame(self.consumed, rest));
                self.consumed += n;
            }
            out.push(SpeechEvent::End(self.time(self.consumed)));
        }
        self.carry.clear();
        self.recent.clear();
        self.state = State::Idle;
        self.model.reset();
        Ok(out)
    }
}

// ---------------------------------------------------------------- Silero

const SILERO_ONNX: &[u8] = include_bytes!("../models/silero_vad.onnx");
/// The v5+ model wants the last 64 samples of the previous window prepended.
const CONTEXT: usize = 64;

#[cfg(all(feature = "ort-dynamic", target_os = "windows"))]
const ORT_DEFAULT_LIB: &str = "onnxruntime.dll";
#[cfg(all(feature = "ort-dynamic", target_os = "macos"))]
const ORT_DEFAULT_LIB: &str = "libonnxruntime.dylib";
#[cfg(all(feature = "ort-dynamic", not(any(target_os = "windows", target_os = "macos"))))]
const ORT_DEFAULT_LIB: &str = "libonnxruntime.so";

/// Silero VAD v5/v6 through ONNX Runtime.
///
/// Inputs: `input` f32 [1, 64+512], `state` f32 [2, 1, 128], `sr` i64 scalar.
/// Outputs: `output` f32 [1, 1], `stateN` f32 [2, 1, 128].
pub struct SileroModel {
    session: ort::session::Session,
    state: Vec<f32>,
    context: Vec<f32>,
}

fn ort_err(e: impl std::fmt::Display) -> Error {
    Error::backend(
        "gate",
        "silero",
        format!("{e} (is ONNX Runtime available? set ORT_DYLIB_PATH to libonnxruntime, see crates/subtext-ears/scripts/fetch-ort.sh)"),
    )
}

impl SileroModel {
    pub fn new() -> Result<Self> {
        // ort deadlocks its own OnceLock when the dylib is missing (its error path needs the
        // library), so probe the file first and only then hand it to ort.
        #[cfg(feature = "ort-dynamic")]
        {
            let path = std::env::var("ORT_DYLIB_PATH")
                .ok()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| ORT_DEFAULT_LIB.to_string());
            // SAFETY: loading ONNX Runtime runs its initialisers; we load the same library ort will.
            let lib = unsafe { libloading::Library::new(&path) }
                .map_err(|e| ort_err(format!("cannot load ONNX Runtime from `{path}`: {e}")))?;
            // SAFETY: only checks that the symbol exists.
            unsafe { lib.get::<unsafe extern "C" fn()>(b"OrtGetApiBase") }
                .map_err(|e| ort_err(format!("`{path}` is not ONNX Runtime: {e}")))?;
            drop(lib);
            ort::init_from(&path).map_err(ort_err)?;
        }
        let build = || -> std::result::Result<ort::session::Session, Box<dyn std::error::Error>> {
            let mut b = ort::session::Session::builder()?;
            b = b.with_intra_threads(1)?;
            b = b.with_inter_threads(1)?;
            Ok(b.commit_from_memory(SILERO_ONNX)?)
        };
        let session = build().map_err(ort_err)?;
        Ok(Self {
            session,
            state: vec![0.0; 2 * 128],
            context: vec![0.0; CONTEXT],
        })
    }
}

impl VadModel for SileroModel {
    fn probability(&mut self, window: &[f32]) -> Result<f32> {
        use ort::value::Tensor;
        debug_assert_eq!(window.len(), WINDOW);
        let mut input = Vec::with_capacity(CONTEXT + WINDOW);
        input.extend_from_slice(&self.context);
        input.extend_from_slice(window);
        self.context.copy_from_slice(&window[WINDOW - CONTEXT..]);

        let input_t = Tensor::from_array(([1usize, CONTEXT + WINDOW], input)).map_err(ort_err)?;
        let state_t = Tensor::from_array(([2usize, 1, 128], self.state.clone())).map_err(ort_err)?;
        let sr_t = Tensor::from_array(((), vec![SAMPLE_RATE as i64])).map_err(ort_err)?;
        let outputs = self
            .session
            .run(ort::inputs!["input" => input_t, "state" => state_t, "sr" => sr_t])
            .map_err(ort_err)?;
        let (_, prob) = outputs["output"].try_extract_tensor::<f32>().map_err(ort_err)?;
        let p = prob.first().copied().unwrap_or(0.0);
        let (_, new_state) = outputs["stateN"].try_extract_tensor::<f32>().map_err(ort_err)?;
        self.state.copy_from_slice(new_state);
        Ok(p)
    }

    fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
    }
}

/// The production speech gate.
pub type SileroGate = VadGate<SileroModel>;

impl SileroGate {
    pub fn new() -> Result<Self> {
        Self::with_config(GateConfig::default())
    }

    pub fn with_config(cfg: GateConfig) -> Result<Self> {
        Ok(VadGate::with_model("silero", SileroModel::new()?, cfg))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scripted probabilities, one per window.
    struct Script(VecDeque<f32>);
    impl VadModel for Script {
        fn probability(&mut self, _w: &[f32]) -> Result<f32> {
            Ok(self.0.pop_front().unwrap_or(0.0))
        }
        fn reset(&mut self) {}
    }

    /// Runs `probs` through the gate; window i holds the constant (i+1)/1000
    /// so tests can tell which audio came out.
    fn run(cfg: GateConfig, probs: &[f32], flush: bool) -> Vec<SpeechEvent> {
        let mut g = VadGate::with_model("script", Script(probs.iter().copied().collect()), cfg);
        let mut out = Vec::new();
        for i in 0..probs.len() {
            let f = AudioFrame::new(
                Duration::from_secs_f64((i * WINDOW) as f64 / 16000.0),
                vec![(i + 1) as f32 / 1000.0; WINDOW],
            );
            out.extend(g.push(&f).unwrap());
        }
        if flush {
            out.extend(g.flush().unwrap());
        }
        out
    }

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }
    fn starts(ev: &[SpeechEvent]) -> Vec<Duration> {
        ev.iter()
            .filter_map(|e| if let SpeechEvent::Start(t) = e { Some(*t) } else { None })
            .collect()
    }
    fn ends(ev: &[SpeechEvent]) -> Vec<Duration> {
        ev.iter()
            .filter_map(|e| if let SpeechEvent::End(t) = e { Some(*t) } else { None })
            .collect()
    }

    // window = 32 ms; min_speech 250 -> 8 windows; min_silence 300 -> 10 windows (9.4 rounds up)
    #[test]
    fn silence_emits_nothing() {
        assert!(run(GateConfig::default(), &[0.0; 50], true).is_empty());
    }

    #[test]
    fn short_blip_is_ignored() {
        let mut p = vec![0.0; 5];
        p.extend([0.9; 5]); // 160 ms < 250 ms
        p.extend([0.0; 30]);
        assert!(run(GateConfig::default(), &p, true).is_empty());
    }

    #[test]
    fn utterance_start_padded_and_end_after_hangover() {
        let mut p = vec![0.0; 10]; // 320 ms
        p.extend([0.9; 20]); // speech 320..960 ms
        p.extend([0.0; 20]);
        let ev = run(GateConfig::default(), &p, false);
        // backdated by the 100 ms pad, aligned down to a 32 ms window
        let st = starts(&ev)[0];
        assert!(st <= ms(220) && st >= ms(220 - 32), "{st:?}");
        assert_eq!(ends(&ev).len(), 1);
        // End is at least min_silence after the last speech window (ends at 960 ms)
        assert!(ends(&ev)[0] >= ms(960 + 300));
        assert!(ends(&ev)[0] <= ms(960 + 300 + 32));
        // Start precedes first Speech, End is last.
        assert!(matches!(ev[0], SpeechEvent::Start(_)));
        assert!(matches!(ev.last().unwrap(), SpeechEvent::End(_)));
    }

    #[test]
    fn pre_roll_contains_audio_before_detection() {
        let mut p = vec![0.0; 10];
        p.extend([0.9; 20]);
        p.extend([0.0; 20]);
        let ev = run(GateConfig::default(), &p, false);
        let first = ev
            .iter()
            .find_map(|e| if let SpeechEvent::Speech(f) = e { Some(f) } else { None })
            .unwrap();
        // Speech begins at window 10 (value .011); pre-roll reaches back to window 6 (.007).
        assert!((first.samples[0] - 0.007).abs() < 1e-6, "{}", first.samples[0]);
        // Speech frames are contiguous.
        let mut next = first.end();
        for e in &ev {
            if let SpeechEvent::Speech(f) = e {
                if f.start != first.start {
                    assert_eq!(f.start, next);
                }
                next = f.end();
            }
        }
    }

    #[test]
    fn short_gap_does_not_split() {
        let mut p = vec![0.9; 12];
        p.extend([0.0; 5]); // 160 ms < 300 ms
        p.extend([0.9; 12]);
        p.extend([0.0; 20]);
        let ev = run(GateConfig::default(), &p, false);
        assert_eq!(starts(&ev).len(), 1);
        assert_eq!(ends(&ev).len(), 1);
    }

    #[test]
    fn long_gap_splits_into_two() {
        let mut p = vec![0.9; 12];
        p.extend([0.0; 15]);
        p.extend([0.9; 12]);
        p.extend([0.0; 15]);
        let ev = run(GateConfig::default(), &p, false);
        assert_eq!(starts(&ev).len(), 2);
        assert_eq!(ends(&ev).len(), 2);
    }

    #[test]
    fn hysteresis_between_thresholds_keeps_utterance_open() {
        let mut p = vec![0.9; 12];
        p.extend([0.4; 30]); // above neg_threshold: neither speech nor silence
        let ev = run(GateConfig::default(), &p, false);
        assert!(ends(&ev).is_empty());
        // ...and a mid-utterance dip above neg_threshold doesn't start pending from idle
        assert!(run(GateConfig::default(), &[0.4; 30], true).is_empty());
    }

    #[test]
    fn start_at_stream_start_is_clamped_to_zero() {
        let ev = run(GateConfig::default(), &[0.9; 12], true);
        assert_eq!(starts(&ev), vec![Duration::ZERO]);
    }

    #[test]
    fn flush_closes_open_utterance_with_partial_window() {
        let mut g = VadGate::with_model("s", Script(vec![0.9; 12].into()), GateConfig::default());
        let mut ev = Vec::new();
        ev.extend(
            g.push(&AudioFrame::new(Duration::ZERO, vec![0.1; WINDOW * 12 + 100]))
                .unwrap(),
        );
        ev.extend(g.flush().unwrap());
        let SpeechEvent::End(t) = ev.last().unwrap() else {
            panic!()
        };
        assert_eq!(*t, Duration::from_secs_f64((WINDOW * 12 + 100) as f64 / 16000.0));
        assert!(g.flush().unwrap().is_empty());
    }

    #[test]
    fn arbitrary_frame_sizes_give_same_events() {
        let mut p = vec![0.0; 6];
        p.extend([0.9; 15]);
        p.extend([0.0; 15]);
        let a = run(GateConfig::default(), &p, true);
        let mut g = VadGate::with_model("s", Script(p.iter().copied().collect()), GateConfig::default());
        let mut b = Vec::new();
        let mut pos = 0usize;
        let total = p.len() * WINDOW;
        while pos < total {
            let n = 333.min(total - pos);
            let samples: Vec<f32> = (pos..pos + n).map(|i| ((i / WINDOW) + 1) as f32 / 1000.0).collect();
            b.extend(
                g.push(&AudioFrame::new(Duration::from_secs_f64(pos as f64 / 16000.0), samples))
                    .unwrap(),
            );
            pos += n;
        }
        b.extend(g.flush().unwrap());
        assert_eq!(starts(&a), starts(&b));
        assert_eq!(ends(&a), ends(&b));
    }
}
