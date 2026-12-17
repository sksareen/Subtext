//! Speech-to-text backends for Subtext, built on the `sherpa-onnx` offline recognizer.
//!
//! [`SherpaTranscriber`] implements [`Transcriber`] for Moonshine (English), NVIDIA Parakeet
//! TDT v3 (NeMo transducer, 25 European languages, auto-detected) and Qwen3-ASR. All three are
//! offline models: the transcriber buffers the utterance and re-decodes the whole buffer when at
//! least [`MIN_NEW_AUDIO`] of new audio has arrived, so interim hypotheses cost a full pass.
//!
//! None of these configs takes a source-language hint, so the clip language is not passed in.
//!
//! sherpa-onnx links its own ONNX Runtime statically (the crate's default `static` feature).
//! `subtext-ears` loads a separate runtime with `ort` `load-dynamic` through `dlopen`; the static
//! copy is not exported from the executable, so the two coexist in one process.

use std::path::{Path, PathBuf};
use std::time::Duration;

use sherpa_onnx::{OfflineRecognizer, OfflineRecognizerConfig, OfflineRecognizerResult};
use subtext_core::{samples_to_duration, AudioFrame, Error, Hypothesis, Result, Transcriber, Word, SAMPLE_RATE};

/// New audio needed before `decode` re-runs the model.
pub const MIN_NEW_AUDIO: Duration = Duration::from_millis(500);

/// Shortest buffer worth sending to a model (0.1 s).
const MIN_DECODE_SAMPLES: usize = SAMPLE_RATE as usize / 10;

/// Which model family a [`SherpaTranscriber`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Model {
    /// `sherpa-onnx-moonshine-base-en-int8` (Moonshine v1: preprocess, encode, two decoders).
    MoonshineBase,
    /// `sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8`.
    ParakeetV3,
    /// `sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25`.
    Qwen3Asr06B,
}

impl Model {
    pub fn backend_name(self) -> &'static str {
        match self {
            Model::MoonshineBase => "moonshine-base",
            Model::ParakeetV3 => "parakeet-v3",
            Model::Qwen3Asr06B => "qwen3-asr-0.6b",
        }
    }

    /// Directory name under the models directory (see `scripts/fetch-models.sh`).
    pub fn dir_name(self) -> &'static str {
        match self {
            Model::MoonshineBase => "sherpa-onnx-moonshine-base-en-int8",
            Model::ParakeetV3 => "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
            Model::Qwen3Asr06B => "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
        }
    }

    pub fn from_backend_name(name: &str) -> Option<Self> {
        [Model::MoonshineBase, Model::ParakeetV3, Model::Qwen3Asr06B]
            .into_iter()
            .find(|m| m.backend_name() == name)
    }
}

pub struct SherpaTranscriber {
    name: &'static str,
    recognizer: OfflineRecognizer,
    /// Stream time of the first buffered sample.
    start: Option<Duration>,
    buffer: Vec<f32>,
    /// Buffer length at the last decode.
    decoded_len: usize,
    last: Hypothesis,
}

impl SherpaTranscriber {
    /// Loads `model` from `<models_dir>/<model.dir_name()>` with `threads` ONNX threads.
    pub fn new(model: Model, models_dir: &Path, threads: usize) -> Result<Self> {
        let dir = models_dir.join(model.dir_name());
        let config = recognizer_config(model, &dir, threads)?;
        let recognizer = OfflineRecognizer::create(&config).ok_or_else(|| {
            Error::Config(format!(
                "sherpa-onnx could not load {} from {} (run crates/subtext-speech/scripts/fetch-models.sh)",
                model.backend_name(),
                dir.display()
            ))
        })?;
        Ok(Self {
            name: model.backend_name(),
            recognizer,
            start: None,
            buffer: Vec::new(),
            decoded_len: 0,
            last: Hypothesis::default(),
        })
    }

    fn run(&mut self, is_final: bool) -> Result<Hypothesis> {
        self.decoded_len = self.buffer.len();
        let start = self.start.unwrap_or_default();
        let mut hyp = if self.buffer.len() < MIN_DECODE_SAMPLES {
            Hypothesis::default()
        } else {
            let stream = self.recognizer.create_stream();
            stream.accept_waveform(SAMPLE_RATE as i32, &self.buffer);
            self.recognizer.decode(&stream);
            let result = stream
                .get_result()
                .ok_or_else(|| Error::Config(format!("{}: no recognition result", self.name)))?;
            let span = (start, start + samples_to_duration(self.buffer.len()));
            Hypothesis {
                words: words_from_result(&result, span),
                lang: None,
                is_final: false,
            }
        };
        hyp.is_final = is_final;
        self.last = hyp.clone();
        Ok(hyp)
    }
}

impl Transcriber for SherpaTranscriber {
    fn name(&self) -> &str {
        self.name
    }

    fn push_audio(&mut self, frame: &AudioFrame) -> Result<()> {
        self.start.get_or_insert(frame.start);
        self.buffer.extend_from_slice(&frame.samples);
        Ok(())
    }

    fn decode(&mut self) -> Result<Hypothesis> {
        let new = self.buffer.len().saturating_sub(self.decoded_len);
        if samples_to_duration(new) < MIN_NEW_AUDIO {
            let mut hyp = self.last.clone();
            hyp.is_final = false;
            return Ok(hyp);
        }
        self.run(false)
    }

    fn finish(&mut self) -> Result<Hypothesis> {
        self.run(true)
    }

    fn reset(&mut self) {
        self.start = None;
        self.buffer.clear();
        self.decoded_len = 0;
        self.last = Hypothesis::default();
    }
}

fn path_str(p: PathBuf) -> Result<Option<String>> {
    if !p.is_file() {
        return Err(Error::Config(format!(
            "missing model file {} (run crates/subtext-speech/scripts/fetch-models.sh)",
            p.display()
        )));
    }
    Ok(Some(p.to_string_lossy().into_owned()))
}

fn recognizer_config(model: Model, dir: &Path, threads: usize) -> Result<OfflineRecognizerConfig> {
    let mut config = OfflineRecognizerConfig::default();
    let m = &mut config.model_config;
    m.num_threads = threads.max(1) as i32;
    m.provider = Some("cpu".into());
    match model {
        Model::MoonshineBase => {
            m.moonshine.preprocessor = path_str(dir.join("preprocess.onnx"))?;
            m.moonshine.encoder = path_str(dir.join("encode.int8.onnx"))?;
            m.moonshine.uncached_decoder = path_str(dir.join("uncached_decode.int8.onnx"))?;
            m.moonshine.cached_decoder = path_str(dir.join("cached_decode.int8.onnx"))?;
            m.tokens = path_str(dir.join("tokens.txt"))?;
        }
        Model::ParakeetV3 => {
            m.transducer.encoder = path_str(dir.join("encoder.int8.onnx"))?;
            m.transducer.decoder = path_str(dir.join("decoder.int8.onnx"))?;
            m.transducer.joiner = path_str(dir.join("joiner.int8.onnx"))?;
            m.tokens = path_str(dir.join("tokens.txt"))?;
            m.model_type = Some("nemo_transducer".into());
        }
        Model::Qwen3Asr06B => {
            m.qwen3_asr.conv_frontend = path_str(dir.join("conv_frontend.onnx"))?;
            m.qwen3_asr.encoder = path_str(dir.join("encoder.int8.onnx"))?;
            m.qwen3_asr.decoder = path_str(dir.join("decoder.int8.onnx"))?;
            let tok = dir.join("tokenizer");
            m.qwen3_asr.tokenizer = Some(tok.to_string_lossy().into_owned());
        }
    }
    Ok(config)
}

/// Builds words from a recognizer result. Uses token timestamps when the model reports one per
/// token and the token grouping agrees with the text; otherwise spreads words evenly over `span`.
pub fn words_from_result(result: &OfflineRecognizerResult, span: (Duration, Duration)) -> Vec<Word> {
    let texts: Vec<&str> = result.text.split_whitespace().collect();
    if texts.is_empty() {
        return Vec::new();
    }
    if let Some(words) = words_from_tokens(result, &texts, span) {
        return words;
    }
    spread_words(&texts, span)
}

/// Evenly spaced words over `span`.
pub fn spread_words(texts: &[&str], span: (Duration, Duration)) -> Vec<Word> {
    let n = texts.len() as u32;
    let total = span.1.saturating_sub(span.0);
    texts
        .iter()
        .enumerate()
        .map(|(i, t)| Word::new(*t, span.0 + total * i as u32 / n, span.0 + total * (i as u32 + 1) / n))
        .collect()
}

fn words_from_tokens(
    result: &OfflineRecognizerResult,
    texts: &[&str],
    span: (Duration, Duration),
) -> Option<Vec<Word>> {
    let ts = result.timestamps.as_ref()?;
    if ts.len() != result.tokens.len() || ts.is_empty() {
        return None;
    }
    // A token starting with a sentencepiece marker or a space begins a new word.
    let mut groups: Vec<(String, f32)> = Vec::new();
    for (tok, &t) in result.tokens.iter().zip(ts) {
        let starts_word = tok.starts_with('\u{2581}') || tok.starts_with(' ');
        let piece = tok.trim_start_matches(['\u{2581}', ' ']);
        match groups.last_mut() {
            Some((text, _)) if !starts_word => text.push_str(piece),
            _ if piece.is_empty() => {}
            _ => groups.push((piece.to_string(), t)),
        }
    }
    if groups.len() != texts.len() {
        return None;
    }
    let at = |secs: f32| (span.0 + Duration::from_secs_f32(secs.max(0.0))).min(span.1);
    let mut words = Vec::with_capacity(texts.len());
    for (i, ((_, t), text)) in groups.iter().zip(texts).enumerate() {
        let start = at(*t);
        let end = groups.get(i + 1).map(|(_, n)| at(*n)).unwrap_or(span.1).max(start);
        words.push(Word::new(*text, start, end));
    }
    Some(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    fn result(text: &str, tokens: &[&str], ts: Option<Vec<f32>>) -> OfflineRecognizerResult {
        serde_json::from_value(serde_json::json!({
            "text": text, "tokens": tokens, "timestamps": ts, "durations": null,
            "lang": "", "lang_probs": [],
        }))
        .unwrap()
    }

    #[test]
    fn spreads_evenly_without_timestamps() {
        let r = result("hello big world", &[], None);
        let w = words_from_result(&r, (ms(1000), ms(4000)));
        assert_eq!(w.len(), 3);
        assert_eq!((w[0].start, w[0].end), (ms(1000), ms(2000)));
        assert_eq!(w[2].end, ms(4000));
    }

    #[test]
    fn groups_tokens_into_words_with_timestamps() {
        let r = result(
            "hello world",
            &["\u{2581}hel", "lo", "\u{2581}world"],
            Some(vec![0.1, 0.3, 0.8]),
        );
        let w = words_from_result(&r, (ms(1000), ms(2000)));
        assert_eq!(w.len(), 2);
        assert_eq!(w[0].text, "hello");
        assert!(w[0].start.abs_diff(ms(1100)) < ms(2));
        assert!(w[0].end.abs_diff(ms(1800)) < ms(2));
        assert_eq!(w[1].end, ms(2000));
    }

    #[test]
    fn mismatched_tokens_fall_back_to_even_spread() {
        let r = result("a b c", &["\u{2581}a"], Some(vec![0.1]));
        assert_eq!(words_from_result(&r, (ms(0), ms(300))).len(), 3);
    }

    #[test]
    fn empty_text_gives_no_words() {
        assert!(words_from_result(&result("  ", &[], None), (ms(0), ms(10))).is_empty());
    }

    #[test]
    fn backend_names_round_trip() {
        for m in [Model::MoonshineBase, Model::ParakeetV3, Model::Qwen3Asr06B] {
            assert_eq!(Model::from_backend_name(m.backend_name()), Some(m));
        }
        assert_eq!(Model::from_backend_name("fake"), None);
    }

    #[test]
    fn missing_model_dir_is_a_config_error() {
        let err = SherpaTranscriber::new(Model::MoonshineBase, Path::new("/nonexistent"), 1)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("fetch-models.sh"), "{err}");
    }

    /// Needs models: run `crates/subtext-speech/scripts/fetch-models.sh`, then
    /// `SUBTEXT_MODELS=... cargo test -p subtext-speech -- --ignored`.
    #[test]
    #[ignore = "needs sherpa-onnx models in $SUBTEXT_MODELS (default bench/models); see scripts/fetch-models.sh"]
    fn decodes_silence_without_crashing_on_every_model() {
        let dir = std::env::var("SUBTEXT_MODELS").unwrap_or_else(|_| "../../bench/models".into());
        for m in [Model::MoonshineBase, Model::ParakeetV3, Model::Qwen3Asr06B] {
            let mut t = SherpaTranscriber::new(m, Path::new(&dir), 2).expect("load model");
            t.push_audio(&AudioFrame::new(Duration::ZERO, vec![0.0; 16_000]))
                .unwrap();
            let d = t.decode().unwrap();
            assert!(!d.is_final);
            assert!(t.finish().unwrap().is_final);
            t.reset();
        }
    }
}
