//! Model loading: Silero VAD, Parakeet, Whisper and Whisper language ID (all on sherpa-onnx),
//! and NLLB-200 on CTranslate2.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{anyhow, bail, Context, Result};
use ct2rs::{Config, TranslationOptions, Translator};
use sherpa_onnx::{
    OfflineRecognizer, OfflineRecognizerConfig, SileroVadModelConfig, SpokenLanguageIdentification,
    SpokenLanguageIdentificationConfig, SpokenLanguageIdentificationWhisperConfig, VadModelConfig,
    VoiceActivityDetector,
};

use crate::text::{clean, sentences};
use crate::SR;

fn path_str(p: &Path) -> Result<Option<String>> {
    if !p.exists() {
        bail!("missing {} (run demo/live/setup.sh)", p.display());
    }
    Ok(Some(p.to_string_lossy().into_owned()))
}

/// Finds `<dir>/<prefix>-<suffix>` for sherpa-onnx Whisper exports (`tiny-encoder.int8.onnx`, ...).
fn find_with_suffix(dir: &Path, suffix: &str) -> Result<PathBuf> {
    let entries = std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))?;
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.ends_with(suffix) {
            return Ok(e.path());
        }
    }
    bail!("no *{suffix} in {}", dir.display())
}

pub fn vad(models: &Path, min_silence_s: f32, max_utt_s: f32) -> Result<VoiceActivityDetector> {
    let config = VadModelConfig {
        silero_vad: SileroVadModelConfig {
            model: path_str(&models.join("silero_vad.onnx"))?,
            threshold: 0.5,
            min_silence_duration: min_silence_s,
            min_speech_duration: 0.2,
            window_size: 512,
            max_speech_duration: max_utt_s,
        },
        sample_rate: SR as i32,
        num_threads: 1,
        provider: Some("cpu".into()),
        ..Default::default()
    };
    VoiceActivityDetector::create(&config, 60.0).ok_or_else(|| anyhow!("could not load Silero VAD"))
}

/// A word and the time (seconds from the start of the decoded window) it starts at.
pub type TimedWord = (String, f32);

pub struct Parakeet(OfflineRecognizer);

impl Parakeet {
    pub fn load(models: &Path, threads: usize) -> Result<Self> {
        let dir = models.join("sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8");
        let mut config = OfflineRecognizerConfig::default();
        let m = &mut config.model_config;
        m.transducer.encoder = path_str(&dir.join("encoder.int8.onnx"))?;
        m.transducer.decoder = path_str(&dir.join("decoder.int8.onnx"))?;
        m.transducer.joiner = path_str(&dir.join("joiner.int8.onnx"))?;
        m.tokens = path_str(&dir.join("tokens.txt"))?;
        m.model_type = Some("nemo_transducer".into());
        m.num_threads = threads as i32;
        m.provider = Some("cpu".into());
        OfflineRecognizer::create(&config)
            .map(Self)
            .ok_or_else(|| anyhow!("could not load Parakeet"))
    }

    /// Words with their start times. Tokens that begin with a space start a new word.
    pub fn words(&self, samples: &[f32]) -> Vec<TimedWord> {
        if samples.len() < SR / 10 {
            return Vec::new();
        }
        let s = self.0.create_stream();
        s.accept_waveform(SR as i32, samples);
        self.0.decode(&s);
        let Some(r) = s.get_result() else { return Vec::new() };
        let ts = r.timestamps.unwrap_or_default();
        let mut words: Vec<TimedWord> = Vec::new();
        for (i, tok) in r.tokens.iter().enumerate() {
            let t = ts.get(i).copied().unwrap_or(0.0);
            match words.last_mut() {
                Some(last) if !tok.starts_with(' ') => last.0.push_str(tok),
                _ => words.push((tok.trim().to_string(), t)),
            }
        }
        words.retain(|w| !w.0.is_empty());
        words
    }
}

/// Whisper for the languages Parakeet does not speak. Language is detected per clip.
pub struct Whisper(OfflineRecognizer);

impl Whisper {
    pub fn load(dir: &Path, threads: usize) -> Result<Self> {
        let mut config = OfflineRecognizerConfig::default();
        let m = &mut config.model_config;
        m.whisper.encoder = path_str(&find_with_suffix(dir, "encoder.int8.onnx")?)?;
        m.whisper.decoder = path_str(&find_with_suffix(dir, "decoder.int8.onnx")?)?;
        m.whisper.task = Some("transcribe".into());
        m.whisper.tail_paddings = -1;
        m.tokens = path_str(&find_with_suffix(dir, "tokens.txt")?)?;
        m.num_threads = threads as i32;
        m.provider = Some("cpu".into());
        OfflineRecognizer::create(&config)
            .map(Self)
            .ok_or_else(|| anyhow!("could not load Whisper from {}", dir.display()))
    }

    /// Cleaned text and the language Whisper reports (empty if it does not say).
    pub fn transcribe(&self, samples: &[f32]) -> (String, String) {
        if samples.len() < SR / 10 {
            return (String::new(), String::new());
        }
        let s = self.0.create_stream();
        s.accept_waveform(SR as i32, samples);
        self.0.decode(&s);
        match s.get_result() {
            Some(r) => (
                clean(&r.text),
                r.lang.trim_matches(|c| c == '<' || c == '>' || c == '|').to_string(),
            ),
            None => (String::new(), String::new()),
        }
    }
}

/// Whisper's language-identification head on its own: one encoder pass and one decoder step.
pub struct LangId(SpokenLanguageIdentification);

impl LangId {
    pub fn load(dir: &Path, threads: usize) -> Result<Self> {
        let config = SpokenLanguageIdentificationConfig {
            whisper: SpokenLanguageIdentificationWhisperConfig {
                encoder: path_str(&find_with_suffix(dir, "encoder.int8.onnx")?)?,
                decoder: path_str(&find_with_suffix(dir, "decoder.int8.onnx")?)?,
                tail_paddings: -1,
            },
            num_threads: threads as i32,
            debug: false,
            provider: Some("cpu".into()),
        };
        SpokenLanguageIdentification::create(&config)
            .map(Self)
            .ok_or_else(|| anyhow!("could not load language ID from {}", dir.display()))
    }

    pub fn detect(&self, samples: &[f32]) -> Option<String> {
        let s = self.0.create_stream();
        s.accept_waveform(SR as i32, samples);
        self.0.compute(&s).map(|r| r.lang).filter(|l| !l.is_empty())
    }
}

/// NLLB tokenization with the source language chosen per call:
/// `<src_lang> pieces... </s>`, as the Hugging Face NLLB tokenizer does.
struct NllbTokenizer(tokenizers::Tokenizer);

impl ct2rs::Tokenizer for NllbTokenizer {
    fn encode(&self, input: &str) -> Result<Vec<String>> {
        let enc = self.0.encode(input, false).map_err(|e| anyhow!("tokenize: {e}"))?;
        let mut toks = enc.get_tokens().to_vec();
        toks.push("</s>".into());
        Ok(toks)
    }

    fn decode(&self, tokens: Vec<String>) -> Result<String> {
        let ids: Vec<u32> = tokens.iter().filter_map(|t| self.0.token_to_id(t)).collect();
        self.0.decode(&ids, true).map_err(|e| anyhow!("detokenize: {e}"))
    }
}

pub struct Nllb {
    tr: Translator<NllbTokenizer>,
    cache: Mutex<HashMap<(String, String, String), String>>,
}

impl Nllb {
    pub fn load(models: &Path, threads: usize) -> Result<Self> {
        let dir = models.join("nllb-600m-ct2");
        let tok_path = dir.join("tokenizer.json");
        let tok = tokenizers::Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow!("loading {} (run demo/live/setup.sh): {e}", tok_path.display()))?;
        let config = Config {
            compute_type: ct2rs::ComputeType::INT8,
            num_threads_per_replica: threads,
            ..Config::default()
        };
        let tr = Translator::with_tokenizer(&dir, NllbTokenizer(tok), &config)
            .with_context(|| format!("loading NLLB from {}", dir.display()))?;
        Ok(Self {
            tr,
            cache: Mutex::new(HashMap::new()),
        })
    }

    /// Translates `text` from `src` to `tgt` (NLLB codes), one sentence per batch item, greedy.
    pub fn translate(&self, text: &str, src: &str, tgt: &str) -> Result<String> {
        let key = (text.to_string(), src.to_string(), tgt.to_string());
        if let Some(hit) = self.cache.lock().unwrap().get(&key) {
            return Ok(hit.clone());
        }
        let mut parts = sentences(text);
        if parts.is_empty() {
            parts.push(text);
        }
        let n = parts.len();
        let opts = TranslationOptions::<String, String> {
            // Greedy: beam 2 bought nothing visible on captions and costs latency on every draft.
            beam_size: 1,
            max_decoding_length: 200,
            ..Default::default()
        };
        let res = self.tr.translate_batch_with_source_and_target_prefix(
            &parts,
            &vec![vec![src.to_string()]; n],
            &vec![vec![tgt.to_string()]; n],
            &opts,
            None,
        )?;
        let out = res
            .into_iter()
            .map(|(t, _)| t.trim().to_string())
            .collect::<Vec<_>>()
            .join(" ");
        let mut cache = self.cache.lock().unwrap();
        if cache.len() > 512 {
            cache.clear();
        }
        cache.insert(key, out.clone());
        Ok(out)
    }
}
