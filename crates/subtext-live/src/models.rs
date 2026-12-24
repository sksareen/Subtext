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
        self.words_conf(samples).0
    }

    /// Like `words`, plus the mean token log-probability when there are at least 5 tokens.
    /// Parakeet is sure of itself in its own 25 languages (English lines: median -0.10) and not in
    /// others (Hindi: -0.61, Japanese: below -0.6).
    pub fn words_conf(&self, samples: &[f32]) -> (Vec<TimedWord>, Option<f32>) {
        if samples.len() < SR / 10 {
            return (Vec::new(), None);
        }
        let s = self.0.create_stream();
        s.accept_waveform(SR as i32, samples);
        self.0.decode(&s);
        let Some(r) = s.get_result() else {
            return (Vec::new(), None);
        };
        let conf =
            (r.ys_log_probs.len() >= 5).then(|| r.ys_log_probs.iter().sum::<f32>() / r.ys_log_probs.len() as f32);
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
        (words, conf)
    }
}

/// Qwen3-ASR 0.6B for the languages Parakeet does not speak (Chinese, Japanese, Korean, Hindi,
/// Arabic, ...). It detects the language itself and reports it.
/// Meta's Omnilingual ASR (CTC, 300M, int8): 1,600+ languages, no language code needed. Used when
/// the spoken language is set to "other": languages neither Parakeet nor Qwen3-ASR covers.
pub struct Omni(OfflineRecognizer);

pub const OMNI_DIR: &str = "sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12";

impl Omni {
    pub fn load(models: &Path, threads: usize) -> Result<Self> {
        let dir = models.join(OMNI_DIR);
        let mut config = OfflineRecognizerConfig::default();
        let m = &mut config.model_config;
        m.omnilingual.model = path_str(&dir.join("model.int8.onnx"))?;
        m.tokens = path_str(&dir.join("tokens.txt"))?;
        m.num_threads = threads as i32;
        m.provider = Some("cpu".into());
        OfflineRecognizer::create(&config)
            .map(Self)
            .ok_or_else(|| anyhow!("could not load Omnilingual ASR from {}", dir.display()))
    }

    pub fn transcribe(&self, samples: &[f32]) -> String {
        if samples.len() < SR / 10 {
            return String::new();
        }
        let s = self.0.create_stream();
        s.accept_waveform(SR as i32, samples);
        self.0.decode(&s);
        s.get_result().map(|r| clean(&r.text)).unwrap_or_default()
    }
}

pub struct Qwen3Asr(OfflineRecognizer);

pub const QWEN3_DIR: &str = "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25";

impl Qwen3Asr {
    pub fn load(models: &Path, threads: usize) -> Result<Self> {
        let dir = models.join(QWEN3_DIR);
        let mut config = OfflineRecognizerConfig::default();
        let m = &mut config.model_config;
        m.qwen3_asr.conv_frontend = path_str(&dir.join("conv_frontend.onnx"))?;
        m.qwen3_asr.encoder = path_str(&dir.join("encoder.int8.onnx"))?;
        m.qwen3_asr.decoder = path_str(&dir.join("decoder.int8.onnx"))?;
        m.qwen3_asr.tokenizer = path_str(&dir.join("tokenizer"))?;
        // Captions are short; a cap stops the rare repetition loop from running for seconds.
        m.qwen3_asr.max_new_tokens = 160;
        m.num_threads = threads as i32;
        m.provider = Some("cpu".into());
        OfflineRecognizer::create(&config)
            .map(Self)
            .ok_or_else(|| anyhow!("could not load Qwen3-ASR from {}", dir.display()))
    }

    /// Cleaned text and the language Qwen3-ASR reports, as a Whisper-style code ("zh"), or "".
    pub fn transcribe(&self, samples: &[f32]) -> (String, String) {
        if samples.len() < SR / 10 {
            return (String::new(), String::new());
        }
        let s = self.0.create_stream();
        s.accept_waveform(SR as i32, samples);
        self.0.decode(&s);
        match s.get_result() {
            Some(r) => {
                if std::env::var_os("SUBTEXT_DEBUG").is_some() {
                    eprintln!("qwen3: lang={:?} text={:?}", r.lang, r.text);
                }
                // The model sometimes echoes its own prompt ("…language Japanese<asr_text>ネクスト…"):
                // the transcript is what follows the last tag.
                let text = r.text.rsplit("<asr_text>").next().unwrap_or_default();
                let mut lang = crate::langs::code_from_name(&r.lang);
                if lang.is_empty() {
                    lang = crate::langs::lang_from_text(text).unwrap_or_default().to_string();
                }
                (clean(text), lang)
            }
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

/// Hy-MT2 1.8B in its own process (`subtext-hymt`, next to this binary). llama.cpp and the
/// ONNX Runtime inside sherpa-onnx both carry C++ standard-library template code, and linked into one
/// binary they corrupt each other's heap, so they never share an address space.
/// Hy-MT2 runs in the `subtext-hymt` helper process (llama.cpp and sherpa's ONNX Runtime crash in
/// one process). If the helper dies, the next translation starts a fresh one, so one crash costs one
/// caption, not the rest of the session.
pub struct HyMt {
    gguf: PathBuf,
    threads: usize,
    proc: Mutex<Option<HyProc>>,
}

struct HyProc {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    stdout: std::io::BufReader<std::process::ChildStdout>,
}

impl Drop for HyProc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl HyMt {
    pub fn load(models: &Path, threads: usize) -> Result<Self> {
        let gguf = models.join(HYMT_FILE);
        if !gguf.exists() {
            bail!("missing {} (run demo/live/setup.sh)", gguf.display());
        }
        let proc = Self::spawn(&gguf, threads)?;
        Ok(Self {
            gguf,
            threads,
            proc: Mutex::new(Some(proc)),
        })
    }

    fn spawn(gguf: &Path, threads: usize) -> Result<HyProc> {
        use std::process::{Command, Stdio};
        let exe = std::env::current_exe()?.with_file_name(if cfg!(windows) {
            "subtext-hymt.exe"
        } else {
            "subtext-hymt"
        });
        let mut child = Command::new(&exe)
            .arg(gguf)
            .arg(threads.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .with_context(|| format!("starting {}", exe.display()))?;
        let stdin = child.stdin.take().unwrap();
        let mut stdout = std::io::BufReader::new(child.stdout.take().unwrap());
        let mut ready = String::new();
        std::io::BufRead::read_line(&mut stdout, &mut ready)?;
        if ready.trim() != "ready" {
            let _ = child.kill();
            bail!("subtext-hymt failed to start");
        }
        Ok(HyProc { child, stdin, stdout })
    }

    fn ask(p: &mut HyProc, text: &str, target_name: &str) -> Result<serde_json::Value> {
        use std::io::{BufRead, Write};
        let req = serde_json::json!({"text": text, "target": target_name});
        writeln!(p.stdin, "{req}")?;
        p.stdin.flush()?;
        let mut line = String::new();
        if p.stdout.read_line(&mut line)? == 0 {
            bail!("subtext-hymt exited");
        }
        Ok(serde_json::from_str(&line)?)
    }

    pub fn translate(&self, text: &str, target_name: &str) -> Result<String> {
        let mut g = self.proc.lock().unwrap_or_else(|e| e.into_inner());
        let mut reply = None;
        for attempt in 0..2 {
            if g.is_none() {
                *g = Some(Self::spawn(&self.gguf, self.threads)?);
            }
            match Self::ask(g.as_mut().unwrap(), text, target_name) {
                Ok(v) => {
                    reply = Some(v);
                    break;
                }
                Err(e) => {
                    *g = None; // drop kills the helper; the next try starts a fresh one
                    if attempt == 1 {
                        return Err(e);
                    }
                    eprintln!("subtext-hymt failed ({e}); restarting it");
                }
            }
        }
        let v = reply.expect("loop returns or sets a reply");
        match v.get("out").and_then(|o| o.as_str()) {
            Some(o) => Ok(o.to_string()),
            None => bail!(
                "subtext-hymt: {}",
                v.get("error").and_then(|e| e.as_str()).unwrap_or("bad reply")
            ),
        }
    }
}

pub const HYMT_FILE: &str = "hymt2/Hy-MT2-1.8B-Q4_K_M.gguf";

/// Hy-MT2 for the targets it covers (it won the bake-off), NLLB for the rest and for Hindi, where
/// NLLB scored 9 chrF higher.
pub struct Translate {
    pub hymt: Option<HyMt>,
    pub nllb: Option<Nllb>,
    cache: Mutex<HashMap<(String, String), String>>,
}

impl Translate {
    pub fn load(models: &Path, threads: usize) -> Result<Self> {
        // SUBTEXT_MT=nllb skips Hy-MT2. Default: Hy-MT2 on macOS (llama.cpp on Metal); elsewhere NLLB
        // when it is installed, because Hy-MT2 on a CPU alone takes seconds per sentence.
        let choice = std::env::var("SUBTEXT_MT").unwrap_or_default();
        let nllb_installed = models.join("nllb-600m-ct2/model.bin").exists();
        let want_hymt = match choice.as_str() {
            "nllb" => false,
            "hymt" => true,
            _ => cfg!(target_os = "macos") || !nllb_installed,
        };
        let hymt = if want_hymt {
            HyMt::load(models, threads)
                .map_err(|e| eprintln!("Hy-MT2 unavailable ({e}); using NLLB"))
                .ok()
        } else {
            None
        };
        let nllb = Nllb::load(models, threads)
            .map_err(|e| eprintln!("NLLB unavailable ({e})"))
            .ok();
        if hymt.is_none() && nllb.is_none() {
            bail!(
                "no translation model found in {} (run demo/live/setup.sh)",
                models.display()
            );
        }
        Ok(Self {
            hymt,
            nllb,
            cache: Mutex::new(HashMap::new()),
        })
    }

    /// `src` and `tgt` are NLLB codes. Hy-MT2 does not need the source language.
    pub fn translate(&self, text: &str, src: Option<&str>, tgt: &str) -> Result<String> {
        let key = (text.to_string(), tgt.to_string());
        if let Some(hit) = self.cache.lock().unwrap().get(&key) {
            return Ok(hit.clone());
        }
        let hy = crate::langs::hymt_target(tgt).filter(|_| tgt != "hin_Deva" || self.nllb.is_none());
        let out = match (hy, &self.hymt, &self.nllb, src) {
            (Some(name), Some(h), _, _) => h.translate(text, name)?,
            (_, _, Some(n), Some(src)) => n.translate(text, src, tgt)?,
            (_, Some(h), _, _) => h.translate(text, crate::langs::hymt_target(tgt).unwrap_or("English"))?,
            _ => bail!("no translator for {tgt} without a known source language"),
        };
        let mut cache = self.cache.lock().unwrap();
        if cache.len() > 512 {
            cache.clear();
        }
        cache.insert(key, out.clone());
        Ok(out)
    }

    pub fn needs_source(&self, tgt: &str) -> bool {
        !(self.hymt.is_some() && crate::langs::hymt_target(tgt).is_some() && (tgt != "hin_Deva" || self.nllb.is_none()))
    }
}
