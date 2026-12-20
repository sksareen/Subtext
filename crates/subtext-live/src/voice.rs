//! Spoken output: each final translation read aloud, on-device.
//!
//! Two local voices:
//! - macOS system voices (AVSpeech, through `say -o`): every target language, near-instant,
//!   nothing to download. The default on macOS.
//! - Kokoro 82M (int8, sherpa-onnx): an open model with a warmer English and Chinese voice.
//!   sherpa-onnx 2.x phonemizes only from lexicons, and Kokoro ships English and Chinese ones, so
//!   those are its languages. `SUBTEXT_VOICE=kokoro` picks it on macOS; elsewhere it is the only voice.
//!
//! - Pocket TTS (Kyutai, 100M, int8, sherpa-onnx): English in a voice cloned from the person
//!   being translated. Each caption's own audio is the reference, so the voice follows whoever is
//!   speaking. Used for English when its model is present and `SUBTEXT_VOICE=clone` or
//!   `$SUBTEXT_HOME/voice` says `clone` (the menu bar writes it).
//!
//! Spoken output is on when `--speak` is passed or `$SUBTEXT_HOME/speak` says `on` (the menu bar
//! toggle writes it; it is re-read for every caption). The speaker thread reads finals in order and
//! speeds up when it falls behind, so the voice never drifts far from the captions.
//!
//! Feedback: on macOS the system tap leaves out Subtext's own process, so the voice is not
//! captioned again. Where the platform cannot do that (Windows loopback), capture is muted while
//! the voice plays (`SUBTEXT_SPEAK_GATE=1`, the default off macOS). Either way only real
//! translations are spoken, so a voice that is heard again is never read out a second time.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use sherpa_onnx::{GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsModelConfig};

pub const KOKORO_DIR: &str = "kokoro-int8-multi-lang-v1_0";
pub const POCKET_DIR: &str = "sherpa-onnx-pocket-tts-int8-2026-01-26";

/// Shortest and longest stretch of the speaker's audio used as the voice reference.
const REF_MIN_S: f32 = 2.0;
const REF_MAX_S: f32 = 8.0;

/// NLLB target code -> (Kokoro lexicon language, speaker id).
fn kokoro_voice(nllb: &str) -> Option<(&'static str, i32)> {
    Some(match nllb {
        "eng_Latn" => ("en", 3),  // af_heart
        "zho_Hans" => ("zh", 47), // zf_xiaoxiao
        _ => return None,
    })
}

pub fn can_speak(nllb: &str) -> bool {
    kokoro_voice(nllb).is_some() || system::locale(nllb).is_some()
}

pub struct Speech {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

fn p(dir: &Path, name: &str) -> Option<String> {
    Some(dir.join(name).to_string_lossy().into_owned())
}

struct Kokoro {
    dir: PathBuf,
    threads: usize,
    by_lang: Mutex<HashMap<&'static str, OfflineTts>>,
}

impl Kokoro {
    fn load(models: &Path, threads: usize) -> Result<Self> {
        let dir = models.join(KOKORO_DIR);
        if !dir.join("model.int8.onnx").exists() {
            bail!("missing {} (run demo/live/setup.sh)", dir.display());
        }
        Ok(Self {
            dir,
            threads,
            by_lang: Mutex::new(HashMap::new()),
        })
    }

    fn create(&self, lang: &'static str) -> Result<OfflineTts> {
        let d = &self.dir;
        let mut model = OfflineTtsModelConfig {
            num_threads: self.threads as i32,
            provider: Some("cpu".into()),
            ..Default::default()
        };
        let k = &mut model.kokoro;
        k.model = p(d, "model.int8.onnx");
        k.voices = p(d, "voices.bin");
        k.tokens = p(d, "tokens.txt");
        if lang == "zh" {
            k.lexicon = Some(format!(
                "{},{}",
                d.join("lexicon-us-en.txt").display(),
                d.join("lexicon-zh.txt").display()
            ));
            k.dict_dir = p(d, "dict");
        } else {
            k.lexicon = p(d, "lexicon-us-en.txt");
        }
        let config = OfflineTtsConfig {
            model,
            silence_scale: 0.2,
            ..Default::default()
        };
        OfflineTts::create(&config).ok_or_else(|| anyhow!("could not load Kokoro for {lang}"))
    }

    fn say(&self, text: &str, nllb: &str, speed: f32) -> Result<Speech> {
        let (lang, sid) = kokoro_voice(nllb).ok_or_else(|| anyhow!("Kokoro has no {nllb} voice"))?;
        let mut map = self.by_lang.lock().unwrap();
        if !map.contains_key(lang) {
            let tts = self.create(lang)?;
            map.insert(lang, tts);
        }
        let tts = &map[lang];
        let cfg = GenerationConfig {
            sid,
            speed,
            ..Default::default()
        };
        let audio = tts
            .generate_with_config(text, &cfg, None::<fn(&[f32], f32) -> bool>)
            .ok_or_else(|| anyhow!("Kokoro produced no audio"))?;
        Ok(Speech {
            samples: audio.samples().to_vec(),
            sample_rate: tts.sample_rate() as u32,
        })
    }
}

/// Pocket TTS: English, in the voice of a reference recording.
struct Pocket(OfflineTts);

impl Pocket {
    fn load(models: &Path, threads: usize) -> Result<Self> {
        let d = models.join(POCKET_DIR);
        if !d.join("lm_main.int8.onnx").exists() {
            bail!("missing {}", d.display());
        }
        let mut model = OfflineTtsModelConfig {
            num_threads: threads as i32,
            provider: Some("cpu".into()),
            ..Default::default()
        };
        let m = &mut model.pocket;
        m.lm_flow = p(&d, "lm_flow.int8.onnx");
        m.lm_main = p(&d, "lm_main.int8.onnx");
        m.encoder = p(&d, "encoder.onnx");
        m.decoder = p(&d, "decoder.int8.onnx");
        m.text_conditioner = p(&d, "text_conditioner.onnx");
        m.vocab_json = p(&d, "vocab.json");
        m.token_scores_json = p(&d, "token_scores.json");
        let config = OfflineTtsConfig {
            model,
            ..Default::default()
        };
        OfflineTts::create(&config)
            .map(Self)
            .ok_or_else(|| anyhow!("could not load Pocket TTS"))
    }

    /// `reference` is 16 kHz mono audio of the voice to sound like.
    fn say(&self, text: &str, reference: &[f32], speed: f32) -> Result<Speech> {
        let cfg = GenerationConfig {
            reference_audio: Some(reference.to_vec()),
            reference_sample_rate: 16_000,
            speed,
            ..Default::default()
        };
        let audio = self
            .0
            .generate_with_config(text, &cfg, None::<fn(&[f32], f32) -> bool>)
            .ok_or_else(|| anyhow!("Pocket TTS produced no audio"))?;
        Ok(Speech {
            samples: audio.samples().to_vec(),
            sample_rate: self.0.sample_rate() as u32,
        })
    }
}

/// True when the voice should sound like the speaker (English targets, model present).
fn clone_wanted(home: Option<&Path>) -> bool {
    if let Ok(v) = std::env::var("SUBTEXT_VOICE") {
        return v == "clone";
    }
    home.and_then(|h| std::fs::read_to_string(h.join("voice")).ok())
        .is_some_and(|s| s.trim() == "clone")
}

/// The local voices, picked per language.
pub struct Voice {
    kokoro: Option<Kokoro>,
    prefer_kokoro: bool,
    pocket: Option<Pocket>,
}

impl Voice {
    pub fn load(models: &Path, threads: usize) -> Result<Self> {
        let choice = std::env::var("SUBTEXT_VOICE").unwrap_or_default();
        let kokoro = Kokoro::load(models, threads);
        let prefer_kokoro = choice == "kokoro" || (choice != "system" && !system::AVAILABLE);
        // Loaded whenever present: the menu can switch to it without a restart.
        let pocket = Pocket::load(models, threads).ok();
        match kokoro {
            Ok(k) => Ok(Self {
                kokoro: Some(k),
                prefer_kokoro,
                pocket,
            }),
            Err(_) if system::AVAILABLE || pocket.is_some() => Ok(Self {
                kokoro: None,
                prefer_kokoro: false,
                pocket,
            }),
            Err(e) => Err(e),
        }
    }

    /// Like `say`, but English comes out in the voice of `reference` (16 kHz) when cloning is on.
    pub fn say_like(
        &self,
        text: &str,
        nllb: &str,
        speed: f32,
        reference: &[f32],
        home: Option<&Path>,
    ) -> Result<Speech> {
        if let Some(pk) = &self.pocket {
            if nllb == "eng_Latn" && reference.len() as f32 >= REF_MIN_S * 16_000.0 && clone_wanted(home) {
                return pk.say(text, reference, speed);
            }
        }
        self.say(text, nllb, speed)
    }

    /// Synthesizes `text` in a voice for `nllb` (a target code). Speed 1.0 is natural; captions
    /// that fall behind are read faster.
    pub fn say(&self, text: &str, nllb: &str, speed: f32) -> Result<Speech> {
        if let Some(k) = self
            .kokoro
            .as_ref()
            .filter(|_| self.prefer_kokoro || !system::AVAILABLE)
        {
            if kokoro_voice(nllb).is_some() {
                return k.say(text, nllb, speed);
            }
        }
        if system::AVAILABLE {
            return system::say(text, nllb, speed);
        }
        bail!("no local voice for {nllb}")
    }
}

/// System voice locale for a target (macOS `say` locale prefix) and the natural voices to prefer.
#[cfg_attr(not(any(target_os = "macos", target_os = "windows")), allow(dead_code))]
pub fn system_locale(nllb: &str) -> Option<(&'static str, &'static [&'static str])> {
    Some(match nllb {
        "eng_Latn" => ("en_US", &["Samantha", "Alex"][..]),
        "spa_Latn" => ("es_", &["Monica", "Paulina"][..]),
        "fra_Latn" => ("fr_", &["Thomas", "Amélie"][..]),
        "deu_Latn" => ("de_", &["Anna"][..]),
        "ita_Latn" => ("it_", &["Alice"][..]),
        "por_Latn" => ("pt_", &["Luciana", "Joana"][..]),
        "jpn_Jpan" => ("ja_", &["Kyoko"][..]),
        "kor_Hang" => ("ko_", &["Yuna"][..]),
        "zho_Hans" => ("zh_CN", &["Tingting", "Ting-Ting"][..]),
        "arb_Arab" => ("ar_", &["Majed", "Maged"][..]),
        "rus_Cyrl" => ("ru_", &["Milena"][..]),
        "tur_Latn" => ("tr_", &["Yelda"][..]),
        "hin_Deva" => ("hi_", &["Lekha"][..]),
        "nld_Latn" => ("nl_", &["Xander", "Ellen"][..]),
        "pol_Latn" => ("pl_", &["Zosia"][..]),
        "ukr_Cyrl" => ("uk_", &["Lesya"][..]),
        "vie_Latn" => ("vi_", &["Linh"][..]),
        "ind_Latn" => ("id_", &["Damayanti"][..]),
        "tha_Thai" => ("th_", &["Kanya"][..]),
        "heb_Hebr" => ("he_", &["Carmit"][..]),
        "ces_Latn" => ("cs_", &["Zuzana"][..]),
        "zsm_Latn" => ("ms_", &["Amira"][..]),
        "ben_Beng" => ("bn_", &["Piya"][..]),
        "tam_Taml" => ("ta_", &["Vani"][..]),
        "tel_Telu" => ("te_", &["Geeta"][..]),
        "mar_Deva" => ("mr_", &[][..]),
        "guj_Gujr" => ("gu_", &[][..]),
        "urd_Arab" => ("ur_", &[][..]),
        "pes_Arab" => ("fa_", &[][..]),
        "tgl_Latn" => ("fil_", &[][..]),
        "khm_Khmr" => ("km_", &[][..]),
        "mya_Mymr" => ("my_", &[][..]),
        _ => return None,
    })
}

// ------------------------------------------------------------------ macOS system voices

#[cfg(target_os = "macos")]
mod system {
    use std::process::Command;
    use std::sync::OnceLock;

    use anyhow::{anyhow, bail, Context, Result};

    use super::Speech;

    pub const AVAILABLE: bool = true;

    /// `say -v '?'` lines: (name, locale such as es_ES).
    fn voices() -> &'static [(String, String)] {
        static V: OnceLock<Vec<(String, String)>> = OnceLock::new();
        V.get_or_init(|| {
            let out = Command::new("say")
                .args(["-v", "?"])
                .output()
                .map(|o| o.stdout)
                .unwrap_or_default();
            String::from_utf8_lossy(&out)
                .lines()
                .filter_map(|l| {
                    let left = l.split('#').next()?.trim_end();
                    let (name, locale) = left.rsplit_once(char::is_whitespace)?;
                    Some((name.trim().to_string(), locale.to_string()))
                })
                .collect()
        })
    }

    pub use super::system_locale as locale;

    /// The installed voice for a language: a known natural voice first, then any with the locale.
    fn pick(nllb: &str) -> Option<String> {
        let (loc, preferred) = locale(nllb)?;
        let all = voices();
        let matching: Vec<&(String, String)> = all.iter().filter(|(_, l)| l.starts_with(loc)).collect();
        preferred
            .iter()
            .find_map(|p| matching.iter().find(|(n, _)| n == p))
            .or_else(|| matching.first())
            .map(|(n, _)| n.clone())
    }

    pub fn say(text: &str, nllb: &str, speed: f32) -> Result<Speech> {
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let voice = pick(nllb).ok_or_else(|| anyhow!("no macOS voice installed for {nllb}"))?;
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("subtext-say-{}-{n}.wav", std::process::id()));
        let rate = (185.0 * speed).round() as u32; // words per minute; ~185 is the voices' natural pace
                                                   // Low CPU priority: the voice must never slow the captions it reads.
        let status = Command::new("/usr/bin/nice")
            .args(["-n", "15", "say", "-v"])
            .arg(&voice)
            .arg("-r")
            .arg(rate.to_string())
            .arg("-o")
            .arg(&path)
            .args(["--file-format=WAVE", "--data-format=LEF32@22050", "--"])
            .arg(text)
            .status()
            .context("run say")?;
        if !status.success() {
            bail!("say failed with {status}");
        }
        let speech = super::read_wav(&path);
        let _ = std::fs::remove_file(&path);
        speech
    }
}

// ------------------------------------------------------------------ Windows system voices

/// Windows: the installed SAPI voices (System.Speech), through PowerShell.
#[cfg(target_os = "windows")]
mod system {
    use std::process::Command;

    use anyhow::{bail, Context, Result};

    use super::Speech;

    pub const AVAILABLE: bool = true;
    pub use super::system_locale as locale;

    const SCRIPT: &str = r#"
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$want = $env:SUBTEXT_SAY_LANG
$v = $s.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq $want } | Select-Object -First 1
if (-not $v) { exit 3 }
$s.SelectVoice($v.VoiceInfo.Name)
$s.Rate = [int]$env:SUBTEXT_SAY_RATE
$s.SetOutputToWaveFile($env:SUBTEXT_SAY_OUT)
$s.Speak($env:SUBTEXT_SAY_TEXT)
$s.Dispose()
"#;

    pub fn say(text: &str, nllb: &str, speed: f32) -> Result<Speech> {
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let Some((loc, _)) = locale(nllb) else {
            bail!("no Windows voice for {nllb}");
        };
        let lang = loc.split('_').next().unwrap_or(loc);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("subtext-say-{}-{n}.wav", std::process::id()));
        // SAPI rate runs -10..10; 0 is natural.
        let rate = (((speed - 1.0) * 10.0).round() as i32).clamp(-10, 10);
        let status = Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", SCRIPT])
            .env("SUBTEXT_SAY_LANG", lang)
            .env("SUBTEXT_SAY_RATE", rate.to_string())
            .env("SUBTEXT_SAY_OUT", &path)
            .env("SUBTEXT_SAY_TEXT", text)
            .status()
            .context("run powershell")?;
        if status.code() == Some(3) {
            bail!("no Windows voice installed for {lang} (Settings > Time & language > Speech)");
        }
        if !status.success() {
            bail!("Windows speech failed with {status}");
        }
        let speech = super::read_wav(&path);
        let _ = std::fs::remove_file(&path);
        speech
    }
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
mod system {
    use anyhow::{bail, Result};

    use super::Speech;

    pub const AVAILABLE: bool = false;

    pub fn locale(_nllb: &str) -> Option<(&'static str, &'static [&'static str])> {
        None
    }

    pub fn say(_text: &str, nllb: &str, _speed: f32) -> Result<Speech> {
        bail!("no system voice for {nllb} on this platform")
    }
}

#[cfg_attr(not(any(target_os = "macos", target_os = "windows")), allow(dead_code))]
fn read_wav(path: &Path) -> Result<Speech> {
    let mut r = hound::WavReader::open(path)?;
    let spec = r.spec();
    let ch = spec.channels.max(1) as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1u64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<Result<_, _>>()?
        }
    };
    let samples = raw.chunks(ch).map(|c| c.iter().sum::<f32>() / ch as f32).collect();
    Ok(Speech {
        samples,
        sample_rate: spec.sample_rate,
    })
}

// ------------------------------------------------------------------ speaker thread

/// Process start, the zero point for `Speaker::busy_until`.
fn epoch() -> Instant {
    static T0: OnceLock<Instant> = OnceLock::new();
    *T0.get_or_init(Instant::now)
}

fn now_ms() -> u64 {
    epoch().elapsed().as_millis() as u64
}

pub struct Speaker {
    models: PathBuf,
    threads: usize,
    /// `$SUBTEXT_HOME/speak`: "on" turns the voice on.
    switch: PathBuf,
    home: PathBuf,
    forced: bool,
    tx: Mutex<Option<Sender<Line>>>,
    /// The speaker's most recent audio long enough to clone a voice from (16 kHz).
    reference: Mutex<Vec<f32>>,
    /// Milliseconds since `epoch()` until which our own voice is playing.
    busy_until: Arc<AtomicU64>,
    /// Mute capture while speaking.
    pub gate: bool,
}

impl Speaker {
    pub fn new(models: &Path, home: &Path, threads: usize, forced: bool) -> Self {
        epoch();
        let gate_default = !cfg!(target_os = "macos");
        let gate = std::env::var("SUBTEXT_SPEAK_GATE")
            .map(|v| v != "0")
            .unwrap_or(gate_default);
        Self {
            models: models.to_path_buf(),
            threads,
            switch: home.join("speak"),
            home: home.to_path_buf(),
            forced,
            tx: Mutex::new(None),
            reference: Mutex::default(),
            busy_until: Arc::new(AtomicU64::new(0)),
            gate,
        }
    }

    pub fn enabled(&self) -> bool {
        self.forced
            || std::fs::read_to_string(&self.switch)
                .map(|s| matches!(s.trim(), "on" | "1" | "true"))
                .unwrap_or(false)
    }

    /// True while our own voice is playing (plus a short tail for the output buffer).
    pub fn speaking(&self) -> bool {
        now_ms() < self.busy_until.load(Ordering::Relaxed) + 250
    }

    /// Queues a final translation to be read aloud, if the voice is on and speaks `nllb`.
    /// `audio` is the caption's own speech (16 kHz): the voice to sound like, when cloning is on.
    pub fn offer(&self, text: &str, nllb: &str, audio: &[f32], log: fn(String)) {
        if text.trim().is_empty() || !can_speak(nllb) || !self.enabled() {
            return;
        }
        let reference = {
            let mut r = self.reference.lock().unwrap();
            if audio.len() as f32 >= REF_MIN_S * 16_000.0 {
                let keep = (REF_MAX_S * 16_000.0) as usize;
                *r = audio[audio.len().saturating_sub(keep)..].to_vec();
            }
            r.clone()
        };
        let mut tx = self.tx.lock().unwrap();
        if tx.is_none() {
            let voice = match Voice::load(&self.models, self.threads) {
                Ok(v) => v,
                Err(e) => {
                    log(format!("voice unavailable: {e}"));
                    return;
                }
            };
            let (t, rx) = mpsc::channel();
            let busy = self.busy_until.clone();
            let home = self.home.clone();
            thread::spawn(move || speak_loop(voice, rx, busy, home, log));
            *tx = Some(t);
        }
        let _ = tx.as_ref().unwrap().send(Line {
            text: text.to_string(),
            nllb: nllb.to_string(),
            reference,
        });
    }
}

struct Line {
    text: String,
    nllb: String,
    reference: Vec<f32>,
}

fn speak_loop(voice: Voice, rx: Receiver<Line>, busy: Arc<AtomicU64>, home: PathBuf, log: fn(String)) {
    let player = match play::Player::open() {
        Ok(p) => Some(p),
        Err(e) => {
            log(format!(
                "no audio output ({e}); the voice is synthesized but not played"
            ));
            None
        }
    };
    while let Ok(first) = rx.recv() {
        // Read the newest line, not a backlog: a sentence spoken many seconds late is noise.
        let mut line = first;
        let mut skipped = 0;
        while let Ok(newer) = rx.try_recv() {
            line = newer;
            skipped += 1;
        }
        if skipped > 0 {
            log(format!("voice skipped {skipped} older line(s) to keep up"));
        }
        let Line { text, nllb, reference } = line;
        // One steady pace, a little faster only when the voice is clearly behind.
        let behind = busy.load(Ordering::Relaxed).saturating_sub(now_ms()) as f32 / 1000.0;
        let speed = if behind > 2.0 { 1.2 } else { 1.0 };
        let t = Instant::now();
        let speech = match voice.say_like(&text, &nllb, speed, &reference, Some(&home)).map(trim) {
            Ok(s) => s,
            Err(e) => {
                log(format!("voice failed: {e}"));
                continue;
            }
        };
        let dur_ms = (speech.samples.len() as u64 * 1000) / speech.sample_rate.max(1) as u64;
        log(format!(
            "spoke {:.1} s of {nllb} in {} ms (x{speed:.2})",
            dur_ms as f32 / 1000.0,
            t.elapsed().as_millis()
        ));
        let start = now_ms().max(busy.load(Ordering::Relaxed));
        busy.store(start + dur_ms, Ordering::Relaxed);
        if let Some(p) = &player {
            p.push(&speech);
        }
    }
}

// ------------------------------------------------------------------ playback

#[cfg(any(target_os = "macos", target_os = "windows"))]
mod play {
    use std::collections::VecDeque;
    use std::sync::mpsc;
    use std::sync::{Arc, Mutex};

    use anyhow::{anyhow, Result};
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    use super::Speech;

    /// Default output device. The cpal stream is not Send, so it lives on its own thread and
    /// pulls interleaved samples from a shared queue.
    pub struct Player {
        queue: Arc<Mutex<VecDeque<f32>>>,
        rate: u32,
        channels: usize,
    }

    impl Player {
        pub fn open() -> Result<Self> {
            let queue = Arc::new(Mutex::new(VecDeque::<f32>::new()));
            let (ready_tx, ready_rx) = mpsc::channel();
            let q = queue.clone();
            std::thread::spawn(move || {
                let built = (|| -> Result<(cpal::Stream, u32, usize)> {
                    let dev = cpal::default_host()
                        .default_output_device()
                        .ok_or_else(|| anyhow!("no output device"))?;
                    let cfg = dev.default_output_config()?;
                    let (rate, channels) = (cfg.sample_rate().0, cfg.channels() as usize);
                    let stream = match cfg.sample_format() {
                        cpal::SampleFormat::F32 => dev.build_output_stream(
                            &cfg.config(),
                            move |out: &mut [f32], _| {
                                let mut q = q.lock().unwrap();
                                for s in out.iter_mut() {
                                    *s = q.pop_front().unwrap_or(0.0);
                                }
                            },
                            |e| eprintln!("audio output error: {e}"),
                            None,
                        )?,
                        f => return Err(anyhow!("unsupported output format {f:?}")),
                    };
                    stream.play()?;
                    Ok((stream, rate, channels))
                })();
                match built {
                    Ok((stream, rate, channels)) => {
                        let _ = ready_tx.send(Ok((rate, channels)));
                        // Keep the stream alive for the life of the process.
                        loop {
                            std::thread::park();
                            let _ = &stream;
                        }
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                    }
                }
            });
            let (rate, channels) = ready_rx.recv().map_err(|_| anyhow!("audio thread died"))??;
            Ok(Self { queue, rate, channels })
        }

        pub fn push(&self, speech: &Speech) {
            let out = super::resample(&speech.samples, speech.sample_rate, self.rate);
            let mut frames = Vec::with_capacity(out.len() * self.channels);
            for s in out {
                for _ in 0..self.channels {
                    frames.push(s);
                }
            }
            // Hold the lock only for the copy, so the audio callback never waits on it.
            self.queue.lock().unwrap().extend(frames);
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
mod play {
    use anyhow::{bail, Result};

    use super::Speech;

    /// Linux: synthesis runs (and is timed) but nothing is played.
    pub struct Player;

    impl Player {
        pub fn open() -> Result<Self> {
            bail!("playback is macOS and Windows only")
        }

        pub fn push(&self, _speech: &Speech) {}
    }
}

/// Drops the silence voices put before and after a line (it only adds delay) and fades the
/// edges over 5 ms so lines don't click.
fn trim(mut s: Speech) -> Speech {
    let loud = |x: &f32| x.abs() > 0.01;
    let pad = s.sample_rate as usize / 50; // keep 20 ms
    let a = s.samples.iter().position(loud).unwrap_or(0).saturating_sub(pad);
    let b = s
        .samples
        .iter()
        .rposition(loud)
        .map_or(s.samples.len(), |i| (i + pad).min(s.samples.len()));
    s.samples = s.samples[a..b.max(a)].to_vec();
    let fade = (s.sample_rate as usize / 200).min(s.samples.len() / 2);
    let n = s.samples.len();
    for i in 0..fade {
        let g = i as f32 / fade as f32;
        s.samples[i] *= g;
        s.samples[n - 1 - i] *= g;
    }
    s
}

/// Linear-interpolation resampler; plenty for speech going to a speaker.
#[cfg_attr(not(any(target_os = "macos", target_os = "windows")), allow(dead_code))]
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let n = (x.len() as u64 * to as u64 / from as u64) as usize;
    let step = from as f64 / to as f64;
    (0..n)
        .map(|i| {
            let pos = i as f64 * step;
            let j = pos as usize;
            let f = (pos - j as f64) as f32;
            let a = x[j.min(x.len() - 1)];
            let b = x[(j + 1).min(x.len() - 1)];
            a + (b - a) * f
        })
        .collect()
}

/// Debug: `subtext-live --say "text" --target spa_Latn` writes say.wav (24 kHz) and the time taken.
pub fn say_to_wav(models: &Path, text: &str, nllb: &str, out: &Path, threads: usize) -> Result<()> {
    let voice = Voice::load(models, threads)?;
    // SUBTEXT_VOICE_REF=speaker.wav (with SUBTEXT_VOICE=clone) speaks in that voice.
    let reference = match std::env::var("SUBTEXT_VOICE_REF") {
        Ok(path) => {
            let r = read_wav(Path::new(&path))?;
            resample(&r.samples, r.sample_rate, 16_000)
        }
        Err(_) => Vec::new(),
    };
    let t = Instant::now();
    let _ = voice.say_like("Hi.", nllb, 1.0, &reference, None)?; // load the voice before timing
    let load_ms = t.elapsed().as_millis();
    let t = Instant::now();
    let s = voice.say_like(text, nllb, 1.0, &reference, None)?;
    let ms = t.elapsed().as_millis();
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: s.sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(out, spec)?;
    for x in &s.samples {
        w.write_sample((x.clamp(-1.0, 1.0) * 32767.0) as i16)?;
    }
    w.finalize()?;
    let secs = s.samples.len() as f32 / s.sample_rate as f32;
    println!(
        "{}: {secs:.2} s of audio in {ms} ms (real-time factor {:.2}); voice load {load_ms} ms",
        out.display(),
        ms as f32 / 1000.0 / secs
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voices() {
        assert!(can_speak("eng_Latn"));
        assert!(can_speak("zho_Hans"));
        assert_eq!(
            can_speak("kor_Hang"),
            cfg!(any(target_os = "macos", target_os = "windows"))
        );
        assert_eq!(kokoro_voice("zho_Hans"), Some(("zh", 47)));
    }

    #[test]
    fn trims_silence() {
        let mut x = vec![0.0f32; 1000];
        x.extend(vec![0.5f32; 1000]);
        x.extend(vec![0.0f32; 1000]);
        let t = trim(Speech {
            samples: x,
            sample_rate: 1000,
        });
        assert_eq!(t.samples.len(), 1039);
        assert_eq!(t.samples[0], 0.0);
    }

    #[test]
    fn resample_lengths() {
        assert_eq!(resample(&[0.0; 24000], 24000, 48000).len(), 48000);
        assert_eq!(resample(&[0.0; 24000], 24000, 16000).len(), 16000);
        let up = resample(&[0.0, 1.0], 1, 2);
        assert_eq!(up, vec![0.0, 0.5, 1.0, 1.0]);
    }
}
