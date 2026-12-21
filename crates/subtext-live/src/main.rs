//! subtext-live: translated captions for any audio on this computer, in one native binary.
//!
//! system audio -> Silero VAD -> Parakeet TDT v3 (or Qwen3-ASR for other languages) -> Hy-MT2 1.8B
//! (NLLB-200 for Hindi and languages Hy-MT2 lacks) -> caption feed. A Rust port of demo/live/live.py v0.2 with the same behaviour and tuning, minus
//! Python, uv and whisper-server:
//!
//! - Silero VAD gates speech and finalizes each utterance at the first 0.35 s pause.
//! - While someone talks, the utterance is re-decoded every DECODE_MS and shown as a draft. Words two
//!   decodes agree on (LocalAgreement-2), outside the last second, are locked, so each draft only
//!   re-decodes the unlocked tail plus 0.6 s of context.
//! - Translation runs on its own thread, finals first, then only the newest draft.
//! - In auto mode, the spoken language is identified in the background (Qwen3-ASR names it).
//!
//! Captions are JSON lines appended to $SUBTEXT_HOME/feed.jsonl, which subtext-desktop tails.

mod audio;
mod langs;
mod models;
mod text;
mod voice;

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};

use audio::{Audio, Input};
use langs::{nllb_code, parakeet_speaks};
use models::{LangId, Omni, Parakeet, Qwen3Asr, TimedWord, Translate};
use text::{clean, norm};

pub const SR: usize = 16_000;
const DEFAULT_TARGET: &str = "spa_Latn";

fn env_f32(key: &str, default: f32) -> f32 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn log(msg: impl AsRef<str>) {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (h, m, s) = ((secs / 3600) % 24, (secs / 60) % 60, secs % 60);
    eprintln!("{h:02}:{m:02}:{s:02} {}", msg.as_ref());
}

/// Tuning, same names and defaults as live.py.
struct Tuning {
    decode_s: f32,
    min_silence_s: f32,
    max_utt_s: f32,
    commit_after_s: f32,
    hold_back_s: f32,
    ctx_s: f32,
    lid_at_s: f32,
    /// Speech Qwen3-ASR hears before its first draft of a caption (less invents words).
    qwen_first_s: f32,
    pad_s: f32,
    threads: usize,
    mt_threads: usize,
}

impl Tuning {
    fn from_env() -> Self {
        Self {
            decode_s: env_f32("DECODE_MS", 400.0) / 1000.0,
            min_silence_s: env_f32("MIN_SILENCE_S", 0.35),
            max_utt_s: env_f32("MAX_UTT_S", 8.0),
            commit_after_s: env_f32("COMMIT_AFTER_S", 2.5),
            hold_back_s: 1.0,
            ctx_s: 0.6,
            lid_at_s: 1.5,
            qwen_first_s: env_f32("QWEN_FIRST_S", 0.5),
            pad_s: 0.15,
            threads: env_f32("ASR_THREADS", 4.0).max(1.0) as usize,
            mt_threads: env_f32("MT_THREADS", env_f32("ASR_THREADS", 4.0)).max(1.0) as usize,
        }
    }
}

/// Parakeet's mean token log-probability above which a line is taken as one of its own languages.
const PARAKEET_SURE: f32 = -0.3;
/// Below this Parakeet is out of its depth (Hindi lines: median -0.61; its own languages: -0.10).
const PARAKEET_LOST: f32 = -0.5;

fn secs(s: f32) -> i64 {
    (s * SR as f32) as i64
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Engine {
    Parakeet,
    Qwen,
    /// Omnilingual ASR: 1,600+ languages, used when the spoken language is set to "omni".
    Omni,
}

/// The part of an utterance the translation and language-ID threads also touch.
#[derive(Default)]
struct UttState {
    lang: Option<String>,
    engine: Option<Engine>,
    lang_ready: bool,
    text: String,
    first_shown: Option<Instant>,
    first_translated: Option<Instant>,
    final_audio: Vec<f32>,
    final_engine: Option<Engine>,
    onset: Option<Instant>,
    end_wall: Option<Instant>,
    /// The language check (Qwen3-ASR) heard no words at all: Parakeet's text is a guess at a
    /// breath or a noise ("Yeah."), so the caption is dropped.
    noise: bool,
    /// Parakeet's confidence in this caption's latest draft.
    parakeet_conf: Option<f32>,
}

struct Shared {
    id: u64,
    st: Mutex<UttState>,
    cv: Condvar,
}

impl Shared {
    fn engine(&self) -> Engine {
        self.st.lock().unwrap().engine.unwrap_or(Engine::Parakeet)
    }
    fn set_lang(&self, lang: String, engine: Option<Engine>) {
        let mut st = self.st.lock().unwrap();
        st.lang = Some(lang);
        if let Some(e) = engine {
            st.engine = Some(e);
        }
        st.lang_ready = true;
        self.cv.notify_all();
    }
}

/// An utterance in progress (main thread only).
struct Utt {
    sh: Arc<Shared>,
    start: i64,
    speech_start: i64,
    guess: Option<String>,
    lid_started: bool,
    /// Parakeet's confidence in its latest draft (mean token log-probability).
    conf: Option<f32>,
    text: String,
    decoded_to: i64,
    committed: Vec<String>,
    commit_idx: i64,
    prev: Vec<String>,
}

/// Feed file, ids already finalized, and the last translation shown per caption.
type FeedState = (File, HashSet<u64>, HashMap<u64, Option<String>>);

/// Writes caption records; never lets a late draft overwrite a final.
struct Feed {
    inner: Mutex<FeedState>,
    /// Added to every record as "speaker" (conversation mode marks the user's own lines).
    tag: Option<String>,
}

impl Feed {
    fn open(path: &Path, tag: Option<String>) -> Result<Self> {
        let f = OpenOptions::new().create(true).append(true).open(path)?;
        // The feed is a live tail, not a log: keep days of captions from filling the disk. The
        // caption window notices the shrink and reads on from the start.
        if f.metadata().map(|m| m.len() > 20 << 20).unwrap_or(false) {
            f.set_len(0)?;
        }
        Ok(Self {
            inner: Mutex::new((f, HashSet::new(), HashMap::new())),
            tag,
        })
    }

    /// `translation: None` keeps the last translation shown for this caption.
    /// A state the caption window explains until captions arrive: "ready", "silent" or "hearing".
    fn status(&self, status: &str) {
        if self.tag.is_some() {
            return; // the conversation-mode microphone engine leaves the explaining to the main one
        }
        let mut g = self.inner.lock().unwrap();
        let _ =
            g.0.write_all(format!("{}\n", serde_json::json!({ "status": status })).as_bytes());
        let _ = g.0.flush();
    }

    fn write(&self, sh: &Shared, original: &str, translation: Option<String>, is_final: bool) {
        let mut g = self.inner.lock().unwrap();
        let (file, finals, last) = &mut *g;
        if finals.contains(&sh.id) {
            return;
        }
        let translation = match translation {
            None => last.get(&sh.id).cloned().flatten(),
            Some(t) => {
                last.insert(sh.id, Some(t.clone()));
                Some(t)
            }
        };
        if is_final {
            finals.insert(sh.id);
            last.remove(&sh.id);
        }
        let mut rec =
            serde_json::json!({"id": sh.id, "original": original, "translation": translation, "final": is_final});
        if let Some(tag) = &self.tag {
            rec["speaker"] = serde_json::Value::String(tag.clone());
        }
        // One write_all of one line, so two engines appending to the same feed never interleave.
        let _ = file.write_all(format!("{rec}\n").as_bytes());
        let _ = file.flush();
        let now = Instant::now();
        let mut st = sh.st.lock().unwrap();
        st.first_shown.get_or_insert(now);
        if translation.as_deref().is_some_and(|t| !t.is_empty()) {
            st.first_translated.get_or_insert(now);
        }
    }
}

#[derive(Default)]
struct Stats {
    first_words: Vec<f64>,
    first_translation: Vec<f64>,
    final_after_end: Vec<f64>,
}

fn pct(xs: &[f64], p: f64) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    v[((p / 100.0 * (v.len() - 1) as f64).round() as usize).min(v.len() - 1)]
}

/// Everything the worker threads share.
struct Ctx {
    tune: Tuning,
    lang_file: PathBuf,
    src_file: PathBuf,
    fixed_target: Option<String>,
    fixed_source: Option<String>,
    parakeet: Option<Parakeet>,
    qwen: Option<Qwen3Asr>,
    omni: Option<Omni>,
    lid: Option<LangId>,
    mt: Translate,
    feed: Feed,
    stats: Mutex<Stats>,
    /// The spoken language in auto mode, and a challenger with how many captions in a row named it.
    sticky: Mutex<Option<String>>,
    challenger: Mutex<Option<(String, u32)>>,
    /// How many captions in a row confirmed `sticky`.
    agreed: Mutex<u32>,
    speaker: voice::Speaker,
}

fn read_trimmed(path: &Path, default: &str) -> String {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default.into())
}

impl Ctx {
    /// Auto mode: one caption's language check (`found`) votes for the spoken language. The
    /// language only changes after two captions in a row agree on a new one, so one misheard line
    /// (music, a loanword, Hindi transliterated into Latin letters) can't flip a whole video.
    /// Switches the spoken language at once, on strong evidence.
    fn switch_to(&self, found: &str) -> String {
        let mut cur = self.sticky.lock().unwrap();
        if cur.as_deref() != Some(found) {
            log(format!(
                "spoken language: {} -> {found} (Parakeet lost)",
                cur.as_deref().unwrap_or("?")
            ));
            *cur = Some(found.to_string());
            *self.agreed.lock().unwrap() = 1;
        }
        *self.challenger.lock().unwrap() = None;
        found.to_string()
    }

    /// The spoken language once at least two captions in a row have agreed on it.
    fn settled(&self) -> Option<String> {
        (*self.agreed.lock().unwrap() >= 2)
            .then(|| self.sticky.lock().unwrap().clone())
            .flatten()
    }

    fn vote(&self, found: &str) -> String {
        let mut cur = self.sticky.lock().unwrap();
        let mut ch = self.challenger.lock().unwrap();
        let mut agreed = self.agreed.lock().unwrap();
        match cur.as_deref() {
            None => {
                *cur = Some(found.to_string());
                *agreed = 1;
            }
            Some(c) if c == found => {
                *ch = None;
                *agreed += 1;
            }
            Some(_) => {
                let n = match ch.as_ref() {
                    Some((l, n)) if l == found => n + 1,
                    _ => 1,
                };
                if n >= 2 {
                    log(format!("spoken language: {} -> {found}", cur.as_deref().unwrap_or("?")));
                    *cur = Some(found.to_string());
                    *ch = None;
                    *agreed = n;
                } else {
                    *ch = Some((found.to_string(), n));
                }
            }
        }
        cur.clone().unwrap_or_else(|| found.to_string())
    }

    /// NLLB code of the target language (re-read for every caption, so menu changes apply at once).
    fn target(&self) -> String {
        self.fixed_target
            .clone()
            .unwrap_or_else(|| read_trimmed(&self.lang_file, DEFAULT_TARGET))
    }
    /// ISO 639-1 code of the spoken language, or "auto".
    fn source(&self) -> String {
        self.fixed_source
            .clone()
            .unwrap_or_else(|| read_trimmed(&self.src_file, "auto"))
    }
}

// ------------------------------------------------------------------ translation thread

#[derive(Default)]
struct MtQueue {
    finals: VecDeque<(Arc<Shared>, String)>,
    draft: Option<(Arc<Shared>, String)>,
}

struct Mt {
    q: Mutex<MtQueue>,
    cv: Condvar,
}

impl Mt {
    fn submit(&self, sh: &Arc<Shared>, text: String, is_final: bool) {
        let mut q = self.q.lock().unwrap();
        if is_final {
            if q.draft.as_ref().is_some_and(|(d, _)| d.id == sh.id) {
                q.draft = None;
            }
            q.finals.push_back((sh.clone(), text));
        } else {
            q.draft = Some((sh.clone(), text));
        }
        self.cv.notify_one();
    }

    fn run(&self, ctx: &Ctx) {
        loop {
            let ((sh, mut text), is_final) = {
                let mut q = self
                    .cv
                    .wait_while(self.q.lock().unwrap(), |q| q.finals.is_empty() && q.draft.is_none())
                    .unwrap();
                match q.finals.pop_front() {
                    Some(f) => (f, true),
                    None => (q.draft.take().unwrap(), false),
                }
            };
            if is_final {
                // The spoken-language check is usually done by now.
                let st = sh
                    .cv
                    .wait_timeout_while(sh.st.lock().unwrap(), Duration::from_secs(3), |s| !s.lang_ready)
                    .unwrap()
                    .0;
                let redo = st.engine == Some(Engine::Qwen) && st.final_engine == Some(Engine::Parakeet);
                let audio = if redo { st.final_audio.clone() } else { Vec::new() };
                drop(st);
                if let (true, Some(w)) = (redo, &ctx.qwen) {
                    // The check found a language Parakeet does not speak: redo this one with Qwen3-ASR.
                    let (t, _) = w.transcribe(&audio);
                    if !t.is_empty() {
                        text = t;
                    }
                }
            }
            if is_final && ctx.source() == "auto" {
                // The language check heard only the start of the caption ("Buenas tardes" came back
                // as English), or the language just changed. A long final transcript in a clearly
                // different language overrules it, and the next caption goes to the right model.
                if let Some(l) = langs::lang_from_text_sure(&text) {
                    let mut st = sh.st.lock().unwrap();
                    if st.lang.as_deref() != Some(l) {
                        log(format!(
                            "language: {} -> {l} from the final transcript",
                            st.lang.as_deref().unwrap_or("?")
                        ));
                        st.lang = Some(l.to_string());
                        // One vote, not a switch: Qwen3 sometimes writes Hindi in Latin letters.
                        ctx.vote(l);
                    }
                }
            }
            if is_final && sh.st.lock().unwrap().noise {
                log(format!("dropped {text:?}: the language check heard no words in it"));
                ctx.feed.write(&sh, "", Some(String::new()), true);
                continue;
            }
            let tgt = ctx.target();
            let (lang, newest) = {
                let st = sh.st.lock().unwrap();
                (st.lang.clone(), st.text.clone())
            };
            let src = lang.as_deref().and_then(nllb_code);
            let known = src.is_some() || !ctx.mt.needs_source(&tgt);
            let (mut original, out) = if src == Some(tgt.as_str()) || (!known && is_final) {
                (String::new(), Some(text.clone())) // already in the target language, or no way to translate
            } else if !known {
                (text.clone(), None) // language unknown yet: original only
            } else {
                match ctx.mt.translate(&text, src, &tgt) {
                    Ok(t) => (text.clone(), Some(t)),
                    Err(e) => {
                        log(format!("translate failed: {e}"));
                        (text.clone(), Some(text.clone()))
                    }
                }
            };
            if !is_final && !original.is_empty() && !newest.is_empty() {
                original = newest; // the source line shows the newest draft
            }
            ctx.feed.write(&sh, &original, out.clone(), is_final);
            if is_final {
                record(ctx, &sh, &text, out.as_deref().unwrap_or(""), &tgt);
                // Speak only real translations: audio already in the target language (including our
                // own voice, if capture ever hears it) is never read out again.
                if let Some(o) = out.as_ref().filter(|o| !original.is_empty() && **o != text) {
                    let audio = std::mem::take(&mut sh.st.lock().unwrap().final_audio);
                    ctx.speaker.offer(o, &tgt, &audio, |m: String| log(m));
                }
            }
        }
    }
}

fn record(ctx: &Ctx, sh: &Shared, text: &str, out: &str, tgt: &str) {
    let now = Instant::now();
    let st = sh.st.lock().unwrap();
    let (Some(onset), Some(end)) = (st.onset, st.end_wall) else {
        return;
    };
    let ms =
        |t: Option<Instant>, from: Instant| t.unwrap_or(now).saturating_duration_since(from).as_secs_f64() * 1000.0;
    let (fw, ft, fe) = (
        ms(st.first_shown, onset),
        ms(st.first_translated, onset),
        ms(Some(now), end),
    );
    log(format!(
        "[{}->{tgt} {:?}: words on screen {fw:.0} ms after speech start, translated {ft:.0} ms, final {fe:.0} ms after speech end] {text}  ->  {out}",
        st.lang.as_deref().unwrap_or("?"),
        st.engine.unwrap_or(Engine::Parakeet),
    ));
    drop(st);
    let mut s = ctx.stats.lock().unwrap();
    s.first_words.push(fw);
    s.first_translation.push(ft);
    s.final_after_end.push(fe);
}

// ------------------------------------------------------------------ language ID thread

fn lid_worker(ctx: Arc<Ctx>, jobs: mpsc::Receiver<(Arc<Shared>, Vec<f32>)>) {
    for (sh, samples) in jobs {
        let found = match (&ctx.lid, &ctx.qwen) {
            (Some(l), _) => l.detect(&samples),
            (None, Some(q)) => {
                let (text, lang) = q.transcribe(&samples);
                if text.is_empty() {
                    sh.st.lock().unwrap().noise = true;
                }
                Some(lang).filter(|l| !l.is_empty())
            }
            _ => None,
        };
        let found_any = found.is_some();
        let lang = match found {
            Some(l) => l,
            None => {
                let st = sh.st.lock().unwrap();
                st.lang
                    .clone()
                    .or_else(|| ctx.sticky.lock().unwrap().clone())
                    .unwrap_or_else(|| "en".into())
            }
        };
        // Parakeet can't make sense of it and the check names a language Parakeet doesn't speak:
        // that is a real switch (English to Hindi), so this caption already goes to Qwen3-ASR.
        let unsure = sh.st.lock().unwrap().parakeet_conf.is_some_and(|c| c < PARAKEET_LOST);
        let lang = if found_any && unsure && !parakeet_speaks(&lang) {
            ctx.switch_to(&lang)
        } else if found_any {
            ctx.vote(&lang)
        } else {
            lang
        };
        let engine = (!parakeet_speaks(&lang) && ctx.qwen.is_some()).then_some(Engine::Qwen);
        sh.set_lang(lang, engine);
    }
}

// ------------------------------------------------------------------ main loop

struct Loop<'a> {
    ctx: &'a Arc<Ctx>,
    buf: Vec<f32>,
    buf_start: i64,
    next_id: u64,
}

impl Loop<'_> {
    fn end(&self) -> i64 {
        self.buf_start + self.buf.len() as i64
    }

    fn clip(&self, a: i64, b: i64) -> &[f32] {
        let a = a.max(self.buf_start);
        let b = b.min(self.end()).max(a);
        &self.buf[(a - self.buf_start) as usize..(b - self.buf_start) as usize]
    }

    fn start_utt(&mut self, start: i64) -> Utt {
        self.next_id += 1;
        let ctx = self.ctx;
        let src = ctx.source();
        let fixed = src != "auto";
        let omni = src == "omni";
        let lang = if fixed {
            Some(src)
        } else {
            ctx.sticky.lock().unwrap().clone()
        };
        let parakeet_ok = lang.as_deref().map_or(true, parakeet_speaks);
        let engine = match (&ctx.parakeet, &ctx.qwen) {
            _ if omni && ctx.omni.is_some() => Engine::Omni,
            (Some(_), _) if parakeet_ok => Engine::Parakeet,
            (_, Some(_)) => Engine::Qwen,
            _ => Engine::Parakeet,
        };
        let st = UttState {
            lang: if fixed { lang.clone() } else { None },
            engine: Some(engine),
            lang_ready: fixed,
            ..Default::default()
        };
        Utt {
            sh: Arc::new(Shared {
                id: self.next_id,
                st: Mutex::new(st),
                cv: Condvar::new(),
            }),
            start,
            speech_start: start,
            guess: lang, // routing guess until the language check says otherwise
            lid_started: false,
            conf: None,
            text: String::new(),
            decoded_to: start,
            committed: Vec::new(),
            commit_idx: start,
            prev: Vec::new(),
        }
    }

    /// Parakeet on only the audio after the locked words, so drafts stay cheap however long the
    /// utterance gets.
    fn decode_parakeet(&self, u: &mut Utt, end: i64, is_final: bool) -> String {
        let t = &self.ctx.tune;
        let p = self.ctx.parakeet.as_ref().expect("parakeet engine without the model");
        // Decode with a little already-locked audio in front so the first new word is not cut,
        // then drop the words that belong to that context.
        let ctx = if u.committed.is_empty() {
            0
        } else {
            secs(t.ctx_s).min(u.commit_idx - u.start.max(self.buf_start)).max(0)
        };
        let win = self.clip(u.commit_idx - ctx, end);
        let ctx_s = ctx as f32 / SR as f32;
        let (words, conf) = p.words_conf(win);
        if conf.is_some() {
            u.conf = conf;
            u.sh.st.lock().unwrap().parakeet_conf = conf;
        }
        let mut words: Vec<TimedWord> = words.into_iter().map(|(w, ts)| (w, ts - ctx_s)).collect();
        if ctx > 0 {
            words.retain(|w| w.1 >= -0.08);
        }
        // The window can start inside the last locked word; drop a repeat of it.
        for k in [3, 2, 1] {
            if words.len() >= k
                && u.committed.len() >= k
                && words[..k]
                    .iter()
                    .map(|w| norm(&w.0))
                    .eq(u.committed[u.committed.len() - k..].iter().map(|w| norm(w)))
            {
                words.drain(..k);
                break;
            }
        }
        let mut cur: Vec<String> = words.iter().map(|w| w.0.clone()).collect();
        let win_new = win.len() as i64 - ctx;
        if !is_final && win_new > secs(t.commit_after_s) {
            let mut n = cur.iter().zip(&u.prev).take_while(|(a, b)| a == b).count();
            let limit = win_new as f32 / SR as f32 - t.hold_back_s;
            while n > 0 && words[n - 1].1 > limit {
                n -= 1;
            }
            if n > 0 && n < words.len() {
                u.committed.extend(cur.drain(..n));
                u.commit_idx += (words[n].1 * SR as f32).max(0.0) as i64;
            }
        }
        if cur.len() + 2 < u.prev.len() {
            // Parakeet sometimes returns nothing for a window that starts mid-sentence. Never let a
            // caption go backwards: keep the last draft, and for the final decode the whole utterance.
            if !is_final {
                return u.text.clone();
            }
            let all = p.words(self.clip(u.start, end));
            return clean(&all.iter().map(|w| w.0.as_str()).collect::<Vec<_>>().join(" "));
        }
        u.prev = cur.clone();
        let mut all = u.committed.clone();
        all.extend(cur);
        clean(&all.join(" "))
    }

    fn decode(&self, u: &mut Utt, end: i64, is_final: bool) -> String {
        if u.sh.engine() == Engine::Parakeet && self.ctx.parakeet.is_some() {
            return self.decode_parakeet(u, end, is_final);
        }
        if u.sh.engine() == Engine::Omni {
            return self
                .ctx
                .omni
                .as_ref()
                .map(|o| o.transcribe(self.clip(u.start, end)))
                .unwrap_or_default();
        }
        let Some(w) = &self.ctx.qwen else {
            return String::new();
        };
        let (text, lang) = w.transcribe(self.clip(u.start, end));
        // On a short gap or a breath Qwen3-ASR invents a few Chinese words ("技术了。" over Hindi,
        // with Hindi set by hand too). A short line in another script than the known language is
        // dropped; a real switch brings longer lines, which still count.
        let source = self.ctx.source();
        let known = match source.as_str() {
            "auto" => self.ctx.settled(),
            "omni" => None,
            s => Some(s.to_string()),
        };
        if invented_line(&text, known.as_deref()) {
            if std::env::var_os("SUBTEXT_DEBUG").is_some() {
                log(format!("ignored {text:?}: short line in the wrong script"));
            }
            return String::new();
        }
        if source == "auto" && !lang.is_empty() {
            // Drafts follow the current language; each final casts one vote.
            let lang = if is_final {
                self.ctx.vote(&lang)
            } else {
                self.ctx.sticky.lock().unwrap().clone().unwrap_or(lang)
            };
            let back = (self.ctx.parakeet.is_some() && parakeet_speaks(&lang)).then_some(Engine::Parakeet);
            u.sh.set_lang(lang, back);
        }
        text
    }

    /// Auto mode on Parakeet: identify the language in the background.
    fn maybe_lid(&self, u: &mut Utt, is_final: bool, jobs: &mpsc::Sender<(Arc<Shared>, Vec<f32>)>) {
        if u.lid_started || u.sh.engine() != Engine::Parakeet || self.ctx.source() != "auto" {
            return;
        }
        if !is_final && self.end() - u.start < secs(self.ctx.tune.lid_at_s) {
            return;
        }
        u.lid_started = true;
        // Same language as the last few captions and Parakeet is sure of what it heard: skip the
        // check, which costs a Qwen3-ASR decode per caption (it doubled translation lag on a
        // 4-core CPU). A switch to a language Parakeet doesn't speak makes it unsure (92% of English
        // lines pass, 4% of Hindi ones), so the next caption is checked.
        if let (Some(lang), Some(c)) = (self.ctx.settled(), u.conf) {
            if c > PARAKEET_SURE && parakeet_speaks(&lang) {
                u.sh.set_lang(lang, None);
                return;
            }
        }
        let _ = jobs.send((u.sh.clone(), self.clip(u.start, u.start + secs(3.0)).to_vec()));
    }

    fn use_guess(&self, u: &Utt) {
        if u.sh.engine() == Engine::Parakeet && self.ctx.source() == "auto" {
            let mut st = u.sh.st.lock().unwrap();
            if st.lang.is_none() {
                st.lang = u.guess.clone(); // replaced by the language check if it disagrees
            }
        }
    }
}

/// A short line in a script the known spoken language doesn't use: Qwen3-ASR inventing words.
fn invented_line(text: &str, lang: Option<&str>) -> bool {
    text.chars().filter(|c| c.is_alphanumeric()).count() < 10 && wrong_script(text, lang)
}

/// True when `text` is written in a script that `lang` does not use (Han under Hindi, say).
fn wrong_script(text: &str, lang: Option<&str>) -> bool {
    let (Some(lang), Some(seen)) = (lang, langs::lang_from_script(text)) else {
        return false;
    };
    let same = seen == lang
        || (lang == "ja" && seen == "zh") // kanji-only Japanese
        || (seen == "hi" && matches!(lang, "mr" | "ne"))
        || (seen == "ar" && matches!(lang, "fa" | "ur"));
    !same
}

struct Args {
    input: Input,
    report: Option<PathBuf>,
    target: Option<String>,
    source: Option<String>,
    /// Translate each line of a text file (English) and print per-sentence latency, then exit.
    bench_mt: Option<PathBuf>,
    /// Read final translations aloud (also `$SUBTEXT_HOME/speak` = on).
    speak: bool,
    /// Adds "speaker": TAG to every feed record (conversation mode: `--tag you`).
    tag: Option<String>,
    /// Synthesize this text to say.wav and exit.
    say: Option<String>,
}

fn parse_args() -> Result<Args> {
    let mut a = Args {
        input: Input::Capture { pid: None },
        report: None,
        target: None,
        source: None,
        bench_mt: None,
        speak: false,
        tag: None,
        say: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut val = || it.next().ok_or_else(|| anyhow::anyhow!("{arg} needs a value"));
        match arg.as_str() {
            "--replay" => a.input = Input::Replay(val()?.into()),
            "--stdin" => a.input = Input::Stdin,
            "--mic" => a.input = Input::Mic,
            "--tag" => a.tag = Some(val()?),
            "--pid" => {
                a.input = Input::Capture {
                    pid: Some(val()?.parse()?),
                }
            }
            "--report" => a.report = Some(val()?.into()),
            "--bench-mt" => a.bench_mt = Some(val()?.into()),
            "--target" => a.target = Some(val()?),
            "--speak" => a.speak = true,
            "--say" => a.say = Some(val()?),
            "--source" => a.source = Some(val()?),
            "-h" | "--help" => {
                println!(
                    "subtext-live [--replay talk.wav | --stdin | --mic | --pid N | N] [--target spa_Latn] [--source auto|en|..] [--report latency.json] [--speak] [--tag NAME]\n\n\
                     Captures system audio (or one process) and writes translated captions to $SUBTEXT_HOME/feed.jsonl.\n\
                     --replay plays a 16 kHz mono WAV at real-time speed to measure latency without capture.\n\
                     --mic captions the default microphone (macOS/Windows); $SUBTEXT_ID_BASE offsets caption ids; --tag adds \"speaker\" to feed records.\n\
                     --speak reads each final translation aloud with Kokoro (on-device); --say TEXT writes say.wav and exits."
                );
                std::process::exit(0);
            }
            n if n.parse::<u32>().is_ok() => a.input = Input::Capture { pid: n.parse().ok() },
            other => bail!("unknown argument {other} (see --help)"),
        }
    }
    Ok(a)
}

fn home_dir() -> PathBuf {
    let raw = std::env::var("SUBTEXT_HOME").unwrap_or_else(|_| "~/.subtext".into());
    match raw.strip_prefix("~/") {
        Some(rest) => PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(rest),
        None => PathBuf::from(raw),
    }
}

fn main() -> Result<()> {
    // A panic on any worker thread (translation, language check, voice) would leave the engine
    // half alive. Exit instead: the app restarts the engine.
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        default_hook(info);
        std::process::exit(101);
    }));
    let args = parse_args()?;
    let tune = Tuning::from_env();
    let home = home_dir();
    std::fs::create_dir_all(&home)?;
    let models = std::env::var("SUBTEXT_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| home.join("models"));
    if let Some(text) = &args.say {
        let tgt = args.target.as_deref().unwrap_or(DEFAULT_TARGET);
        return voice::say_to_wav(&models, text, tgt, Path::new("say.wav"), tune.mt_threads);
    }
    if let Some(path) = &args.bench_mt {
        return bench_mt(
            &models,
            path,
            args.target.as_deref().unwrap_or(DEFAULT_TARGET),
            tune.mt_threads,
        );
    }

    let t0 = Instant::now();
    let parakeet = match Parakeet::load(&models, tune.threads) {
        Ok(p) => Some(p),
        Err(e) => {
            log(format!(
                "Parakeet unavailable ({e}); using Qwen3-ASR for every language (slower)."
            ));
            None
        }
    };
    // Optional: Whisper tiny's language-ID head is cheaper than asking Qwen3-ASR. Without it, auto
    // mode asks Qwen3-ASR, which names the language as it transcribes.
    let lid_dir = std::env::var("SUBTEXT_LID_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| models.join("sherpa-onnx-whisper-tiny"));
    let lid = if lid_dir.exists() {
        LangId::load(&lid_dir, 1).ok()
    } else {
        None
    };
    let qwen = Qwen3Asr::load(&models, tune.threads)
        .map_err(|e| {
            log(format!(
                "Qwen3-ASR unavailable ({e}); only Parakeet's 25 languages will be captioned."
            ))
        })
        .ok();
    // Optional: Omnilingual ASR for the languages nothing else hears (Spoken language: Other).
    let omni = models
        .join(models::OMNI_DIR)
        .exists()
        .then(|| Omni::load(&models, tune.threads))
        .and_then(|r| r.map_err(|e| log(format!("Omnilingual ASR unavailable ({e})"))).ok());
    if parakeet.is_none() && qwen.is_none() {
        bail!("no speech model found in {} (run demo/live/setup.sh)", models.display());
    }
    let mt = Translate::load(&models, tune.mt_threads)?;
    let feed_path = std::env::var("SUBTEXT_FEED")
        .map(PathBuf::from)
        .unwrap_or_else(|_| home.join("feed.jsonl"));
    let ctx = Arc::new(Ctx {
        lang_file: std::env::var("SUBTEXT_LANG_FILE")
            .map(PathBuf::from)
            .unwrap_or_else(|_| home.join("target_lang")),
        src_file: std::env::var("SUBTEXT_SRC_FILE")
            .map(PathBuf::from)
            .unwrap_or_else(|_| home.join("source_lang")),
        fixed_target: args.target,
        fixed_source: args.source,
        parakeet,
        qwen,
        omni,
        lid,
        mt,
        feed: Feed::open(&feed_path, args.tag.clone())?,
        stats: Mutex::default(),
        sticky: Mutex::default(),
        challenger: Mutex::default(),
        agreed: Mutex::default(),
        speaker: voice::Speaker::new(&models, &home, tune.mt_threads, args.speak),
        tune,
    });
    let warm = ctx
        .mt
        .translate("Hello, how are you?", Some("eng_Latn"), &ctx.target())?;
    log(format!(
        "models ready in {} ms; translator says: {warm}",
        t0.elapsed().as_millis()
    ));
    ctx.feed.status("ready");

    let mt = Arc::new(Mt {
        q: Mutex::default(),
        cv: Condvar::new(),
    });
    {
        let (mt, ctx) = (mt.clone(), ctx.clone());
        thread::spawn(move || mt.run(&ctx));
    }
    let (lid_tx, lid_rx) = mpsc::channel();
    {
        let ctx = ctx.clone();
        thread::spawn(move || lid_worker(ctx, lid_rx));
    }

    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop = stop.clone();
        ctrlc::set_handler(move || stop.store(true, Ordering::SeqCst))?;
    }

    let vad = models::vad(&models, ctx.tune.min_silence_s, ctx.tune.max_utt_s)?;
    let system_capture = matches!(args.input, Input::Capture { pid: None });
    let mut audio = Audio::open(args.input)?;
    let mut e = Loop {
        ctx: &ctx,
        buf: Vec::new(),
        buf_start: 0,
        next_id: std::env::var("SUBTEXT_ID_BASE")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0),
    };
    let t = &ctx.tune;
    let pad = secs(t.pad_s);
    let mut utt: Option<Utt> = None;
    let mut last_end: i64 = 0; // absolute sample index where the last caption's audio ended
                               // Where the VAD first said "speech" for a caption not started yet. A slow decode can leave
                               // seconds of audio to catch up on; anchoring the caption here, not at the end of that audio,
                               // keeps its first words (Hindi captions lost the start of most sentences).
    let mut onset_at: Option<i64> = None;
    let mut draft_cost = 0.0f32; // smoothed seconds per draft decode
    let mut loud = false;
    let mut last_quiet_log: Option<Instant> = None;
    let listening_since = Instant::now();

    while !stop.load(Ordering::SeqCst) {
        let Some(samples) = audio.take(Duration::from_millis(50)) else {
            log("capture ended");
            break;
        };
        if samples.is_empty() {
            continue;
        }
        let mut samples = samples;
        if system_capture && ctx.speaker.gate && ctx.speaker.speaking() {
            samples.fill(0.0); // our own voice is playing: keep the timeline, drop the sound
        }
        e.buf.extend_from_slice(&samples);
        if e.buf.len() > 40 * SR {
            let cut = e.buf.len() - 30 * SR;
            e.buf.drain(..cut);
            e.buf_start += cut as i64;
        }
        let now_idx = e.end();

        let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        if !loud && peak > 0.01 {
            loud = true;
            ctx.feed.status("hearing");
        }
        // Silence right after starting is normal; say something only once it lasts.
        if !loud
            && listening_since.elapsed() > Duration::from_secs(5)
            && last_quiet_log.map_or(true, |t| t.elapsed() > Duration::from_secs(15))
        {
            last_quiet_log = Some(Instant::now());
            log("silent audio. If it never changes, allow System Audio Recording for this app in System Settings › Privacy & Security.");
            ctx.feed.status("silent");
        }

        // Feed the VAD 50 ms at a time so "speech already resumed" below means the pause really was
        // short, even when a slow decode let seconds of audio pile up (that used to merge captions in
        // different languages into one).
        let mut chunk_end = now_idx - samples.len() as i64;
        for chunk in samples.chunks(SR / 20) {
            vad.accept_waveform(chunk);
            chunk_end += chunk.len() as i64;

            // Finished segments: commit the caption.
            while let Some(seg) = vad.front() {
                let (seg_start, seg_len) = (seg.start(), seg.samples().len() as i64);
                let seg_end = seg_start + seg_len;
                vad.pop();
                if let Some(u) = &utt {
                    if vad.detected() && seg_end - u.start < secs(2.0 * t.max_utt_s) {
                        continue; // speech already resumed after a short pause: keep this caption growing
                    }
                }
                let mut u = match utt.take() {
                    Some(u) => u,
                    None => {
                        let mut u = e.start_utt(seg_start - pad);
                        u.speech_start = seg_start;
                        u
                    }
                };
                e.maybe_lid(&mut u, true, &lid_tx);
                e.use_guess(&u);
                {
                    let mut st = u.sh.st.lock().unwrap();
                    st.final_audio = e.clip(seg_start - pad, seg_end + pad).to_vec();
                    st.final_engine = st.engine;
                    st.onset = Some(audio.wall_at(u.speech_start));
                    st.end_wall = Some(audio.wall_at(seg_end));
                }
                let (text, covered) = if u.sh.engine() == Engine::Parakeet
                    && !u.text.is_empty()
                    && u.decoded_to >= seg_end + secs(0.25)
                {
                    // The last draft already heard all of it: commit without decoding again. It may have
                    // heard a little past the pause too, so the next caption starts after it.
                    (u.text.clone(), u.decoded_to)
                } else {
                    let text = e.decode(&mut u, seg_end + pad, true);
                    (text, seg_end.max(u.commit_idx))
                };
                last_end = covered;
                if vad.detected() {
                    utt = Some(e.start_utt(covered)); // forced split of a long run of speech
                }
                if text.is_empty() {
                    if !u.text.is_empty() {
                        ctx.feed.write(&u.sh, "", Some(String::new()), true); // drafts turned out to be noise
                    }
                    continue;
                }
                u.sh.st.lock().unwrap().text = text.clone();
                ctx.feed.write(&u.sh, &text, None, false);
                mt.submit(&u.sh, text, true);
            }
            if utt.is_some() || !vad.detected() {
                onset_at = None;
            } else if onset_at.is_none() {
                onset_at = Some(chunk_end);
            }
        }

        // Speech in progress: draft it every DECODE_MS of new audio, but only while keeping up with
        // real time. More than half a second of audio waiting means decoding is behind (a slow
        // machine, or Qwen3 on a long caption): drafts would only push the finals further back.
        let behind = samples.len() > SR / 2;
        if behind && std::env::var_os("SUBTEXT_DEBUG").is_some() {
            log(format!("behind by {} ms: skipping drafts", samples.len() * 1000 / SR));
        }
        if vad.detected() && !behind {
            if utt.is_none() {
                // Silero needs min_speech_duration to fire; start a little before that, but never
                // leave a gap after a caption that was just cut (long speech is split without a pause).
                let anchor = onset_at.take().unwrap_or(now_idx);
                let mut start = e.buf_start.max(anchor - secs(0.2 + 0.1 + t.pad_s));
                if (0..secs(0.5)).contains(&(start - last_end)) {
                    start = last_end;
                }
                utt = Some(e.start_utt(start));
            }
            let u = utt.as_mut().unwrap();
            e.maybe_lid(u, false, &lid_tx);
            // Back off when decoding is slow so drafts never starve the final or translation, but
            // never before the first words of a caption are on screen: that wait is the latency people see.
            // (Qwen3-ASR re-decodes the whole utterance each time, but the first draft is short.)
            // Qwen3-ASR invents Chinese from a fraction of a second of audio ("过去。"), so its first
            // draft waits for one second of speech.
            let qwen = u.sh.engine() == Engine::Qwen;
            let every = if u.text.is_empty() {
                if qwen {
                    t.qwen_first_s.max(t.decode_s)
                } else {
                    t.decode_s
                }
            } else if qwen {
                // Qwen3-ASR re-decodes the whole caption, and on a Mac it can't keep up with drafts
                // every 2x their cost (4 s behind on Hindi): leave the CPU to the final and translation.
                t.decode_s.max(3.0 * draft_cost)
            } else {
                t.decode_s.max(2.0 * draft_cost)
            };
            if now_idx - u.decoded_to >= secs(every) {
                u.decoded_to = now_idx;
                e.use_guess(u);
                let t0 = Instant::now();
                let text = e.decode(u, now_idx, false);
                if std::env::var_os("SUBTEXT_DEBUG").is_some() {
                    log(format!(
                        "draft #{} audio {:.2}s since start, decode {} ms, text {:?}",
                        u.sh.id,
                        (now_idx - u.start) as f32 / SR as f32,
                        t0.elapsed().as_millis(),
                        text
                    ));
                }
                // From under a second of audio Qwen3-ASR sometimes invents a word in another script
                // ("过去。" over Hindi): a first draft in the wrong script waits for more audio.
                let expected = u.sh.st.lock().unwrap().lang.clone().or_else(|| u.guess.clone());
                let invented = qwen && u.text.is_empty() && wrong_script(&text, expected.as_deref());
                if !text.is_empty() && text != u.text && !invented {
                    u.text = text.clone();
                    u.sh.st.lock().unwrap().text = text.clone();
                    ctx.feed.write(&u.sh, &text, None, false); // source words now, translation catches up
                    mt.submit(&u.sh, text, false);
                }
                draft_cost = 0.7 * draft_cost + 0.3 * t0.elapsed().as_secs_f32();
            }
        }
    }

    // Let the last translation land.
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        let q = mt.q.lock().unwrap();
        if q.finals.is_empty() && q.draft.is_none() {
            break;
        }
        drop(q);
        thread::sleep(Duration::from_millis(50));
    }
    thread::sleep(Duration::from_millis(500));
    let s = ctx.stats.lock().unwrap();
    if !s.first_words.is_empty() {
        log(format!(
            "latency over {} utterances (p50 / p95): first words {:.0} ms / {:.0} ms, first translation {:.0} ms / {:.0} ms, final after speech end {:.0} ms / {:.0} ms",
            s.first_words.len(),
            pct(&s.first_words, 50.0),
            pct(&s.first_words, 95.0),
            pct(&s.first_translation, 50.0),
            pct(&s.first_translation, 95.0),
            pct(&s.final_after_end, 50.0),
            pct(&s.final_after_end, 95.0),
        ));
    }
    if let Some(path) = args.report {
        let block = |xs: &[f64]| serde_json::json!({"p50_ms": pct(xs, 50.0).round(), "p95_ms": pct(xs, 95.0).round(), "all_ms": xs.iter().map(|x| x.round()).collect::<Vec<_>>()});
        let rep = serde_json::json!({
            "engine": "subtext-live (rust)",
            "utterances": s.first_words.len(),
            "first_words": block(&s.first_words),
            "first_translation": block(&s.first_translation),
            "final_after_speech_end": block(&s.final_after_end),
        });
        std::fs::write(path, serde_json::to_string_pretty(&rep)?)?;
    }
    Ok(())
}

/// Translation alone: per-sentence latency for each line of `path`, English to `tgt`.
fn bench_mt(models: &Path, path: &Path, tgt: &str, threads: usize) -> Result<()> {
    let mt = Translate::load(models, threads)?;
    mt.translate("Hello, how are you?", Some("eng_Latn"), tgt)?;
    let mut ms = Vec::new();
    for line in std::fs::read_to_string(path)?.lines().filter(|l| !l.trim().is_empty()) {
        let t = Instant::now();
        let out = mt.translate(line, Some("eng_Latn"), tgt)?;
        ms.push(t.elapsed().as_secs_f64() * 1000.0);
        eprintln!("{:6.0} ms  {out}", ms.last().unwrap());
    }
    println!(
        "translation over {} lines: p50 {:.0} ms, p95 {:.0} ms",
        ms.len(),
        pct(&ms, 50.0),
        pct(&ms, 95.0)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn wrong_script_drafts() {
        use super::wrong_script;
        assert!(wrong_script("过去。", Some("hi")));
        assert!(!wrong_script("नमस्ते", Some("hi")));
        assert!(!wrong_script("日本", Some("ja")));
        assert!(!wrong_script("hello", Some("hi")));
        assert!(!wrong_script("过去。", None));
    }

    #[test]
    fn invented_lines() {
        use super::invented_line;
        assert!(invented_line("技术了。", Some("hi")));
        assert!(invented_line("技术呢，就来嗯。", Some("en")));
        assert!(!invented_line("技术了。", None));
        assert!(!invented_line("技术了。", Some("zh")));
        assert!(!invented_line("我们今天要讨论的是一个非常重要的技术问题。", Some("en")));
    }

    use super::pct;

    #[test]
    fn percentiles() {
        let xs = [5.0, 1.0, 3.0, 2.0, 4.0];
        assert_eq!(pct(&xs, 50.0), 3.0);
        assert_eq!(pct(&xs, 95.0), 5.0);
        assert!(pct(&[], 50.0).is_nan());
    }
}
