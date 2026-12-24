//! First-run model download into `$SUBTEXT_MODELS` (default `~/.subtext/models`).
//! Everything is fetched to a `.part` path and renamed once complete, so an
//! interrupted download never looks like a finished model.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

const ASR_REL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models";
const HYMT_URL: &str = "https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF/resolve/main/Hy-MT2-1.8B-Q4_K_M.gguf";

pub enum Kind {
    /// `.tar.bz2` that unpacks to a directory with the same name.
    Archive,
    File,
}

pub struct Model {
    pub kind: Kind,
    /// Path under the models dir: a directory name for archives, a file path for files.
    pub rel: &'static str,
    pub url: String,
}

pub fn catalog() -> Vec<Model> {
    let archive = |name: &'static str| Model {
        kind: Kind::Archive,
        rel: name,
        url: format!("{ASR_REL}/{name}.tar.bz2"),
    };
    vec![
        archive("sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"),
        archive("sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"),
        Model {
            kind: Kind::File,
            rel: "silero_vad.onnx",
            url: format!("{ASR_REL}/silero_vad.onnx"),
        },
        Model {
            kind: Kind::File,
            rel: "hymt2/Hy-MT2-1.8B-Q4_K_M.gguf",
            url: HYMT_URL.to_string(),
        },
    ]
}

impl Model {
    pub fn is_present(&self, dir: &Path) -> bool {
        let p = dir.join(self.rel);
        match self.kind {
            Kind::Archive => fs::read_dir(&p).map(|mut d| d.next().is_some()).unwrap_or(false),
            Kind::File => fs::metadata(&p).map(|m| m.len() > 0).unwrap_or(false),
        }
    }
}

const NLLB_REPO: &str = "https://huggingface.co/JustFrederik/nllb-200-distilled-600M-ct2-int8/resolve/main";
const NLLB_TOKENIZER: &str = "https://huggingface.co/facebook/nllb-200-distilled-600M/resolve/main/tokenizer.json";

/// Marker in the models dir: the user picked a language only NLLB-200 translates into.
pub const WANT_NLLB: &str = ".want-nllb";

/// NLLB-200 600M (int8, about 620 MB): the optional pack for target languages Hy-MT2 lacks.
pub fn nllb_pack() -> Vec<Model> {
    let file = |name: &'static str, url: String| Model {
        kind: Kind::File,
        rel: name,
        url,
    };
    vec![
        file("nllb-600m-ct2/config.json", format!("{NLLB_REPO}/config.json")),
        file(
            "nllb-600m-ct2/shared_vocabulary.txt",
            format!("{NLLB_REPO}/shared_vocabulary.txt"),
        ),
        file("nllb-600m-ct2/tokenizer.json", NLLB_TOKENIZER.to_string()),
        file("nllb-600m-ct2/model.bin", format!("{NLLB_REPO}/model.bin")),
    ]
}

pub fn nllb_present(dir: &Path) -> bool {
    nllb_pack().iter().all(|m| m.is_present(dir))
}

/// Marker in the models dir: the user picked "Other language" as the spoken language.
pub const WANT_OMNI: &str = ".want-omni";

/// Meta's Omnilingual ASR (300M CTC, int8, about 360 MB): hears 1,600+ languages.
pub fn omni_model() -> Model {
    let name = "sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12";
    Model {
        kind: Kind::Archive,
        rel: name,
        url: format!("{ASR_REL}/{name}.tar.bz2"),
    }
}

/// Marker in the models dir: the user turned on "Voice like the speaker".
pub const WANT_POCKET: &str = ".want-pocket";

/// Kyutai's Pocket TTS (100M, int8, about 190 MB): English in a voice cloned from the speaker.
pub fn pocket_model() -> Model {
    let name = "sherpa-onnx-pocket-tts-int8-2026-01-26";
    Model {
        kind: Kind::Archive,
        rel: name,
        url: format!("https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/{name}.tar.bz2"),
    }
}

pub fn missing(dir: &Path) -> Vec<Model> {
    let mut all = catalog();
    if dir.join(WANT_NLLB).exists() {
        all.extend(nllb_pack());
    }
    if dir.join(WANT_OMNI).exists() {
        all.push(omni_model());
    }
    if dir.join(WANT_POCKET).exists() {
        all.push(pocket_model());
    }
    all.into_iter().filter(|m| !m.is_present(dir)).collect()
}

fn part_path(p: &Path) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(".part");
    PathBuf::from(s)
}

/// Counts bytes read and reports a percentage (0..=100) when it changes.
struct Progress<R, F: FnMut(u8)> {
    inner: R,
    total: Option<u64>,
    done: u64,
    last: u8,
    report: F,
}

impl<R: Read, F: FnMut(u8)> Read for Progress<R, F> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.done += n as u64;
        if let Some(t) = self.total.filter(|t| *t > 0) {
            let pct = (self.done.saturating_mul(100) / t).min(100) as u8;
            if pct != self.last {
                self.last = pct;
                (self.report)(pct);
            }
        }
        Ok(n)
    }
}

fn download(url: &str, dest: &Path, report: impl FnMut(u8)) -> Result<(), String> {
    let resp = ureq::get(url).call().map_err(|e| format!("download failed: {e}"))?;
    let total = resp.header("Content-Length").and_then(|v| v.parse().ok());
    let mut src = Progress {
        inner: resp.into_reader(),
        total,
        done: 0,
        last: 255,
        report,
    };
    let mut out = File::create(dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    let n = io::copy(&mut src, &mut out).map_err(|e| format!("download interrupted: {e}"))?;
    out.flush().map_err(|e| e.to_string())?;
    // A dropped connection can end the body early without an error: never keep a short file.
    if let Some(t) = total.filter(|t| *t != n) {
        return Err(format!(
            "download incomplete ({n} of {t} bytes); it will retry next start"
        ));
    }
    Ok(())
}

/// Qwen3-ASR (about 950 MB) is only for Chinese, Japanese, Korean, Hindi and other languages
/// Parakeet doesn't speak. On a first run it downloads after captions have started.
pub const LATER: &str = "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25";

/// Parakeet's languages (ISO 639-1): with one of these, or auto-detect, Qwen3-ASR can wait.
const PARAKEET: [&str; 25] = [
    "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt", "mt", "pl", "pt", "ro",
    "sk", "sl", "es", "sv", "ru", "uk",
];

/// True when captions can start before Qwen3-ASR is downloaded.
pub fn can_defer(source: &str) -> bool {
    matches!(source, "auto" | "omni") || PARAKEET.contains(&source)
}

/// True while a model that downloads after captions start is still missing.
pub fn later_missing(dir: &Path) -> bool {
    missing(dir).iter().any(|m| m.rel == LATER)
}

/// Downloads every missing model. `status` gets human-readable progress lines.
pub fn ensure(dir: &Path, status: &dyn Fn(String)) -> Result<(), String> {
    ensure_where(dir, status, |_| true)
}

/// Downloads the missing models except the ones that can wait (`LATER`).
pub fn ensure_now(dir: &Path, status: &dyn Fn(String)) -> Result<(), String> {
    ensure_where(dir, status, |m| m.rel != LATER)
}

fn ensure_where(dir: &Path, status: &dyn Fn(String), want: impl Fn(&Model) -> bool) -> Result<(), String> {
    // One download at a time, even if the user stops and restarts mid-download.
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let todo: Vec<Model> = missing(dir).into_iter().filter(|m| want(m)).collect();
    let n = todo.len();
    for (i, m) in todo.iter().enumerate() {
        let label = |pct: u8| format!("Downloading models {}/{} {pct}%", i + 1, n);
        status(label(0));
        let dest = dir.join(m.rel);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        match m.kind {
            Kind::File => {
                let part = part_path(&dest);
                download(&m.url, &part, |p| status(label(p)))?;
                fs::rename(&part, &dest).map_err(|e| e.to_string())?;
            }
            Kind::Archive => {
                let part = part_path(&dir.join(format!("{}.tar.bz2", m.rel)));
                download(&m.url, &part, |p| status(label(p)))?;
                status(format!("Unpacking models {}/{}", i + 1, n));
                let tmp = dir.join(format!("{}.extracting", m.rel));
                let _ = fs::remove_dir_all(&tmp);
                fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
                let f = File::open(&part).map_err(|e| e.to_string())?;
                tar::Archive::new(bzip2::read::BzDecoder::new(f))
                    .unpack(&tmp)
                    .map_err(|e| format!("unpack failed: {e}"))?;
                // The archive holds a top-level directory named like the model.
                let inner = tmp.join(m.rel);
                let _ = fs::remove_dir_all(&dest);
                fs::rename(&inner, &dest).map_err(|e| format!("unexpected archive layout: {e}"))?;
                let _ = fs::remove_dir_all(&tmp);
                let _ = fs::remove_file(&part);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_can_wait_for_european_or_auto() {
        assert!(can_defer("auto"));
        assert!(can_defer("es"));
        assert!(!can_defer("ja"));
        assert!(!can_defer("hi"));
        assert!(catalog().iter().any(|m| m.rel == LATER));
    }

    #[test]
    fn missing_detects_empty_and_present() {
        let dir = std::env::temp_dir().join(format!("subtext-models-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        assert_eq!(missing(&dir).len(), 4);
        fs::write(dir.join("silero_vad.onnx"), b"x").unwrap();
        fs::create_dir_all(dir.join("sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")).unwrap();
        // empty archive dir still counts as missing
        assert_eq!(missing(&dir).len(), 3);
        fs::write(dir.join("sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/tokens.txt"), b"x").unwrap();
        assert_eq!(missing(&dir).len(), 3 - 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn progress_reports_percent() {
        let data = vec![0u8; 1000];
        let mut seen = Vec::new();
        let mut p = Progress {
            inner: &data[..],
            total: Some(1000),
            done: 0,
            last: 255,
            report: |x| seen.push(x),
        };
        let mut sink = Vec::new();
        io::copy(&mut p, &mut sink).unwrap();
        let Progress { report, .. } = p;
        let _ = report;
        assert_eq!(seen.last(), Some(&100));
    }
}
