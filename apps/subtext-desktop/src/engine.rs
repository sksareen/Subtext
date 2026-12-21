//! Runs `subtext-live` as a child process and keeps its status for the menu.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use crate::models;

pub struct Paths {
    pub home: PathBuf,
    pub models: PathBuf,
}

impl Paths {
    pub fn from_env() -> Self {
        let home = std::env::var_os("SUBTEXT_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap_or_else(|| ".".into())).join(".subtext"));
        let models = std::env::var_os("SUBTEXT_MODELS")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join("models"));
        Self { home, models }
    }
}

/// Where to find `subtext-live`: next to this executable (app bundle:
/// Contents/MacOS), else `target/release` (dev builds).
pub fn find_engine() -> Option<PathBuf> {
    let name = if cfg!(windows) {
        "subtext-live.exe"
    } else {
        "subtext-live"
    };
    let mut dirs = Vec::new();
    if let Some(d) = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(Path::to_path_buf))
    {
        dirs.push(d.clone());
        dirs.push(d.join("../release"));
    }
    dirs.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/release"));
    dirs.into_iter()
        .map(|d| d.join(name))
        .find(|p| p.is_file() && sibling_ok(p))
}

/// The engine spawns `subtext-hymt` from its own directory.
fn sibling_ok(engine: &Path) -> bool {
    engine
        .parent()
        .map(|d| {
            d.join(if cfg!(windows) {
                "subtext-hymt.exe"
            } else {
                "subtext-hymt"
            })
            .is_file()
        })
        .unwrap_or(false)
}

#[derive(Clone, Debug, PartialEq)]
pub enum Status {
    Stopped,
    Downloading(String),
    Listening,
    Error(String),
}

impl Status {
    pub fn label(&self) -> String {
        match self {
            Status::Stopped => "Stopped".into(),
            Status::Downloading(s) => s.clone(),
            Status::Listening => "Listening".into(),
            Status::Error(e) => format!("Error: {e}"),
        }
    }
}

/// What one engine process runs: extra command-line arguments and environment, and its log file.
/// The default is the system-audio captioner; conversation mode adds a microphone one.
#[derive(Clone)]
pub struct Spec {
    args: Arc<dyn Fn() -> Vec<String> + Send + Sync>,
    envs: Vec<(String, String)>,
    log: &'static str,
}

impl Spec {
    /// `subtext-live --mic --target <their language> --speak --tag you`, ids offset so both
    /// engines can append to one feed.
    pub fn mic(their_lang: impl Fn() -> String + Send + Sync + 'static) -> Self {
        Self {
            args: Arc::new(move || {
                ["--mic", "--target", &their_lang(), "--speak", "--tag", "you"]
                    .map(String::from)
                    .to_vec()
            }),
            envs: vec![("SUBTEXT_ID_BASE".into(), MIC_ID_BASE.to_string())],
            log: "engine-mic.log",
        }
    }
}

impl Default for Spec {
    fn default() -> Self {
        Self {
            args: Arc::new(Vec::new),
            envs: Vec::new(),
            log: "engine.log",
        }
    }
}

pub const MIC_ID_BASE: u64 = 1_000_000_000;

struct Inner {
    status: Status,
    child: Option<Child>,
    /// Bumped on every start/stop so stale worker threads give up.
    generation: u64,
    /// When the engine last restarted itself after dying.
    restarts: Vec<std::time::Instant>,
}

#[derive(Clone)]
pub struct Engine {
    inner: Arc<Mutex<Inner>>,
    paths: Arc<Paths>,
    spec: Spec,
    on_status: Arc<dyn Fn(&Status) + Send + Sync>,
}

impl Engine {
    pub fn new(paths: Paths, on_status: impl Fn(&Status) + Send + Sync + 'static) -> Self {
        Self::with_spec(paths, Spec::default(), on_status)
    }

    pub fn with_spec(paths: Paths, spec: Spec, on_status: impl Fn(&Status) + Send + Sync + 'static) -> Self {
        Self {
            spec,
            inner: Arc::new(Mutex::new(Inner {
                status: Status::Stopped,
                child: None,
                generation: 0,
                restarts: Vec::new(),
            })),
            paths: Arc::new(paths),
            on_status: Arc::new(on_status),
        }
    }

    fn set(&self, gen: u64, status: Status) -> bool {
        let mut g = self.inner.lock().unwrap();
        if g.generation != gen {
            return false;
        }
        g.status = status.clone();
        drop(g);
        (self.on_status)(&status);
        true
    }

    pub fn is_active(&self) -> bool {
        matches!(
            self.inner.lock().unwrap().status,
            Status::Downloading(_) | Status::Listening
        )
    }

    /// Downloads missing models, then spawns the engine. Returns immediately.
    pub fn start(&self) {
        if self.is_active() {
            return;
        }
        let gen = {
            let mut g = self.inner.lock().unwrap();
            g.generation += 1;
            g.generation
        };
        let me = self.clone();
        thread::spawn(move || me.run(gen));
    }

    fn run(&self, gen: u64) {
        if !self.set(gen, Status::Downloading("Checking models".into())) {
            return;
        }
        let report = |s: String| {
            self.set(gen, Status::Downloading(s));
        };
        // First run: start captioning as soon as the European speech model and the translator are
        // here, and fetch Qwen3-ASR (Asian languages, Hindi) in the background, unless the spoken
        // language is pinned to one that needs it.
        let source = fs::read_to_string(self.paths.home.join("source_lang"))
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "auto".into());
        let defer = models::can_defer(&source) && models::later_missing(&self.paths.models);
        let got = if defer {
            models::ensure_now(&self.paths.models, &report)
        } else {
            models::ensure(&self.paths.models, &report)
        };
        if let Err(e) = got {
            self.set(gen, Status::Error(e));
            return;
        }
        let Some(exe) = find_engine() else {
            self.set(gen, Status::Error("subtext-live not found next to the app".into()));
            return;
        };
        match self.spawn(&exe) {
            Ok(child) => {
                let mut g = self.inner.lock().unwrap();
                if g.generation != gen {
                    drop(g);
                    kill_child(child);
                    return;
                }
                g.child = Some(child);
                g.status = Status::Listening;
                drop(g);
                (self.on_status)(&Status::Listening);
                if defer {
                    let me = self.clone();
                    thread::spawn(move || me.fetch_later(gen));
                }
                self.watch(gen);
            }
            Err(e) => {
                self.set(gen, Status::Error(e));
            }
        }
    }

    /// Downloads the models captions didn't wait for, then restarts the engine so it uses them.
    fn fetch_later(&self, gen: u64) {
        let quiet = |_: String| {};
        match models::ensure(&self.paths.models, &quiet) {
            Ok(()) => {
                if self.inner.lock().unwrap().generation == gen && self.is_active() {
                    self.stop();
                    self.start();
                }
            }
            Err(e) => eprintln!("background model download failed ({e}); it will retry next start"),
        }
    }

    fn spawn(&self, exe: &Path) -> Result<Child, String> {
        let p = &self.paths;
        fs::create_dir_all(&p.home).map_err(|e| format!("{}: {e}", p.home.display()))?;
        let _ = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p.home.join("feed.jsonl"));
        for (f, default) in [("target_lang", "spa_Latn"), ("source_lang", "auto")] {
            let path = p.home.join(f);
            if fs::read_to_string(&path).map(|s| s.trim().is_empty()).unwrap_or(true) {
                let _ = fs::write(&path, default);
            }
        }
        let log = File::create(p.home.join(self.spec.log)).map_err(|e| e.to_string())?;
        let log2 = log.try_clone().map_err(|e| e.to_string())?;
        let mut cmd = Command::new(exe);
        cmd.env("SUBTEXT_HOME", &p.home)
            .env("SUBTEXT_MODELS", &p.models)
            .args((self.spec.args)())
            .envs(self.spec.envs.iter().map(|(k, v)| (k, v)))
            .stdin(Stdio::null())
            .stdout(log)
            .stderr(log2);
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0); // own group, so stopping also reaches subtext-hymt
        }
        cmd.spawn()
            .map_err(|e| format!("could not start {}: {e}", exe.display()))
    }

    /// Polls the child; reports an error if it dies on its own.
    fn watch(&self, gen: u64) {
        loop {
            thread::sleep(Duration::from_millis(500));
            let mut g = self.inner.lock().unwrap();
            if g.generation != gen {
                return;
            }
            let Some(child) = g.child.as_mut() else { return };
            match child.try_wait() {
                Ok(None) => {}
                Ok(Some(st)) => {
                    g.child = None;
                    // It died on its own (audio device change, a crash): start it again, up to
                    // three times a minute, before showing an error.
                    let now = std::time::Instant::now();
                    g.restarts.retain(|t| now.duration_since(*t) < Duration::from_secs(60));
                    if g.restarts.len() < 3 {
                        g.restarts.push(now);
                        drop(g);
                        self.set(gen, Status::Downloading(format!("Restarting ({st})")));
                        thread::sleep(Duration::from_secs(1));
                        let me = self.clone();
                        thread::spawn(move || me.run(gen));
                        return;
                    }
                    drop(g);
                    let tail = log_tail(&self.paths.home.join(self.spec.log));
                    let msg = match tail {
                        Some(t) => format!("engine exited ({st}): {t}"),
                        None => format!("engine exited ({st})"),
                    };
                    self.set(gen, Status::Error(msg));
                    return;
                }
                Err(e) => {
                    drop(g);
                    self.set(gen, Status::Error(e.to_string()));
                    return;
                }
            }
        }
    }

    pub fn stop(&self) {
        let (child, status) = {
            let mut g = self.inner.lock().unwrap();
            g.generation += 1;
            g.status = Status::Stopped;
            (g.child.take(), g.status.clone())
        };
        if let Some(c) = child {
            kill_child(c);
        }
        (self.on_status)(&status);
    }
}

fn log_tail(path: &Path) -> Option<String> {
    let s = fs::read_to_string(path).ok()?;
    let line = s.lines().rev().find(|l| !l.trim().is_empty())?;
    Some(line.chars().take(120).collect())
}

fn kill_child(mut c: Child) {
    #[cfg(unix)]
    {
        // Negative pid = the whole process group (engine + subtext-hymt).
        unsafe {
            libc::kill(-(c.id() as i32), libc::SIGTERM);
        }
        for _ in 0..20 {
            if matches!(c.try_wait(), Ok(Some(_))) {
                return;
            }
            thread::sleep(Duration::from_millis(100));
        }
        unsafe {
            libc::kill(-(c.id() as i32), libc::SIGKILL);
        }
    }
    let _ = c.kill();
    let _ = c.wait();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_labels() {
        assert_eq!(Status::Listening.label(), "Listening");
        assert_eq!(Status::Error("x".into()).label(), "Error: x");
        assert_eq!(
            Status::Downloading("Downloading models 1/4 40%".into()).label(),
            "Downloading models 1/4 40%"
        );
    }

    #[test]
    fn engine_needs_hymt_sibling() {
        let dir = std::env::temp_dir().join(format!("subtext-eng-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let live = dir.join("subtext-live");
        fs::write(&live, b"").unwrap();
        assert!(!sibling_ok(&live));
        let hymt = if cfg!(windows) {
            "subtext-hymt.exe"
        } else {
            "subtext-hymt"
        };
        fs::write(dir.join(hymt), b"").unwrap();
        assert!(sibling_ok(&live));
        let _ = fs::remove_dir_all(&dir);
    }
}
