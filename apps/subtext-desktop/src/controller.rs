//! Owns the overlay state, the demo pipeline thread and the frame ticker.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use subtext_core::{Caption, CaptionSink, Error, Pipeline, Result};
use subtext_fakes::demo_stages_with_sink;
use subtext_overlay_model::{Frame, OverlayOptions, OverlayState};
use tauri::{AppHandle, Emitter};

const PHRASES: [&[&str]; 3] = [
    &["hello", "my", "friend", "how", "are", "you", "today"],
    &["good", "morning", "welcome", "to", "the", "meeting", "everyone"],
    &["thank", "you", "for", "your", "time", "and", "your", "work"],
];

pub struct Controller {
    app: AppHandle,
    shared: Arc<Shared>,
}

struct Shared {
    state: Mutex<OverlayState>,
    last_frame: Mutex<Option<Frame>>,
    started: Instant,
    running: AtomicBool,
    /// Bumped on every start/stop so stale pipeline threads exit.
    generation: AtomicU64,
    window_width: Mutex<f32>,
    /// What the caption window says while there is nothing to caption yet, and whether it stays
    /// up once captions have appeared (errors do; "listening" does not).
    hint: Mutex<Option<(String, bool)>>,
    captioned: AtomicBool,
}

impl Shared {
    fn now(&self) -> Duration {
        self.started.elapsed()
    }

    /// Emits the current frame if it changed since the last emit.
    fn emit(&self, app: &AppHandle) {
        let frame = self.state.lock().unwrap().frame(self.now());
        let mut last = self.last_frame.lock().unwrap();
        if last.as_ref() != Some(&frame) {
            let _ = app.emit("frame", &frame);
            *last = Some(frame);
        }
    }
}

/// Characters per line for a window width and caption size key.
fn max_chars(width: f32, size: &str) -> f32 {
    let px = match size {
        "s" => 22.0,
        "l" => 36.0,
        _ => 28.0,
    };
    ((width - 80.0) / (px * 0.55)).max(10.0)
}

impl Controller {
    pub fn new(app: AppHandle, window_width: f64) -> Self {
        let mut state = OverlayState::new(OverlayOptions::default());
        state.set_max_width(max_chars(window_width as f32, "m"));
        let shared = Arc::new(Shared {
            state: Mutex::new(state),
            last_frame: Mutex::new(None),
            started: Instant::now(),
            running: AtomicBool::new(false),
            generation: AtomicU64::new(0),
            window_width: Mutex::new(window_width as f32),
            hint: Mutex::new(None),
            captioned: AtomicBool::new(false),
        });
        // Ticker: fades and hiding depend on time, not only on new captions.
        let (t_app, t_shared) = (app.clone(), shared.clone());
        thread::spawn(move || loop {
            t_shared.emit(&t_app);
            thread::sleep(Duration::from_millis(50));
        });
        Self { app, shared }
    }

    pub fn start(&self) {
        let gen = self.shared.generation.fetch_add(1, Ordering::SeqCst) + 1;
        self.shared.running.store(true, Ordering::SeqCst);
        let (app, shared) = (self.app.clone(), self.shared.clone());
        if let Ok(path) = std::env::var("SUBTEXT_FEED") {
            thread::spawn(move || run_feed(app, shared, gen, path));
        } else {
            thread::spawn(move || run_demo(app, shared, gen));
        }
    }

    /// Explains the engine's state in the caption window until the first caption shows.
    pub fn engine_status(&self, st: &crate::engine::Status) {
        use crate::engine::Status;
        let hint = match st {
            Status::Stopped => None,
            Status::Downloading(s) if s.starts_with("Downloading") => {
                Some((format!("Getting ready (first run only): {s}"), true))
            }
            Status::Downloading(s) => Some((s.clone(), true)),
            Status::Listening => {
                self.shared.captioned.store(false, Ordering::SeqCst);
                Some(("Loading speech models…".into(), false))
            }
            Status::Error(e) => Some((format!("Subtext stopped: {e}"), true)),
        };
        set_hint(&self.shared, &self.app, hint);
    }

    pub fn set_show_original(&self, on: bool) {
        self.shared.state.lock().unwrap().set_show_original(on);
    }

    pub fn set_size(&self, key: &str) {
        let width = *self.shared.window_width.lock().unwrap();
        self.shared.state.lock().unwrap().set_max_width(max_chars(width, key));
        let _ = self.app.emit("size", key);
    }
}

struct EventSink {
    shared: Arc<Shared>,
    app: AppHandle,
    generation: u64,
    started: Instant,
}

impl CaptionSink for EventSink {
    fn name(&self) -> &str {
        "tauri-overlay"
    }

    fn show(&mut self, caption: &Caption) -> Result<()> {
        // The fake pipeline runs faster than real time; pace it to stream time.
        let due = self.started + caption.stream_time;
        while Instant::now() < due {
            if self.shared.generation.load(Ordering::SeqCst) != self.generation {
                return Err(Error::Config("stopped".into()));
            }
            thread::sleep(Duration::from_millis(10));
        }
        if self.shared.generation.load(Ordering::SeqCst) != self.generation {
            return Err(Error::Config("stopped".into()));
        }
        let now = self.shared.now();
        self.shared.state.lock().unwrap().apply(caption, now);
        self.shared.emit(&self.app);
        Ok(())
    }
}

fn run_demo(app: AppHandle, shared: Arc<Shared>, generation: u64) {
    let mut i = 0;
    while shared.generation.load(Ordering::SeqCst) == generation {
        let sink = EventSink {
            shared: shared.clone(),
            app: app.clone(),
            generation,
            started: Instant::now(),
        };
        let (stages, config) = demo_stages_with_sink(PHRASES[i % PHRASES.len()], Some("es"), Box::new(sink));
        // An Err here is the sink aborting after Stop.
        let _ = Pipeline::new(stages, config).run();
        i += 1;
        thread::sleep(Duration::from_millis(1500));
    }
}

/// Local live-demo hack: tail a JSON-lines file written by an external pipeline.
/// Each line: {"id": 1, "original": "...", "translation": "...", "final": true}
fn run_feed(app: AppHandle, shared: Arc<Shared>, generation: u64, path: String) {
    use std::io::{BufRead, BufReader, Seek, SeekFrom};
    if std::env::var("SUBTEXT_SHOW_ORIGINAL").is_ok() {
        shared.state.lock().unwrap().set_show_original(true);
    }
    let file = loop {
        match std::fs::OpenOptions::new().read(true).open(&path) {
            Ok(f) => break f,
            Err(_) => thread::sleep(Duration::from_millis(200)),
        }
    };
    let mut reader = BufReader::new(file);
    let _ = reader.seek(SeekFrom::End(0));
    let mut line = String::new();
    while shared.generation.load(Ordering::SeqCst) == generation {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => {
                // The engine empties a feed that grew too big: start over from the top.
                let len = reader.get_ref().metadata().map(|m| m.len()).unwrap_or(0);
                if reader.stream_position().map(|p| p > len).unwrap_or(false) {
                    let _ = reader.seek(SeekFrom::Start(0));
                }
                thread::sleep(Duration::from_millis(50));
            }
            Ok(_) => {
                let Ok(v) = serde_json::from_str::<serde_json::Value>(line.trim()) else {
                    continue;
                };
                if let Some(st) = v["status"].as_str() {
                    if let Some(h) = status_hint(st) {
                        set_hint(&shared, &app, Some((h.to_string(), false)));
                    }
                    continue;
                }
                let has_text = ["original", "translation"]
                    .iter()
                    .any(|k| v[*k].as_str().is_some_and(|s| !s.trim().is_empty()));
                if has_text && !shared.captioned.swap(true, Ordering::SeqCst) {
                    emit_hint(&shared, &app); // the first caption takes the hint's place
                }
                let is_final = v["final"].as_bool().unwrap_or(true);
                let mut original = v["original"].as_str().unwrap_or("").to_string();
                let mut translation = v["translation"].as_str().map(|s| s.to_string());
                if v["speaker"].as_str() == Some("you") {
                    // Conversation mode: the user's own (spoken-aloud) lines.
                    original = prefix_you(original);
                    translation = translation.map(prefix_you);
                }
                let caption = Caption {
                    utterance_id: v["id"].as_u64().unwrap_or(0),
                    original_committed: if is_final { original.clone() } else { String::new() },
                    original_draft: if is_final { String::new() } else { original },
                    translation,
                    is_final,
                    stream_time: shared.now(),
                };
                let now = shared.now();
                shared.state.lock().unwrap().apply(&caption, now);
                shared.emit(&app);
            }
        }
    }
}

fn set_hint(shared: &Shared, app: &AppHandle, hint: Option<(String, bool)>) {
    *shared.hint.lock().unwrap() = hint;
    emit_hint(shared, app);
}

fn emit_hint(shared: &Shared, app: &AppHandle) {
    let shown = shared
        .hint
        .lock()
        .unwrap()
        .clone()
        .filter(|(_, sticky)| *sticky || !shared.captioned.load(Ordering::SeqCst))
        .map(|(text, _)| text);
    let _ = app.emit("hint", shown);
}

/// The caption window's words for a `{"status": ...}` record from the engine.
fn status_hint(status: &str) -> Option<&'static str> {
    Some(match status {
        "ready" | "hearing" => "Listening. Play anything with speech in it.",
        "silent" => "No sound is reaching Subtext. If something is playing, allow System Audio Recording for Subtext in System Settings › Privacy & Security.",
        _ => return None,
    })
}

fn prefix_you(s: String) -> String {
    if s.is_empty() {
        s
    } else {
        format!("You: {s}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_hints() {
        assert!(status_hint("silent").unwrap().contains("System Audio Recording"));
        assert!(status_hint("ready").is_some());
        assert_eq!(status_hint("other"), None);
    }

    #[test]
    fn you_prefix() {
        assert_eq!(prefix_you("hola".into()), "You: hola");
        assert_eq!(prefix_you(String::new()), "");
    }
}
