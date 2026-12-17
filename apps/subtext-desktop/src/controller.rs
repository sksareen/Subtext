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
        thread::spawn(move || run_demo(app, shared, gen));
    }

    pub fn stop(&self) {
        self.shared.running.store(false, Ordering::SeqCst);
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
    }

    /// Returns whether the pipeline is running after the toggle.
    pub fn toggle(&self) -> bool {
        if self.shared.running.load(Ordering::SeqCst) {
            self.stop();
            false
        } else {
            self.start();
            true
        }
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
