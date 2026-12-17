//! Renderer B: winit + softbuffer, transparent click-through always-on-top
//! window drawing the same Frame as the Tauri renderer, on the fake pipeline.

use std::num::NonZeroU32;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use subtext_core::{Caption, CaptionSink, Pipeline, Result};
use subtext_fakes::demo_stages_with_sink;
use subtext_overlay_model::{OverlayOptions, OverlayState};
use subtext_overlay_native::{load_system_font, pixel_measure, render_frame, BASE_PX};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalPosition, LogicalSize};
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId, WindowLevel};

const WINDOW_HEIGHT: f64 = 240.0;
const BOTTOM_MARGIN: f64 = 48.0;
const PHRASES: [&[&str]; 2] = [
    &["hello", "my", "friend", "how", "are", "you", "today"],
    &["good", "morning", "welcome", "to", "the", "meeting"],
];

type Shared = Arc<Mutex<OverlayState>>;

struct Sink {
    state: Shared,
    started: Instant,
    pace_from: Instant,
}

impl CaptionSink for Sink {
    fn name(&self) -> &str {
        "native-overlay"
    }
    fn show(&mut self, c: &Caption) -> Result<()> {
        let due = self.pace_from + c.stream_time;
        if let Some(wait) = due.checked_duration_since(Instant::now()) {
            thread::sleep(wait);
        }
        self.state.lock().unwrap().apply(c, self.started.elapsed());
        Ok(())
    }
}

struct App {
    state: Shared,
    started: Instant,
    font: fontdue::Font,
    window: Option<Rc<Window>>,
    surface: Option<softbuffer::Surface<Rc<Window>, Rc<Window>>>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let monitor = el.primary_monitor().or_else(|| el.available_monitors().next());
        let (mw, mh, scale) = monitor
            .as_ref()
            .map(|m| (m.size().width as f64, m.size().height as f64, m.scale_factor()))
            .unwrap_or((1920.0, 1080.0, 1.0));
        let width = (mw / scale * 0.7).round();
        let attrs = Window::default_attributes()
            .with_title("Subtext")
            .with_decorations(false)
            .with_transparent(true)
            .with_resizable(false)
            .with_window_level(WindowLevel::AlwaysOnTop)
            .with_active(false)
            .with_inner_size(LogicalSize::new(width, WINDOW_HEIGHT))
            .with_position(LogicalPosition::new(
                (mw / scale - width) / 2.0,
                mh / scale - WINDOW_HEIGHT - BOTTOM_MARGIN,
            ));
        let window = Rc::new(el.create_window(attrs).expect("create window"));
        let _ = window.set_cursor_hittest(false); // click-through
        let ctx = softbuffer::Context::new(window.clone()).expect("softbuffer context");
        self.surface = Some(softbuffer::Surface::new(&ctx, window.clone()).expect("surface"));
        self.state
            .lock()
            .unwrap()
            .set_max_width((width as f32 - 2.0 * 22.0).max(100.0));
        window.request_redraw();
        self.window = Some(window);
        el.set_control_flow(ControlFlow::WaitUntil(Instant::now() + Duration::from_millis(50)));
    }

    fn new_events(&mut self, el: &ActiveEventLoop, _: winit::event::StartCause) {
        // Redraw at ~20 Hz so fades and hiding happen without new captions.
        if let Some(w) = &self.window {
            w.request_redraw();
        }
        el.set_control_flow(ControlFlow::WaitUntil(Instant::now() + Duration::from_millis(50)));
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, ev: WindowEvent) {
        match ev {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::RedrawRequested => {
                let (Some(window), Some(surface)) = (&self.window, &mut self.surface) else {
                    return;
                };
                let size = window.inner_size();
                let (Some(w), Some(h)) = (NonZeroU32::new(size.width), NonZeroU32::new(size.height)) else {
                    return;
                };
                surface.resize(w, h).expect("resize");
                let frame = self.state.lock().unwrap().frame(self.started.elapsed());
                let px = BASE_PX * window.scale_factor() as f32;
                let canvas = render_frame(&frame, &self.font, px, size.width, size.height);
                let mut buf = surface.buffer_mut().expect("buffer");
                for (dst, p) in buf.iter_mut().zip(canvas.rgba.chunks_exact(4)) {
                    // 0xAARRGGBB, premultiplied.
                    *dst = (p[3] as u32) << 24 | (p[0] as u32) << 16 | (p[1] as u32) << 8 | p[2] as u32;
                }
                window.pre_present_notify();
                buf.present().expect("present");
            }
            _ => {}
        }
    }
}

fn main() {
    let font = load_system_font().expect("no usable system font");
    let started = Instant::now();
    let mut opts = OverlayOptions::default();
    let measure_font = Arc::new(load_system_font().expect("font"));
    opts.measure = pixel_measure(measure_font, BASE_PX);
    opts.max_width = 1000.0;
    let state: Shared = Arc::new(Mutex::new(OverlayState::new(opts)));

    let pipeline_state = state.clone();
    thread::spawn(move || {
        for phrase in PHRASES.iter().cycle() {
            let sink = Sink {
                state: pipeline_state.clone(),
                started,
                pace_from: Instant::now(),
            };
            let (stages, config) = demo_stages_with_sink(phrase, Some("es"), Box::new(sink));
            let _ = Pipeline::new(stages, config).run();
            thread::sleep(Duration::from_millis(1500));
        }
    });

    let event_loop = EventLoop::new().expect("event loop");
    let mut app = App {
        state,
        started,
        font,
        window: None,
        surface: None,
    };
    event_loop.run_app(&mut app).expect("run");
}
