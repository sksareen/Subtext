//! Local live-demo hack: stream system audio as raw 16 kHz mono f32le to stdout until killed.
use std::io::Write;
use subtext_core::AudioSource;
use subtext_ears::{CaptureSource, Target};

fn main() {
    let pid = std::env::args().nth(1).and_then(|s| s.parse().ok());
    let target = pid.map_or(Target::System, Target::Process);
    let mut src = CaptureSource::open(target).expect("open capture");
    eprintln!("ears-stream: capturing {}", src.name());
    let mut out = std::io::stdout().lock();
    while let Some(f) = src.next_frame().expect("frame") {
        let mut buf = Vec::with_capacity(f.samples.len() * 4);
        for s in &f.samples {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        if out.write_all(&buf).is_err() || out.flush().is_err() {
            break;
        }
    }
}
