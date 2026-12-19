use std::time::Duration;
use subtext_core::{samples_to_duration, AudioFrame};

/// Cuts a sample buffer into contiguous frames.
#[derive(Debug, Clone)]
pub(crate) struct Framer {
    samples: Vec<f32>,
    frame_samples: usize,
    pos: usize,
    cursor: Duration,
}

impl Framer {
    pub fn new(samples: Vec<f32>, frame_ms: u32) -> Self {
        let frame_samples = (frame_ms.max(1) as usize) * 16;
        Self {
            samples,
            frame_samples,
            pos: 0,
            cursor: Duration::ZERO,
        }
    }

    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    pub fn total_duration(&self) -> Duration {
        samples_to_duration(self.samples.len())
    }

    pub fn next_frame(&mut self) -> Option<AudioFrame> {
        if self.pos >= self.samples.len() {
            return None;
        }
        let end = (self.pos + self.frame_samples).min(self.samples.len());
        let frame = AudioFrame::new(self.cursor, self.samples[self.pos..end].to_vec());
        self.cursor = frame.end();
        self.pos = end;
        Some(frame)
    }
}
