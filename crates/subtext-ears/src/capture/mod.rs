//! OS audio capture as an [`AudioSource`].
//!
//! Each platform backend starts a capture whose callback thread pushes raw
//! interleaved f32 into a [`Converter`] (downmix + sinc resample to 16 kHz) and
//! then into a bounded ring ([`crate::ring`]). [`CaptureSource::next_frame`]
//! drains the ring on the pipeline thread, so the OS thread never blocks.

use crate::resample::ToMono16k;
use crate::ring::{ring, RingConsumer, RingProducer};
#[cfg(test)]
use std::time::Duration;
use subtext_core::{samples_to_duration, AudioFrame, AudioSource, Result, SAMPLE_RATE};
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
use subtext_core::Error;

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "windows")]
mod windows;

/// What to capture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// Everything the system plays.
    System,
    /// Audio from one process (and, where the OS allows, its children).
    Process(u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceInfo {
    /// Stable-ish identifier, e.g. "system" or "pid:1234".
    pub id: String,
    /// Human readable name, e.g. "System audio" or "Safari".
    pub name: String,
    pub target: Target,
}

/// The system mix plus running apps, where the platform can enumerate them.
/// Empty on platforms without a capture backend.
pub fn list_sources() -> Vec<SourceInfo> {
    #[cfg(target_os = "macos")]
    return macos::list_sources();
    #[cfg(target_os = "windows")]
    return windows::list_sources();
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    Vec::new()
}

/// Converts the native capture format to 16 kHz mono and feeds the ring.
/// Platform backends create one per capture and call [`Converter::push`] from their callback.
pub struct Converter {
    rs: ToMono16k,
    tx: RingProducer,
}

impl Converter {
    pub fn new(in_rate: u32, channels: usize, tx: RingProducer) -> Result<Self> {
        Ok(Self {
            rs: ToMono16k::new(in_rate, channels)?,
            tx,
        })
    }

    /// Interleaved native-format samples from the OS callback.
    pub fn push(&mut self, interleaved: &[f32]) {
        if let Ok(out) = self.rs.process(interleaved) {
            if !out.is_empty() {
                self.tx.push(&out);
            }
        }
    }
}

/// Keeps a platform capture alive; dropping it stops the capture.
pub(crate) type Guard = Box<dyn Send>;

/// Cloneable handle that ends the stream (`next_frame` then returns `Ok(None)`).
#[derive(Clone)]
pub struct StopHandle(RingProducer);

impl StopHandle {
    pub fn stop(&self) {
        self.0.close();
    }
}

pub struct CaptureSource {
    name: String,
    rx: RingConsumer,
    stop: StopHandle,
    emitted: usize,
    _guard: Guard,
}

/// Ring capacity: 10 s of 16 kHz audio.
const RING_SAMPLES: usize = SAMPLE_RATE as usize * 10;
/// Frame size handed to the pipeline: 20 ms.
const FRAME_SAMPLES: usize = 320;

impl CaptureSource {
    /// Starts capturing `target`.
    pub fn open(target: Target) -> Result<Self> {
        let (tx, rx) = ring(RING_SAMPLES);
        let name = match &target {
            Target::System => "capture:system".to_string(),
            Target::Process(pid) => format!("capture:pid:{pid}"),
        };
        let guard = start_platform(&target, tx.clone())?;
        Ok(Self {
            name,
            rx,
            stop: StopHandle(tx),
            emitted: 0,
            _guard: guard,
        })
    }

    pub fn stop_handle(&self) -> StopHandle {
        self.stop.clone()
    }

    /// 16 kHz samples dropped because the pipeline fell behind.
    pub fn dropped_samples(&self) -> u64 {
        self.rx.dropped()
    }
}

impl AudioSource for CaptureSource {
    fn name(&self) -> &str {
        &self.name
    }

    fn next_frame(&mut self) -> Result<Option<AudioFrame>> {
        match self.rx.pop(FRAME_SAMPLES, FRAME_SAMPLES) {
            None => Ok(None),
            Some(samples) => {
                let start = samples_to_duration(self.emitted);
                self.emitted += samples.len();
                Ok(Some(AudioFrame::new(start, samples)))
            }
        }
    }
}

#[allow(unused_variables)]
fn start_platform(target: &Target, tx: RingProducer) -> Result<Guard> {
    #[cfg(target_os = "macos")]
    return macos::start(target, tx);
    #[cfg(target_os = "windows")]
    return windows::start(target, tx);
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    Err(Error::Config(
        "audio capture is only implemented for macOS and Windows".into(),
    ))
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converter_feeds_contiguous_frames() {
        let (tx, rx) = ring(RING_SAMPLES);
        let mut c = Converter::new(48_000, 2, tx.clone()).unwrap();
        let mut src = CaptureSource {
            name: "t".into(),
            rx,
            stop: StopHandle(tx),
            emitted: 0,
            _guard: Box::new(()),
        };
        for _ in 0..20 {
            c.push(&vec![0.1; 2 * 4800]);
        }
        let stop = src.stop_handle();
        let mut prev_end = Duration::ZERO;
        for _ in 0..50 {
            let f = src.next_frame().unwrap().unwrap();
            assert_eq!(f.start, prev_end);
            prev_end = f.end();
        }
        stop.stop();
        while src.next_frame().unwrap().is_some() {}
    }

    #[test]
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    fn unsupported_platform_is_a_clean_error() {
        assert!(CaptureSource::open(Target::System).is_err());
        assert!(list_sources().is_empty());
    }
}
