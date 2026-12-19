//! Audio input: live capture, a WAV replayed at real-time speed, or raw f32 on stdin.
//! Every chunk carries the wall-clock time it arrived, so latency is measured from the moment
//! the audio existed, as it would be for a live speaker.

use std::collections::VecDeque;
use std::io::Read;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

use crate::SR;

pub enum Input {
    /// System audio (or one process) through subtext-ears.
    Capture { pid: Option<u32> },
    /// A 16 kHz mono WAV played at real-time speed, then 2 s of silence.
    Replay(PathBuf),
    /// Raw 16 kHz mono f32le on stdin (for example from ears-stream).
    Stdin,
    /// The default microphone (macOS/Windows).
    Mic,
}

type Chunk = (Vec<f32>, Instant);

pub struct Audio {
    rx: Receiver<Chunk>,
    /// Samples received so far.
    pub total: i64,
    /// (absolute sample index at the end of a chunk, wall time it arrived).
    marks: VecDeque<(i64, Instant)>,
}

impl Audio {
    pub fn open(input: Input) -> Result<Self> {
        let (tx, rx) = mpsc::channel::<Chunk>();
        match input {
            Input::Replay(path) => {
                let samples = read_wav(&path)?;
                thread::spawn(move || replay(samples, tx));
            }
            Input::Stdin => {
                thread::spawn(move || stdin(tx));
            }
            Input::Capture { pid } => capture(pid, tx)?,
            Input::Mic => mic(tx)?,
        }
        Ok(Self {
            rx,
            total: 0,
            marks: VecDeque::new(),
        })
    }

    /// Everything received since the last call (waits up to `timeout` for something).
    /// `None` once the input has ended.
    pub fn take(&mut self, timeout: Duration) -> Option<Vec<f32>> {
        let mut out = Vec::new();
        let mut last = match self.rx.recv_timeout(timeout) {
            Ok((s, t)) => {
                out.extend_from_slice(&s);
                Some(t)
            }
            Err(RecvTimeoutError::Timeout) => return Some(out),
            Err(RecvTimeoutError::Disconnected) => return None,
        };
        while let Ok((s, t)) = self.rx.try_recv() {
            out.extend_from_slice(&s);
            last = Some(t);
        }
        self.total += out.len() as i64;
        if let Some(t) = last {
            self.marks.push_back((self.total, t));
            while self.marks.len() > 3000 {
                self.marks.pop_front();
            }
        }
        Some(out)
    }

    /// Wall time at which sample `index` had arrived.
    pub fn wall_at(&self, index: i64) -> Instant {
        if self.marks.is_empty() {
            return Instant::now();
        }
        let i = self.marks.partition_point(|m| m.0 < index);
        self.marks[i.min(self.marks.len() - 1)].1
    }
}

fn read_wav(path: &PathBuf) -> Result<Vec<f32>> {
    let mut r = hound::WavReader::open(path).with_context(|| format!("opening {}", path.display()))?;
    let spec = r.spec();
    if spec.sample_rate != SR as u32 || spec.channels != 1 {
        bail!(
            "{} must be 16 kHz mono (ffmpeg -i in -ar 16000 -ac 1 out.wav)",
            path.display()
        );
    }
    Ok(match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<Result<_, _>>()?
        }
    })
}

fn replay(mut samples: Vec<f32>, tx: Sender<Chunk>) {
    samples.resize(samples.len() + 2 * SR, 0.0); // trailing silence ends the last utterance
    let step = SR / 50; // 20 ms, like Core Audio
                        // SUBTEXT_REPLAY_SPEED=0.5 plays at half speed: a slow test machine can then check what a fast
                        // one would caption (latencies are not comparable).
    let speed: f64 = std::env::var("SUBTEXT_REPLAY_SPEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0);
    let t0 = Instant::now();
    for (i, chunk) in samples.chunks(step).enumerate() {
        let due = t0 + Duration::from_secs_f64((i * step) as f64 / SR as f64 / speed.max(0.01));
        if let Some(wait) = due.checked_duration_since(Instant::now()) {
            thread::sleep(wait);
        }
        if tx.send((chunk.to_vec(), Instant::now())).is_err() {
            return;
        }
    }
}

fn stdin(tx: Sender<Chunk>) {
    let mut input = std::io::stdin().lock();
    let mut buf = vec![0u8; SR / 50 * 4];
    let mut carry: Vec<u8> = Vec::new();
    loop {
        let n = match input.read(&mut buf) {
            Ok(0) | Err(_) => return,
            Ok(n) => n,
        };
        carry.extend_from_slice(&buf[..n]);
        let usable = carry.len() / 4 * 4;
        let samples: Vec<f32> = carry[..usable]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        carry.drain(..usable);
        if tx.send((samples, Instant::now())).is_err() {
            return;
        }
    }
}

fn capture(pid: Option<u32>, tx: Sender<Chunk>) -> Result<()> {
    use subtext_core::AudioSource;
    use subtext_ears::{CaptureSource, Target};

    let target = pid.map_or(Target::System, Target::Process);
    let mut src = CaptureSource::open(target).map_err(|e| anyhow::anyhow!("audio capture: {e}"))?;
    eprintln!("capturing {}", src.name());
    thread::spawn(move || loop {
        match src.next_frame() {
            Ok(Some(f)) => {
                if tx.send((f.samples, Instant::now())).is_err() {
                    return;
                }
            }
            Ok(None) => return,
            Err(e) => {
                eprintln!("capture failed: {e}");
                return;
            }
        }
    });
    Ok(())
}

/// Streaming mono resampler to 16 kHz (linear interpolation) that emits 20 ms chunks.
#[cfg_attr(not(any(target_os = "macos", target_os = "windows")), allow(dead_code))]
struct MicResampler {
    rate: f64,
    pending: Vec<f32>,
    pos: f64,
}

#[cfg_attr(not(any(target_os = "macos", target_os = "windows")), allow(dead_code))]
impl MicResampler {
    fn new(rate: u32) -> Self {
        Self {
            rate: rate as f64,
            pending: Vec::new(),
            pos: 0.0,
        }
    }

    /// Adds interleaved samples (already f32) and returns the 16 kHz mono samples now available.
    fn push(&mut self, interleaved: &[f32], channels: usize) -> Vec<f32> {
        let ch = channels.max(1);
        self.pending
            .extend(interleaved.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32));
        let step = self.rate / SR as f64;
        let mut out = Vec::new();
        while self.pos + 1.0 < self.pending.len() as f64 {
            let j = self.pos as usize;
            let f = (self.pos - j as f64) as f32;
            out.push(self.pending[j] + (self.pending[j + 1] - self.pending[j]) * f);
            self.pos += step;
        }
        let drop = (self.pos as usize).min(self.pending.len());
        self.pending.drain(..drop);
        self.pos -= drop as f64;
        out
    }
}

#[cfg(any(target_os = "macos", target_os = "windows"))]
fn mic(tx: Sender<Chunk>) -> Result<()> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    let (ready_tx, ready_rx) = mpsc::channel::<Result<()>>();
    // The cpal stream is not Send, so it lives (and is kept alive) on its own thread.
    thread::spawn(move || {
        let built = (|| -> Result<cpal::Stream> {
            let dev = cpal::default_host()
                .default_input_device()
                .context("no default microphone")?;
            let cfg = dev.default_input_config().context("microphone config")?;
            let channels = cfg.channels() as usize;
            let mut rs = MicResampler::new(cfg.sample_rate().0);
            let mut pending: Vec<f32> = Vec::new();
            let step = SR / 50;
            let mut emit = move |samples: &[f32]| {
                pending.extend(rs.push(samples, channels));
                while pending.len() >= step {
                    let chunk: Vec<f32> = pending.drain(..step).collect();
                    let _ = tx.send((chunk, Instant::now()));
                }
            };
            let err = |e| eprintln!("microphone: {e}");
            let stream_cfg: cpal::StreamConfig = cfg.clone().into();
            let stream = match cfg.sample_format() {
                cpal::SampleFormat::F32 => {
                    dev.build_input_stream(&stream_cfg, move |d: &[f32], _| emit(d), err, None)?
                }
                cpal::SampleFormat::I16 => dev.build_input_stream(
                    &stream_cfg,
                    move |d: &[i16], _| {
                        let f: Vec<f32> = d.iter().map(|&v| v as f32 / 32768.0).collect();
                        emit(&f)
                    },
                    err,
                    None,
                )?,
                other => bail!("unsupported microphone sample format {other:?}"),
            };
            stream.play()?;
            eprintln!("capturing microphone ({} Hz, {channels} ch)", cfg.sample_rate().0);
            Ok(stream)
        })();
        match built {
            Ok(stream) => {
                let _ = ready_tx.send(Ok(()));
                // Park forever; dropping the stream would stop the microphone.
                let _keep = stream;
                loop {
                    thread::park();
                }
            }
            Err(e) => {
                let _ = ready_tx.send(Err(e));
            }
        }
    });
    ready_rx.recv().context("microphone thread ended")?
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn mic(_tx: Sender<Chunk>) -> Result<()> {
    bail!("mic input is macOS/Windows only")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mic_resampler_downmixes_and_resamples() {
        let mut r = MicResampler::new(48000);
        let stereo = vec![0.5f32; 48000 * 2]; // 1 s
        let out = r.push(&stereo, 2);
        assert!((out.len() as i64 - 16000).abs() <= 2, "{}", out.len());
        assert!(out.iter().all(|&v| (v - 0.5).abs() < 1e-6));
        // chunked input gives the same total
        let mut r = MicResampler::new(44100);
        let n: usize = (0..100).map(|_| r.push(&[0.1; 441], 1).len()).sum();
        assert!((n as i64 - 16000).abs() <= 2, "{n}");
    }
}
