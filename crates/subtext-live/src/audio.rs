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
