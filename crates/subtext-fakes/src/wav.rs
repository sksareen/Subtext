use crate::frames::Framer;
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::path::Path;
use std::time::Duration;
use subtext_core::{AudioFrame, AudioSource, Error, Result, SAMPLE_RATE};

fn wav_err(path: &Path, e: impl std::fmt::Display) -> Error {
    Error::backend("capture", "wav", format!("{}: {e}", path.display()))
}

/// Linear-interpolation resampler to [`SAMPLE_RATE`].
fn resample(input: &[f32], from_rate: u32) -> Vec<f32> {
    if from_rate == SAMPLE_RATE || input.is_empty() {
        return input.to_vec();
    }
    let ratio = from_rate as f64 / SAMPLE_RATE as f64;
    let out_len = (input.len() as f64 / ratio).round() as usize;
    (0..out_len)
        .map(|i| {
            let pos = i as f64 * ratio;
            let idx = pos.floor() as usize;
            let frac = (pos - idx as f64) as f32;
            let a = input[idx.min(input.len() - 1)];
            let b = input[(idx + 1).min(input.len() - 1)];
            a + (b - a) * frac
        })
        .collect()
}

/// Reads a WAV file of any rate, channel count and sample format, and yields
/// mono 16 kHz frames (20 ms by default).
pub struct WavSource {
    framer: Framer,
}

impl WavSource {
    pub const DEFAULT_FRAME_MS: u32 = 20;

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_frame_ms(path, Self::DEFAULT_FRAME_MS)
    }

    pub fn open_with_frame_ms(path: impl AsRef<Path>, frame_ms: u32) -> Result<Self> {
        let path = path.as_ref();
        let mut reader = WavReader::open(path).map_err(|e| wav_err(path, e))?;
        let spec = reader.spec();
        let interleaved: Vec<f32> = match spec.sample_format {
            SampleFormat::Float => reader
                .samples::<f32>()
                .collect::<std::result::Result<_, _>>()
                .map_err(|e| wav_err(path, e))?,
            SampleFormat::Int => {
                let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
                reader
                    .samples::<i32>()
                    .map(|s| s.map(|v| v as f32 * scale))
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|e| wav_err(path, e))?
            }
        };
        let channels = spec.channels.max(1) as usize;
        let mono: Vec<f32> = interleaved
            .chunks(channels)
            .map(|c| c.iter().sum::<f32>() / c.len() as f32)
            .collect();
        Ok(Self::from_samples(resample(&mono, spec.sample_rate), frame_ms))
    }

    /// Wraps samples already at 16 kHz mono.
    pub fn from_samples(samples: Vec<f32>, frame_ms: u32) -> Self {
        Self {
            framer: Framer::new(samples, frame_ms),
        }
    }

    pub fn duration(&self) -> Duration {
        self.framer.total_duration()
    }
}

impl AudioSource for WavSource {
    fn name(&self) -> &str {
        "wav"
    }

    fn next_frame(&mut self) -> Result<Option<AudioFrame>> {
        Ok(self.framer.next_frame())
    }
}

fn spec(bits: u16, format: SampleFormat) -> WavSpec {
    WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: bits,
        sample_format: format,
    }
}

/// Writes 16 kHz mono 16-bit PCM (small files; used for golden clips).
pub fn write_wav(path: impl AsRef<Path>, samples: &[f32]) -> Result<()> {
    let path = path.as_ref();
    let mut w = WavWriter::create(path, spec(16, SampleFormat::Int)).map_err(|e| wav_err(path, e))?;
    for s in samples {
        w.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16)
            .map_err(|e| wav_err(path, e))?;
    }
    w.finalize().map_err(|e| wav_err(path, e))
}

/// Writes 16 kHz mono 32-bit float.
pub fn write_wav_f32(path: impl AsRef<Path>, samples: &[f32]) -> Result<()> {
    let path = path.as_ref();
    let mut w = WavWriter::create(path, spec(32, SampleFormat::Float)).map_err(|e| wav_err(path, e))?;
    for s in samples {
        w.write_sample(*s).map_err(|e| wav_err(path, e))?;
    }
    w.finalize().map_err(|e| wav_err(path, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drain(mut s: WavSource) -> Vec<AudioFrame> {
        let mut v = Vec::new();
        while let Some(f) = s.next_frame().unwrap() {
            v.push(f);
        }
        v
    }

    #[test]
    fn roundtrip_i16_and_f32() {
        let dir = tempfile::tempdir().unwrap();
        let samples: Vec<f32> = (0..1600).map(|i| (i as f32 / 100.0).sin() * 0.5).collect();
        for (name, f32_fmt) in [("a.wav", false), ("b.wav", true)] {
            let p = dir.path().join(name);
            if f32_fmt {
                write_wav_f32(&p, &samples).unwrap();
            } else {
                write_wav(&p, &samples).unwrap();
            }
            let frames = drain(WavSource::open(&p).unwrap());
            assert_eq!(frames.len(), 5);
            assert_eq!(frames[0].samples.len(), 320);
            let back: Vec<f32> = frames.iter().flat_map(|f| f.samples.iter().copied()).collect();
            assert_eq!(back.len(), samples.len());
            assert!(back.iter().zip(&samples).all(|(a, b)| (a - b).abs() < 1e-3));
        }
    }

    #[test]
    fn stereo_is_downmixed_and_44k_is_resampled() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("s.wav");
        let spec = WavSpec {
            channels: 2,
            sample_rate: 44_100,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let mut w = WavWriter::create(&p, spec).unwrap();
        for _ in 0..44_100 {
            w.write_sample(16384i16).unwrap(); // left 0.5
            w.write_sample(0i16).unwrap(); // right 0
        }
        w.finalize().unwrap();
        let src = WavSource::open(&p).unwrap();
        assert!((src.duration().as_secs_f64() - 1.0).abs() < 1e-3);
        let frames = drain(src);
        let total: usize = frames.iter().map(|f| f.samples.len()).sum();
        assert_eq!(total, 16_000);
        assert!(frames.iter().all(|f| f.samples.iter().all(|s| (s - 0.25).abs() < 1e-3)));
    }

    #[test]
    fn missing_file_is_an_error() {
        assert!(WavSource::open("/no/such/file.wav").is_err());
    }
}
