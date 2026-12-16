//! Any-rate, any-channel-count PCM to 16 kHz mono f32, using rubato's sinc resampler.

use rubato::{Async, FixedAsync, Resampler as _, SincInterpolationParameters, SincInterpolationType, WindowFunction};
use subtext_core::{Error, Result, SAMPLE_RATE};

const CHUNK: usize = 480;

/// Streaming converter: feed interleaved f32, get 16 kHz mono.
pub struct ToMono16k {
    channels: usize,
    inner: Option<Async<f32>>,
    pending: Vec<f32>,
    /// Output frames still to drop to compensate the filter delay.
    skip: usize,
}

impl ToMono16k {
    pub fn new(in_rate: u32, channels: usize) -> Result<Self> {
        if channels == 0 || in_rate == 0 {
            return Err(Error::Config("capture format has zero channels or rate".into()));
        }
        let inner = if in_rate == SAMPLE_RATE {
            None
        } else {
            let params = SincInterpolationParameters {
                sinc_len: 128,
                f_cutoff: 0.95,
                interpolation: SincInterpolationType::Linear,
                oversampling_factor: 128,
                window: WindowFunction::BlackmanHarris2,
            };
            let ratio = SAMPLE_RATE as f64 / in_rate as f64;
            Some(
                Async::<f32>::new_sinc(ratio, 1.1, &params, CHUNK, 1, FixedAsync::Input)
                    .map_err(|e| Error::Config(format!("resampler: {e}")))?,
            )
        };
        let skip = inner.as_ref().map_or(0, |r| r.output_delay());
        Ok(Self {
            channels,
            inner,
            pending: Vec::new(),
            skip,
        })
    }

    /// Converts a block of interleaved samples; output may be empty while the resampler buffers.
    pub fn process(&mut self, interleaved: &[f32]) -> Result<Vec<f32>> {
        let ch = self.channels;
        self.pending.extend(
            interleaved
                .chunks_exact(ch)
                .map(|f| f.iter().sum::<f32>() / ch as f32),
        );
        let Some(rs) = self.inner.as_mut() else {
            return Ok(std::mem::take(&mut self.pending));
        };
        let mut out = Vec::new();
        loop {
            let need = rs.input_frames_next();
            if self.pending.len() < need {
                break;
            }
            let chunk: Vec<f32> = self.pending.drain(..need).collect();
            let input = audioadapter_buffers::direct::InterleavedSlice::new(&chunk, 1, need)
                .map_err(|e| Error::Config(format!("resampler: {e}")))?;
            let res = rs
                .process(&input, 0, None)
                .map_err(|e| Error::Config(format!("resampler: {e}")))?;
            out.extend(res.take_data());
        }
        let drop_n = self.skip.min(out.len());
        out.drain(..drop_n);
        self.skip -= drop_n;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, ch: usize, secs: f32, hz: f32) -> Vec<f32> {
        let n = (rate as f32 * secs) as usize;
        (0..n)
            .flat_map(|i| {
                let v = (2.0 * std::f32::consts::PI * hz * i as f32 / rate as f32).sin() * 0.5;
                std::iter::repeat(v).take(ch)
            })
            .collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
    }

    #[test]
    fn passthrough_16k_mono() {
        let mut r = ToMono16k::new(16_000, 1).unwrap();
        assert_eq!(r.process(&[0.1, 0.2]).unwrap(), vec![0.1, 0.2]);
    }

    #[test]
    fn downmixes_and_resamples_48k_stereo() {
        let mut r = ToMono16k::new(48_000, 2).unwrap();
        let input = tone(48_000, 2, 1.0, 440.0);
        let mut out = Vec::new();
        for c in input.chunks(2 * 1000) {
            out.extend(r.process(c).unwrap());
        }
        assert!((out.len() as i64 - 16_000).abs() < 600, "{}", out.len());
        // 440 Hz passes at ~0.5/sqrt(2) RMS
        assert!((rms(&out[2000..]) - 0.3535).abs() < 0.02, "{}", rms(&out[2000..]));
    }

    #[test]
    fn rejects_alias_above_nyquist() {
        // 12 kHz at 48k folds to nothing audible after a proper low-pass at 8 kHz.
        let mut r = ToMono16k::new(48_000, 1).unwrap();
        let out = r.process(&tone(48_000, 1, 0.5, 12_000.0)).unwrap();
        assert!(rms(&out[1000..]) < 0.02, "{}", rms(&out[1000..]));
    }

    #[test]
    fn handles_44k1() {
        let mut r = ToMono16k::new(44_100, 2).unwrap();
        let out = r.process(&tone(44_100, 2, 1.0, 1000.0)).unwrap();
        assert!((out.len() as i64 - 16_000).abs() < 600, "{}", out.len());
    }
}
