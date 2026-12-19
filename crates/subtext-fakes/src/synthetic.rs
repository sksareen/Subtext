use crate::frames::Framer;
use std::f32::consts::TAU;
use std::time::Duration;
use subtext_core::{samples_to_duration, AudioFrame, AudioSource, Result, Word, SAMPLE_RATE};

/// Pitch of the tone that stands in for a spoken word.
pub const TONE_HZ: f32 = 220.0;
/// Peak amplitude of the word tone (RMS is about 0.21).
pub const TONE_AMPLITUDE: f32 = 0.3;
/// Quiet gap between two words of one segment. Much shorter than the default
/// gate hangover, so a segment is one utterance.
pub const WORD_GAP: Duration = Duration::from_millis(40);

/// One piece of a synthetic script.
#[derive(Debug, Clone, PartialEq)]
pub enum Segment {
    Silence(Duration),
    /// Each word is a tone of `word_dur`, with [`WORD_GAP`] of silence between
    /// words.
    Speech {
        words: Vec<String>,
        word_dur: Duration,
    },
}

fn to_samples(d: Duration) -> usize {
    (d.as_secs_f64() * SAMPLE_RATE as f64).round() as usize
}

/// An [`AudioSource`] that renders a script. It knows the true timing of
/// every word, so tests can compare against it.
pub struct SyntheticSource {
    framer: Framer,
    words: Vec<Word>,
    segments: Vec<(Duration, Duration)>,
}

impl SyntheticSource {
    pub fn new(script: Vec<Segment>, frame_ms: u32) -> Self {
        let mut samples: Vec<f32> = Vec::new();
        let mut words = Vec::new();
        let mut segments = Vec::new();
        let gap = to_samples(WORD_GAP);
        for seg in &script {
            match seg {
                Segment::Silence(d) => samples.resize(samples.len() + to_samples(*d), 0.0),
                Segment::Speech { words: ws, word_dur } => {
                    let seg_start = samples.len();
                    let len = to_samples(*word_dur);
                    for (i, w) in ws.iter().enumerate() {
                        if i > 0 {
                            samples.resize(samples.len() + gap, 0.0);
                        }
                        let start = samples.len();
                        samples.extend(
                            (0..len).map(|k| TONE_AMPLITUDE * (TAU * TONE_HZ * k as f32 / SAMPLE_RATE as f32).sin()),
                        );
                        words.push(Word::new(
                            w.clone(),
                            samples_to_duration(start),
                            samples_to_duration(samples.len()),
                        ));
                    }
                    if !ws.is_empty() {
                        segments.push((samples_to_duration(seg_start), samples_to_duration(samples.len())));
                    }
                }
            }
        }
        Self {
            framer: Framer::new(samples, frame_ms),
            words,
            segments,
        }
    }

    /// True word timings in stream time.
    pub fn reference_words(&self) -> Vec<Word> {
        self.words.clone()
    }

    /// Start and end of every speech segment (first word start to last word end).
    pub fn speech_segments(&self) -> Vec<(Duration, Duration)> {
        self.segments.clone()
    }

    /// The whole rendered signal.
    pub fn samples(&self) -> &[f32] {
        self.framer.samples()
    }

    pub fn duration(&self) -> Duration {
        self.framer.total_duration()
    }
}

impl AudioSource for SyntheticSource {
    fn name(&self) -> &str {
        "synthetic"
    }

    fn next_frame(&mut self) -> Result<Option<AudioFrame>> {
        Ok(self.framer.next_frame())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn script() -> Vec<Segment> {
        vec![
            Segment::Silence(Duration::from_millis(500)),
            Segment::Speech {
                words: vec!["a".into(), "b".into()],
                word_dur: Duration::from_millis(300),
            },
            Segment::Silence(Duration::from_millis(200)),
        ]
    }

    #[test]
    fn reference_timings_match_layout() {
        let s = SyntheticSource::new(script(), 20);
        let w = s.reference_words();
        assert_eq!(w.len(), 2);
        assert_eq!(w[0].start, Duration::from_millis(500));
        assert_eq!(w[0].end, Duration::from_millis(800));
        assert_eq!(w[1].start, Duration::from_millis(840));
        assert_eq!(w[1].end, Duration::from_millis(1140));
        assert_eq!(
            s.speech_segments(),
            vec![(Duration::from_millis(500), Duration::from_millis(1140))]
        );
        assert_eq!(s.duration(), Duration::from_millis(1340));
    }

    #[test]
    fn frames_are_contiguous_and_cover_everything() {
        let mut s = SyntheticSource::new(script(), 30);
        let mut prev_end = Duration::ZERO;
        let mut total = 0;
        while let Some(f) = s.next_frame().unwrap() {
            assert_eq!(f.start, prev_end);
            prev_end = f.end();
            total += f.samples.len();
        }
        assert_eq!(total, s.samples().len());
        assert_eq!(prev_end, s.duration());
    }

    #[test]
    fn words_are_loud_and_gaps_are_silent() {
        let s = SyntheticSource::new(script(), 20);
        let rate = SAMPLE_RATE as f64;
        let at = |ms: u64| (ms as f64 / 1000.0 * rate) as usize;
        let lead = AudioFrame::new(Duration::ZERO, s.samples()[..at(500)].to_vec());
        assert_eq!(lead.rms(), 0.0);
        let word = AudioFrame::new(Duration::ZERO, s.samples()[at(500)..at(800)].to_vec());
        assert!((word.rms() - TONE_AMPLITUDE / 2f32.sqrt()).abs() < 0.01);
        let gap = &s.samples()[at(800)..at(840)];
        assert!(gap.iter().all(|x| *x == 0.0));
    }
}
