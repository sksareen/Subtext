use std::time::Duration;
use subtext_core::{AudioFrame, Hypothesis, Result, Transcriber, Word};

/// Timing slack for comparisons between sample-aligned word times and frames.
const EPS: Duration = Duration::from_millis(1);

/// A transcriber that "hears" words from a known script as stream time passes.
#[derive(Debug, Clone)]
pub struct ScriptedTranscriber {
    script: Vec<Word>,
    revision_noise: bool,
    utterance_start: Option<Duration>,
    heard_until: Duration,
    /// Words returned by the previous decode of this utterance.
    revealed: usize,
}

impl ScriptedTranscriber {
    pub fn new(script: Vec<Word>) -> Self {
        Self {
            script,
            revision_noise: false,
            utterance_start: None,
            heard_until: Duration::ZERO,
            revealed: 0,
        }
    }

    /// When on, the newest revealed word is misspelled the first time it
    /// appears and correct from the next decode on.
    pub fn with_revision_noise(mut self, on: bool) -> Self {
        self.revision_noise = on;
        self
    }

    /// Spreads the words of `text` evenly over `start..end`. For clips whose
    /// word timings are unknown.
    pub fn spread(text: &str, start: Duration, end: Duration) -> Vec<Word> {
        let tokens: Vec<&str> = text.split_whitespace().collect();
        let n = tokens.len() as u32;
        let span = end.saturating_sub(start);
        tokens
            .iter()
            .enumerate()
            .map(|(i, t)| Word::new(*t, start + span * i as u32 / n, start + span * (i as u32 + 1) / n))
            .collect()
    }

    fn start(&self) -> Duration {
        self.utterance_start.unwrap_or(Duration::ZERO)
    }
}

impl Transcriber for ScriptedTranscriber {
    fn name(&self) -> &str {
        "scripted"
    }

    fn push_audio(&mut self, frame: &AudioFrame) -> Result<()> {
        if self.utterance_start.is_none() {
            self.utterance_start = Some(frame.start);
        }
        self.heard_until = frame.end();
        Ok(())
    }

    fn decode(&mut self) -> Result<Hypothesis> {
        let start = self.start();
        let mut words: Vec<Word> = self
            .script
            .iter()
            .filter(|w| w.start + EPS >= start && w.end <= self.heard_until + EPS)
            .cloned()
            .collect();
        if self.revision_noise && words.len() > self.revealed {
            if let Some(last) = words.last_mut() {
                let c = last.text.chars().last().unwrap_or('x');
                last.text.push(c);
            }
        }
        self.revealed = words.len();
        Ok(Hypothesis {
            words,
            lang: None,
            is_final: false,
        })
    }

    fn finish(&mut self) -> Result<Hypothesis> {
        let start = self.start();
        let words = self
            .script
            .iter()
            .filter(|w| w.start + EPS >= start && w.start <= self.heard_until + EPS)
            .cloned()
            .collect();
        Ok(Hypothesis {
            words,
            lang: None,
            is_final: true,
        })
    }

    fn reset(&mut self) {
        self.utterance_start = None;
        self.heard_until = Duration::ZERO;
        self.revealed = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    fn script() -> Vec<Word> {
        ScriptedTranscriber::spread("one two three", ms(1000), ms(2800))
    }

    fn feed(t: &mut ScriptedTranscriber, from: u64, to: u64) {
        t.push_audio(&AudioFrame::new(ms(from), vec![0.0; ((to - from) * 16) as usize]))
            .unwrap();
    }

    fn texts(h: &Hypothesis) -> Vec<&str> {
        h.words.iter().map(|w| w.text.as_str()).collect()
    }

    #[test]
    fn spread_is_even() {
        let w = script();
        assert_eq!(w[0].start, ms(1000));
        assert_eq!(w[0].end, ms(1600));
        assert_eq!(w[2].end, ms(2800));
        assert!(ScriptedTranscriber::spread("", ms(0), ms(10)).is_empty());
    }

    #[test]
    fn reveals_words_as_time_passes() {
        let mut t = ScriptedTranscriber::new(script());
        feed(&mut t, 1000, 1500);
        assert!(texts(&t.decode().unwrap()).is_empty());
        feed(&mut t, 1500, 2300);
        assert_eq!(texts(&t.decode().unwrap()), ["one", "two"]);
        feed(&mut t, 2300, 3000);
        let f = t.finish().unwrap();
        assert!(f.is_final);
        assert_eq!(texts(&f), ["one", "two", "three"]);
    }

    #[test]
    fn utterance_start_excludes_earlier_words_and_reset_clears() {
        let mut t = ScriptedTranscriber::new(script());
        feed(&mut t, 1600, 3000);
        assert_eq!(texts(&t.finish().unwrap()), ["two", "three"]);
        t.reset();
        feed(&mut t, 0, 900);
        assert!(t.finish().unwrap().words.is_empty());
    }

    #[test]
    fn revision_noise_misspells_newest_word_once() {
        let mut t = ScriptedTranscriber::new(script()).with_revision_noise(true);
        feed(&mut t, 1000, 1700);
        assert_eq!(texts(&t.decode().unwrap()), ["onee"]);
        assert_eq!(texts(&t.decode().unwrap()), ["one"]);
        feed(&mut t, 1700, 2500);
        assert_eq!(texts(&t.decode().unwrap()), ["one", "twoo"]);
        feed(&mut t, 2500, 3000);
        assert_eq!(texts(&t.finish().unwrap()), ["one", "two", "three"]);
    }
}
