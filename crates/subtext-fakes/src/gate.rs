use std::time::Duration;
use subtext_core::{AudioFrame, Result, SpeechEvent, SpeechGate};

/// RMS threshold gate. Starts at the first frame above the threshold, keeps
/// sending frames (including quiet ones) until `hangover` of continuous quiet
/// has passed, then ends the utterance.
#[derive(Debug, Clone)]
pub struct EnergyGate {
    threshold_rms: f32,
    hangover: Duration,
    /// Some(quiet time so far) while an utterance is open.
    open: Option<Duration>,
    last_end: Duration,
}

impl EnergyGate {
    pub fn new(threshold_rms: f32, hangover: Duration) -> Self {
        Self {
            threshold_rms,
            hangover,
            open: None,
            last_end: Duration::ZERO,
        }
    }
}

impl Default for EnergyGate {
    fn default() -> Self {
        Self::new(0.01, Duration::from_millis(300))
    }
}

impl SpeechGate for EnergyGate {
    fn name(&self) -> &str {
        "energy"
    }

    fn push(&mut self, frame: &AudioFrame) -> Result<Vec<SpeechEvent>> {
        self.last_end = frame.end();
        let loud = frame.rms() > self.threshold_rms;
        let mut events = Vec::new();
        match self.open {
            None if loud => {
                events.push(SpeechEvent::Start(frame.start));
                events.push(SpeechEvent::Speech(frame.clone()));
                self.open = Some(Duration::ZERO);
            }
            None => {}
            Some(quiet) => {
                let quiet = if loud { Duration::ZERO } else { quiet + frame.duration() };
                events.push(SpeechEvent::Speech(frame.clone()));
                if quiet >= self.hangover {
                    events.push(SpeechEvent::End(frame.end()));
                    self.open = None;
                } else {
                    self.open = Some(quiet);
                }
            }
        }
        Ok(events)
    }

    fn flush(&mut self) -> Result<Vec<SpeechEvent>> {
        Ok(match self.open.take() {
            Some(_) => vec![SpeechEvent::End(self.last_end)],
            None => vec![],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(i: u64, level: f32) -> AudioFrame {
        AudioFrame::new(Duration::from_millis(i * 20), vec![level; 320])
    }

    fn run(gate: &mut EnergyGate, levels: &[f32]) -> Vec<SpeechEvent> {
        let mut out = Vec::new();
        for (i, l) in levels.iter().enumerate() {
            out.extend(gate.push(&frame(i as u64, *l)).unwrap());
        }
        out
    }

    #[test]
    fn start_speech_hangover_end() {
        let mut g = EnergyGate::new(0.01, Duration::from_millis(60));
        let ev = run(&mut g, &[0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(ev[0], SpeechEvent::Start(Duration::from_millis(40)));
        // two loud + three hangover frames, then End after the third quiet frame
        let speech = ev.iter().filter(|e| matches!(e, SpeechEvent::Speech(_))).count();
        assert_eq!(speech, 5);
        assert_eq!(*ev.last().unwrap(), SpeechEvent::End(Duration::from_millis(140)));
        assert!(g.flush().unwrap().is_empty());
    }

    #[test]
    fn short_gap_does_not_split() {
        let mut g = EnergyGate::new(0.01, Duration::from_millis(100));
        let ev = run(&mut g, &[0.5, 0.0, 0.0, 0.5, 0.5]);
        assert_eq!(ev.iter().filter(|e| matches!(e, SpeechEvent::Start(_))).count(), 1);
        assert!(!ev.iter().any(|e| matches!(e, SpeechEvent::End(_))));
    }

    #[test]
    fn flush_closes_open_utterance() {
        let mut g = EnergyGate::default();
        run(&mut g, &[0.5, 0.5]);
        assert_eq!(g.flush().unwrap(), vec![SpeechEvent::End(Duration::from_millis(40))]);
    }

    #[test]
    fn silence_emits_nothing() {
        let mut g = EnergyGate::default();
        assert!(run(&mut g, &[0.0; 10]).is_empty());
    }
}
