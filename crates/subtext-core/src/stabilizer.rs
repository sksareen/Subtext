//! LocalAgreement stabilization.
//!
//! A streaming transcriber re-decodes the growing utterance every few hundred
//! milliseconds, and its guess for the last few words keeps changing. Showing
//! each guess raw makes captions flicker. LocalAgreement-n (Macháček et al.,
//! "Turning Whisper into Real-Time Transcription System", 2023) commits a word
//! only once the last `n` hypotheses agree on it, as part of a common prefix.
//! Committed words never change; the rest is shown as a grey draft.

use crate::stages::Stabilizer;
use crate::types::{Hypothesis, StableUpdate, Word};

/// Normalises a word for agreement checks: case and surrounding punctuation
/// do not count as disagreement ("Hello," agrees with "hello").
pub fn agreement_key(word: &str) -> String {
    word.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()
}

#[derive(Debug, Clone)]
pub struct LocalAgreement {
    n: usize,
    history: Vec<Vec<Word>>,
    committed: Vec<Word>,
}

impl LocalAgreement {
    /// `n` is how many consecutive hypotheses must agree; 2 is the usual
    /// choice. Values below 1 are treated as 1 (commit everything at once).
    pub fn new(n: usize) -> Self {
        Self {
            n: n.max(1),
            history: Vec::new(),
            committed: Vec::new(),
        }
    }

    pub fn committed(&self) -> &[Word] {
        &self.committed
    }
}

impl Default for LocalAgreement {
    fn default() -> Self {
        Self::new(2)
    }
}

impl Stabilizer for LocalAgreement {
    fn name(&self) -> &str {
        "local-agreement"
    }

    fn update(&mut self, hyp: &Hypothesis) -> StableUpdate {
        let already = self.committed.len();
        let mut newly = Vec::new();

        if hyp.is_final {
            // The final pass settles everything it has beyond what is
            // already committed.
            newly.extend(hyp.words.iter().skip(already).cloned());
        } else {
            self.history.push(hyp.words.clone());
            if self.history.len() > self.n {
                self.history.remove(0);
            }
            if self.history.len() == self.n {
                let agreed = common_prefix_len(&self.history);
                if agreed > already {
                    // Take the words from the newest hypothesis: its timings
                    // are the most informed.
                    newly.extend(hyp.words[already..agreed].iter().cloned());
                }
            }
        }

        self.committed.extend(newly.iter().cloned());
        let draft = if hyp.is_final {
            Vec::new()
        } else {
            hyp.words.iter().skip(self.committed.len()).cloned().collect()
        };

        StableUpdate {
            newly_committed: newly,
            committed: self.committed.clone(),
            draft,
            utterance_done: hyp.is_final,
        }
    }

    fn reset(&mut self) {
        self.history.clear();
        self.committed.clear();
    }
}

/// Length of the longest prefix all hypotheses share, by agreement key.
fn common_prefix_len(hyps: &[Vec<Word>]) -> usize {
    let Some(first) = hyps.first() else { return 0 };
    let mut len = 0;
    'outer: for (i, w) in first.iter().enumerate() {
        let key = agreement_key(&w.text);
        for other in &hyps[1..] {
            match other.get(i) {
                Some(o) if agreement_key(&o.text) == key => {}
                _ => break 'outer,
            }
        }
        len = i + 1;
    }
    len
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn hyp(text: &str, is_final: bool) -> Hypothesis {
        let words = text
            .split_whitespace()
            .enumerate()
            .map(|(i, t)| {
                Word::new(
                    t,
                    Duration::from_millis(i as u64 * 300),
                    Duration::from_millis(i as u64 * 300 + 250),
                )
            })
            .collect();
        Hypothesis {
            words,
            lang: None,
            is_final,
        }
    }

    fn texts(words: &[Word]) -> Vec<&str> {
        words.iter().map(|w| w.text.as_str()).collect()
    }

    #[test]
    fn commits_only_agreed_prefix() {
        let mut s = LocalAgreement::new(2);
        let u = s.update(&hyp("the quick", false));
        assert!(u.committed.is_empty());
        assert_eq!(texts(&u.draft), ["the", "quick"]);

        let u = s.update(&hyp("the quick brown", false));
        assert_eq!(texts(&u.newly_committed), ["the", "quick"]);
        assert_eq!(texts(&u.draft), ["brown"]);

        let u = s.update(&hyp("the quick brown fox", false));
        assert_eq!(texts(&u.newly_committed), ["brown"]);
        assert_eq!(texts(&u.committed), ["the", "quick", "brown"]);
    }

    #[test]
    fn disagreement_holds_back_commit() {
        let mut s = LocalAgreement::new(2);
        s.update(&hyp("I scream", false));
        let u = s.update(&hyp("ice cream", false));
        assert!(u.committed.is_empty());
        let u = s.update(&hyp("ice cream please", false));
        assert_eq!(texts(&u.committed), ["ice", "cream"]);
    }

    #[test]
    fn case_and_punctuation_still_agree() {
        let mut s = LocalAgreement::new(2);
        s.update(&hyp("Hello world", false));
        let u = s.update(&hyp("hello, world.", false));
        assert_eq!(u.committed.len(), 2);
    }

    #[test]
    fn final_commits_everything_and_committed_never_changes() {
        let mut s = LocalAgreement::new(2);
        s.update(&hyp("one two", false));
        s.update(&hyp("one two three", false));
        // The model changes its mind about committed words; they stay.
        let u = s.update(&hyp("won too three four", true));
        assert_eq!(texts(&u.committed), ["one", "two", "three", "four"]);
        assert_eq!(texts(&u.newly_committed), ["three", "four"]);
        assert!(u.draft.is_empty());
        assert!(u.utterance_done);
    }

    #[test]
    fn reset_clears_state() {
        let mut s = LocalAgreement::new(2);
        s.update(&hyp("a b", false));
        s.update(&hyp("a b", false));
        s.reset();
        assert!(s.committed().is_empty());
        let u = s.update(&hyp("c", false));
        assert!(u.committed.is_empty());
    }
}
