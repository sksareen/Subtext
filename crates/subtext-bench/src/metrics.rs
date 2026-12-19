//! Metric definitions. Everything here works on one clip and keeps raw counts,
//! so the scorecard can aggregate at corpus level (total errors over total
//! reference units) instead of averaging per-clip rates.

use crate::manifest::Clip;
use crate::normalize::{self, is_char_lang};
use std::collections::{BTreeMap, HashMap};
use subtext_core::{RunReport, Stage};

/// Tolerance when matching a committed word to a speech segment, in seconds.
pub const HALLUCINATION_TOLERANCE_S: f64 = 0.5;
/// Character n-gram order and beta of chrF.
pub const CHRF_N: usize = 6;
pub const CHRF_BETA: f64 = 2.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    Word,
    Char,
}

impl Unit {
    pub fn for_lang(lang: &str) -> Self {
        if is_char_lang(lang) {
            Unit::Char
        } else {
            Unit::Word
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Unit::Word => "word",
            Unit::Char => "char",
        }
    }
}

/// Levenshtein alignment counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EditCounts {
    pub subs: usize,
    pub dels: usize,
    pub ins: usize,
    pub ref_len: usize,
}

impl EditCounts {
    pub fn errors(&self) -> usize {
        self.subs + self.dels + self.ins
    }

    /// Error rate as a fraction. With an empty reference every error is an
    /// insertion and the rate is the insertion count (denominator clamped to 1).
    pub fn rate(&self) -> f64 {
        self.errors() as f64 / self.ref_len.max(1) as f64
    }

    pub fn add(&mut self, o: &EditCounts) {
        self.subs += o.subs;
        self.dels += o.dels;
        self.ins += o.ins;
        self.ref_len += o.ref_len;
    }
}

/// Minimum-edit alignment of `hyp` against `reference`. Ties prefer
/// match/substitution, then deletion, then insertion, so counts are
/// deterministic.
pub fn edit_counts<T: PartialEq>(reference: &[T], hyp: &[T]) -> EditCounts {
    // Cell: (cost, subs, dels, ins)
    type Cell = (usize, usize, usize, usize);
    let mut prev: Vec<Cell> = (0..=hyp.len()).map(|j| (j, 0, 0, j)).collect();
    for i in 1..=reference.len() {
        let mut cur: Vec<Cell> = Vec::with_capacity(hyp.len() + 1);
        cur.push((i, 0, i, 0));
        for j in 1..=hyp.len() {
            let diag = prev[j - 1];
            let diag = if reference[i - 1] == hyp[j - 1] {
                diag
            } else {
                (diag.0 + 1, diag.1 + 1, diag.2, diag.3)
            };
            let del = (prev[j].0 + 1, prev[j].1, prev[j].2 + 1, prev[j].3);
            let ins = (cur[j - 1].0 + 1, cur[j - 1].1, cur[j - 1].2, cur[j - 1].3 + 1);
            let mut best = diag;
            if del.0 < best.0 {
                best = del;
            }
            if ins.0 < best.0 {
                best = ins;
            }
            cur.push(best);
        }
        prev = cur;
    }
    let (_, subs, dels, ins) = prev[hyp.len()];
    EditCounts {
        subs,
        dels,
        ins,
        ref_len: reference.len(),
    }
}

/// Edit counts for one clip using its unit (words or characters).
pub fn text_edits(unit: Unit, reference: &str, hyp: &str) -> EditCounts {
    match unit {
        Unit::Word => edit_counts(&normalize::words(reference), &normalize::words(hyp)),
        Unit::Char => edit_counts(&normalize::chars(reference), &normalize::chars(hyp)),
    }
}

/// Nearest-rank percentile (`p` in 0..=1) of an unsorted slice. None if empty.
pub fn percentile(values: &[f64], p: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let rank = ((p * v.len() as f64).ceil() as usize).clamp(1, v.len());
    Some(v[rank - 1])
}

pub fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    Some(if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    })
}

/// Flicker counts: draft words that do not match the final word at the same
/// position (committed length + index), over all draft words shown.
pub fn flicker_counts(report: &RunReport) -> (usize, usize) {
    let mut finals: HashMap<u64, Vec<String>> = HashMap::new();
    for c in &report.captions {
        if c.is_final {
            finals.insert(
                c.utterance_id,
                c.original_committed
                    .split_whitespace()
                    .map(normalize::normalize)
                    .collect(),
            );
        }
    }
    let (mut drafts, mut bad) = (0, 0);
    for c in &report.captions {
        let Some(fin) = finals.get(&c.utterance_id) else {
            continue;
        };
        let committed = c.original_committed.split_whitespace().count();
        for (i, d) in c.original_draft.split_whitespace().enumerate() {
            drafts += 1;
            if fin.get(committed + i) != Some(&normalize::normalize(d)) {
                bad += 1;
            }
        }
    }
    (drafts, bad)
}

/// Hallucinated committed words, and seconds of non-speech audio.
/// A word hallucinates when its `spoken_end` is outside every speech segment
/// widened by [`HALLUCINATION_TOLERANCE_S`].
pub fn hallucination(report: &RunReport, speech: &[[f64; 2]]) -> (usize, f64) {
    let count = report
        .words
        .iter()
        .filter(|w| {
            let t = w.spoken_end.as_secs_f64();
            !speech
                .iter()
                .any(|[s, e]| t >= s - HALLUCINATION_TOLERANCE_S && t <= e + HALLUCINATION_TOLERANCE_S)
        })
        .count();
    let total = report.audio_duration.as_secs_f64();
    let mut segs: Vec<[f64; 2]> = speech
        .iter()
        .map(|[s, e]| [s.clamp(0.0, total), e.clamp(0.0, total)])
        .collect();
    segs.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let (mut covered, mut cursor) = (0.0, 0.0f64);
    for [s, e] in segs {
        let s = s.max(cursor);
        if e > s {
            covered += e - s;
            cursor = e;
        }
    }
    (count, (total - covered).max(0.0))
}

/// chrF sufficient statistics, additive across clips for corpus scores.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChrfStats {
    pub matches: [u64; CHRF_N],
    pub hyp: [u64; CHRF_N],
    pub reference: [u64; CHRF_N],
}

fn ngrams(chars: &[char], n: usize) -> HashMap<&[char], u64> {
    let mut m = HashMap::new();
    if chars.len() >= n {
        for w in chars.windows(n) {
            *m.entry(w).or_insert(0) += 1;
        }
    }
    m
}

impl ChrfStats {
    /// Character n-grams over text with whitespace removed; case is kept.
    pub fn new(reference: &str, hyp: &str) -> Self {
        let r: Vec<char> = reference.chars().filter(|c| !c.is_whitespace()).collect();
        let h: Vec<char> = hyp.chars().filter(|c| !c.is_whitespace()).collect();
        let mut s = Self::default();
        for n in 1..=CHRF_N {
            let (rn, hn) = (ngrams(&r, n), ngrams(&h, n));
            s.reference[n - 1] = rn.values().sum();
            s.hyp[n - 1] = hn.values().sum();
            s.matches[n - 1] = hn.iter().map(|(g, c)| (*c).min(rn.get(g).copied().unwrap_or(0))).sum();
        }
        s
    }

    pub fn add(&mut self, o: &ChrfStats) {
        for i in 0..CHRF_N {
            self.matches[i] += o.matches[i];
            self.hyp[i] += o.hyp[i];
            self.reference[i] += o.reference[i];
        }
    }

    /// chrF on a 0 to 100 scale: precision and recall are averaged over the
    /// n-gram orders that exist on both sides, then combined as F-beta.
    /// Two empty texts score 100.
    pub fn score(&self) -> f64 {
        if self.hyp.iter().chain(self.reference.iter()).all(|c| *c == 0) {
            return 100.0;
        }
        let (mut p, mut r, mut orders) = (0.0, 0.0, 0);
        for i in 0..CHRF_N {
            if self.hyp[i] > 0 && self.reference[i] > 0 {
                p += self.matches[i] as f64 / self.hyp[i] as f64;
                r += self.matches[i] as f64 / self.reference[i] as f64;
                orders += 1;
            }
        }
        if orders == 0 {
            return 0.0;
        }
        let (p, r) = (p / orders as f64, r / orders as f64);
        if p + r == 0.0 {
            return 0.0;
        }
        let b2 = CHRF_BETA * CHRF_BETA;
        100.0 * (1.0 + b2) * p * r / (b2 * p + r)
    }
}

// COMET hook: COMET needs a neural model, so it runs outside this crate.
// An external script reads a scorecard's per-clip hypotheses/references and
// merges a `comet` entry into `metrics`; `compare` will gate it as soon as
// `bench/thresholds.json` has a `comet` band (higher is better).

pub const STAGES: [(Stage, &str); 6] = [
    (Stage::Capture, "capture"),
    (Stage::Gate, "gate"),
    (Stage::Transcribe, "transcribe"),
    (Stage::Stabilize, "stabilize"),
    (Stage::Translate, "translate"),
    (Stage::Show, "show"),
];

/// Raw per-clip measurements.
#[derive(Debug, Clone)]
pub struct ClipResult {
    pub id: String,
    pub lang: String,
    pub accent: Option<String>,
    pub unit: Unit,
    pub edits: EditCounts,
    /// Original-text latency per committed word, seconds.
    pub latency: Vec<f64>,
    /// Translation latency per committed word, seconds.
    pub tr_latency: Vec<f64>,
    pub flicker_drafts: usize,
    pub flicker_bad: usize,
    /// (hallucinated words, non-speech seconds); None without a `speech` field.
    pub hallucination: Option<(usize, f64)>,
    pub chrf: Option<ChrfStats>,
    pub audio_s: f64,
    pub wall_s: f64,
    pub stage_s: BTreeMap<String, f64>,
}

/// Scores one clip's run report against its manifest entry.
pub fn score_clip(clip: &Clip, report: &RunReport) -> ClipResult {
    let unit = Unit::for_lang(&clip.lang);
    let (flicker_drafts, flicker_bad) = flicker_counts(report);
    ClipResult {
        id: clip.id.clone(),
        lang: clip.lang.clone(),
        accent: clip.accent.clone(),
        unit,
        edits: text_edits(unit, &clip.text, &report.full_transcript()),
        latency: report
            .words
            .iter()
            .map(|w| w.original_latency().as_secs_f64())
            .collect(),
        tr_latency: report
            .words
            .iter()
            .filter_map(|w| w.translation_latency())
            .map(|d| d.as_secs_f64())
            .collect(),
        flicker_drafts,
        flicker_bad,
        hallucination: clip.speech.as_ref().map(|s| hallucination(report, s)),
        chrf: clip
            .translation_ref
            .as_ref()
            .map(|r| ChrfStats::new(r, &report.full_translation())),
        audio_s: report.audio_duration.as_secs_f64(),
        wall_s: report.wall_time.as_secs_f64(),
        stage_s: STAGES
            .iter()
            .map(|(s, n)| (n.to_string(), report.stage_compute(*s).as_secs_f64()))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use subtext_core::{Caption, WordTiming};

    fn toks(s: &str) -> Vec<&str> {
        s.split(' ').collect()
    }

    #[test]
    fn edit_counts_basic() {
        let e = edit_counts(&toks("a b c d"), &toks("a x c"));
        assert_eq!((e.subs, e.dels, e.ins, e.ref_len), (1, 1, 0, 4));
        let e = edit_counts(&toks("a b"), &toks("a b c d"));
        assert_eq!((e.subs, e.dels, e.ins), (0, 0, 2));
        let e = edit_counts::<&str>(&[], &[]);
        assert_eq!(e.errors(), 0);
        let e = edit_counts(&toks("kitten"), &toks("sitting"));
        assert_eq!(e.errors(), 1);
        let k: Vec<char> = "kitten".chars().collect();
        let s: Vec<char> = "sitting".chars().collect();
        let e = edit_counts(&k, &s);
        assert_eq!((e.subs, e.dels, e.ins), (2, 0, 1));
        assert!((e.rate() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn text_edits_normalise() {
        let e = text_edits(Unit::Word, "Hello, world!", "hello world");
        assert_eq!(e.errors(), 0);
        let e = text_edits(Unit::Char, "你好世界", "你好 世介");
        assert_eq!((e.subs, e.ref_len), (1, 4));
    }

    #[test]
    fn percentiles() {
        let v = [0.5, 0.1, 0.9, 0.3];
        assert_eq!(percentile(&v, 0.5), Some(0.3));
        assert_eq!(percentile(&v, 0.95), Some(0.9));
        assert_eq!(percentile(&v, 0.0), Some(0.1));
        assert_eq!(percentile(&[], 0.5), None);
        assert_eq!(median(&[1.0, 3.0]), Some(2.0));
        assert_eq!(median(&[1.0, 5.0, 3.0]), Some(3.0));
    }

    fn cap(utt: u64, committed: &str, draft: &str, fin: bool) -> Caption {
        Caption {
            utterance_id: utt,
            original_committed: committed.into(),
            original_draft: draft.into(),
            translation: None,
            is_final: fin,
            stream_time: Duration::ZERO,
        }
    }

    #[test]
    fn flicker_compares_by_position() {
        let report = RunReport {
            captions: vec![
                cap(1, "", "helo wor", false),   // helo wrong, wor wrong ("world" final)
                cap(1, "hello", "world", false), // world right
                cap(1, "hello world", "", true),
                cap(2, "", "Yes,", false), // normalised match
                cap(2, "yes", "", true),
            ],
            ..Default::default()
        };
        assert_eq!(flicker_counts(&report), (4, 2));
    }

    fn word(end_s: f64) -> WordTiming {
        WordTiming {
            utterance_id: 1,
            text: "w".into(),
            spoken_end: Duration::from_secs_f64(end_s),
            shown_original: Duration::from_secs_f64(end_s + 0.5),
            shown_translation: None,
        }
    }

    #[test]
    fn hallucination_uses_tolerance_and_nonspeech_time() {
        let report = RunReport {
            words: vec![word(1.2), word(2.4), word(5.0), word(9.0)],
            audio_duration: Duration::from_secs(10),
            ..Default::default()
        };
        // speech 1.0..2.0 and 1.5..2.0 (overlap): tolerance covers 0.5..2.5
        let (n, nonspeech) = hallucination(&report, &[[1.0, 2.0], [1.5, 2.0]]);
        assert_eq!(n, 2);
        assert!((nonspeech - 9.0).abs() < 1e-9);
        let (n, nonspeech) = hallucination(&report, &[]);
        assert_eq!((n, nonspeech), (4, 10.0));
    }

    #[test]
    fn chrf_identical_and_different() {
        assert!((ChrfStats::new("hola mundo", "hola mundo").score() - 100.0).abs() < 1e-9);
        assert_eq!(ChrfStats::new("", "").score(), 100.0);
        assert_eq!(ChrfStats::new("abc", "").score(), 0.0);
        let s = ChrfStats::new("hola mundo cruel", "hola mundo").score();
        assert!(s > 40.0 && s < 100.0, "{s}");
        // beta=2 weights recall: dropping words hurts more than adding them.
        let missing = ChrfStats::new("hola mundo cruel", "hola mundo").score();
        let extra = ChrfStats::new("hola mundo", "hola mundo cruel").score();
        assert!(missing < extra);
    }

    #[test]
    fn chrf_matches_sacrebleu() {
        // sacrebleu 2.6.0 CHRF() defaults (nc:6 nw:0 space:no case:mixed), corpus and sentence scores.
        let hyps = [
            "The cat sat on the mat.",
            "Hola mundo, esto es una prueba.",
            "Das ist ein kleiner Test",
        ];
        let refs = [
            "The cat is sitting on the mat.",
            "Hola, mundo. Esto es una prueba m\u{e1}s larga.",
            "Dies ist ein kleiner Test.",
        ];
        let expected = [49.6485170311433, 52.34506234692369, 81.77190042650754];
        let mut corpus = ChrfStats::default();
        for ((h, r), e) in hyps.iter().zip(refs).zip(expected) {
            let st = ChrfStats::new(r, h);
            assert!((st.score() - e).abs() < 1e-9, "{} vs {e}", st.score());
            corpus.add(&st);
        }
        assert!((corpus.score() - 59.5152836168875).abs() < 1e-9, "{}", corpus.score());
    }

    #[test]
    fn chrf_hand_computed_unigram_only() {
        // ref "ab", hyp "ac": 1-grams match 1/2 -> P=R=0.5, no higher orders overlap in existence
        // (2-grams exist on both sides with 0 matches -> P=R=0 averaged with the unigram).
        let st = ChrfStats::new("ab", "ac");
        assert_eq!(st.matches[0], 1);
        assert_eq!(st.matches[1], 0);
        // P = R = (0.5 + 0)/2 = 0.25 -> F = 0.25
        assert!((st.score() - 25.0).abs() < 1e-9);
    }
}
