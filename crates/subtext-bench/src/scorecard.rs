//! Scorecards: one JSON file per run, the quick one-liner and a markdown table.
//!
//! Units: `wer`, `cer`, `flicker`, `chrf` and group error rates are percent
//! (0 to 100). Latencies are seconds. `halluc_per_h` is hallucinated words
//! per hour of non-speech audio. `rtf` is wall time over audio time.
//!
//! Metric names in `metrics`:
//! * `wer`, `cer`: corpus-level error rate over clips scored by word and by
//!   character respectively (see [`crate::normalize`]); omitted if no clip
//!   uses that unit.
//! * `wer_accent_worst`, `accent_worst_over_median`, and the `lang`
//!   equivalents: the highest group error rate, and that over the median
//!   group's rate (omitted when the median is 0). Clips without an accent are
//!   not in any accent group.
//! * `lat_p50`, `lat_p95`, `lat_max`: speech end to committed text on screen,
//!   nearest-rank percentiles over every committed word of the corpus;
//!   `tr_lat_*` is the same for translations.
//! * `flicker`: draft words that differ from the final word at the same
//!   position, as a share of all draft words shown.
//! * `halluc_count`, `halluc_per_h`: committed words outside every `speech`
//!   segment (0.5 s tolerance), only over clips that have a `speech` field.
//! * `rtf` and `rtf_<stage>`: wall (or per-stage compute) time over audio time.
//! * `chrf`: corpus chrF (n = 6, beta = 2) against `translation_ref`.

use crate::metrics::{median, percentile, ClipResult, EditCounts, Unit};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write;
use subtext_core::{Error, Result};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupStat {
    pub clips: usize,
    pub ref_units: usize,
    pub errors: usize,
    /// Percent.
    pub error_rate: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipScore {
    pub id: String,
    pub lang: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accent: Option<String>,
    /// "word" or "char".
    pub unit: String,
    pub ref_units: usize,
    pub subs: usize,
    pub dels: usize,
    pub ins: usize,
    /// Percent.
    pub error_rate: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lat_p95: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flicker: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub halluc_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chrf: Option<f64>,
    pub rtf: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scorecard {
    /// UTC, RFC 3339.
    pub created_at: String,
    pub git_sha: Option<String>,
    pub backend: String,
    pub manifest: String,
    pub clips: usize,
    pub metrics: BTreeMap<String, f64>,
    /// group kind ("accent", "lang") -> group name -> stats.
    pub groups: BTreeMap<String, BTreeMap<String, GroupStat>>,
    pub per_clip: Vec<ClipScore>,
}

fn pct(num: usize, den: usize) -> f64 {
    100.0 * num as f64 / den.max(1) as f64
}

fn group_by(results: &[ClipResult], key: impl Fn(&ClipResult) -> Option<String>) -> BTreeMap<String, GroupStat> {
    let mut acc: BTreeMap<String, (usize, EditCounts)> = BTreeMap::new();
    for r in results {
        if let Some(k) = key(r) {
            let e = acc.entry(k).or_default();
            e.0 += 1;
            e.1.add(&r.edits);
        }
    }
    acc.into_iter()
        .map(|(k, (clips, e))| {
            (
                k,
                GroupStat {
                    clips,
                    ref_units: e.ref_len,
                    errors: e.errors(),
                    error_rate: pct(e.errors(), e.ref_len),
                },
            )
        })
        .collect()
}

/// Worst group rate, and worst over median (None if the median is 0).
fn worst_and_ratio(groups: &BTreeMap<String, GroupStat>) -> Option<(f64, Option<f64>)> {
    let rates: Vec<f64> = groups
        .values()
        .filter(|g| g.ref_units > 0)
        .map(|g| g.error_rate)
        .collect();
    let worst = rates
        .iter()
        .copied()
        .fold(None, |m: Option<f64>, r| Some(m.map_or(r, |x| x.max(r))))?;
    let med = median(&rates)?;
    Some((worst, (med > 0.0).then(|| worst / med)))
}

impl Scorecard {
    pub fn build(results: &[ClipResult], backend: &str, manifest: &str, git_sha: Option<String>) -> Self {
        let mut m: BTreeMap<String, f64> = BTreeMap::new();

        for (unit, name) in [(Unit::Word, "wer"), (Unit::Char, "cer")] {
            let mut e = EditCounts::default();
            let mut any = false;
            for r in results.iter().filter(|r| r.unit == unit) {
                e.add(&r.edits);
                any = true;
            }
            if any {
                m.insert(name.into(), pct(e.errors(), e.ref_len));
            }
        }

        let mut groups = BTreeMap::new();
        for (kind, key) in [("accent", 0), ("lang", 1)] {
            let g = group_by(results, |r| {
                if key == 0 {
                    r.accent.clone()
                } else {
                    Some(r.lang.clone())
                }
            });
            if let Some((worst, ratio)) = worst_and_ratio(&g) {
                m.insert(format!("wer_{kind}_worst"), worst);
                if let Some(ratio) = ratio {
                    m.insert(format!("{kind}_worst_over_median"), ratio);
                }
            }
            if !g.is_empty() {
                groups.insert(kind.to_string(), g);
            }
        }

        let lat: Vec<f64> = results.iter().flat_map(|r| r.latency.iter().copied()).collect();
        let tr: Vec<f64> = results.iter().flat_map(|r| r.tr_latency.iter().copied()).collect();
        for (prefix, v) in [("lat", &lat), ("tr_lat", &tr)] {
            if let (Some(p50), Some(p95), Some(max)) = (percentile(v, 0.5), percentile(v, 0.95), percentile(v, 1.0)) {
                m.insert(format!("{prefix}_p50"), p50);
                m.insert(format!("{prefix}_p95"), p95);
                m.insert(format!("{prefix}_max"), max);
            }
        }

        let drafts: usize = results.iter().map(|r| r.flicker_drafts).sum();
        let bad: usize = results.iter().map(|r| r.flicker_bad).sum();
        m.insert("flicker".into(), pct(bad, drafts));

        let hall: Vec<(usize, f64)> = results.iter().filter_map(|r| r.hallucination).collect();
        if !hall.is_empty() {
            let count: usize = hall.iter().map(|h| h.0).sum();
            let nonspeech_h: f64 = hall.iter().map(|h| h.1).sum::<f64>() / 3600.0;
            m.insert("halluc_count".into(), count as f64);
            m.insert(
                "halluc_per_h".into(),
                if nonspeech_h > 0.0 {
                    count as f64 / nonspeech_h
                } else {
                    0.0
                },
            );
        }

        let audio: f64 = results.iter().map(|r| r.audio_s).sum();
        let wall: f64 = results.iter().map(|r| r.wall_s).sum();
        if audio > 0.0 {
            m.insert("rtf".into(), wall / audio);
            let mut stage: BTreeMap<&String, f64> = BTreeMap::new();
            for r in results {
                for (k, v) in &r.stage_s {
                    *stage.entry(k).or_default() += v;
                }
            }
            for (k, v) in stage {
                m.insert(format!("rtf_{k}"), v / audio);
            }
        }

        let mut chrf = crate::metrics::ChrfStats::default();
        let mut any_chrf = false;
        for s in results.iter().filter_map(|r| r.chrf.as_ref()) {
            chrf.add(s);
            any_chrf = true;
        }
        if any_chrf {
            m.insert("chrf".into(), chrf.score());
        }

        let per_clip = results
            .iter()
            .map(|r| ClipScore {
                id: r.id.clone(),
                lang: r.lang.clone(),
                accent: r.accent.clone(),
                unit: r.unit.as_str().into(),
                ref_units: r.edits.ref_len,
                subs: r.edits.subs,
                dels: r.edits.dels,
                ins: r.edits.ins,
                error_rate: 100.0 * r.edits.rate(),
                lat_p95: percentile(&r.latency, 0.95),
                flicker: (r.flicker_drafts > 0).then(|| pct(r.flicker_bad, r.flicker_drafts)),
                halluc_count: r.hallucination.map(|h| h.0),
                chrf: r.chrf.map(|c| c.score()),
                rtf: if r.audio_s > 0.0 { r.wall_s / r.audio_s } else { 0.0 },
            })
            .collect();

        Scorecard {
            created_at: rfc3339_now(),
            git_sha,
            backend: backend.into(),
            manifest: manifest.into(),
            clips: results.len(),
            metrics: m,
            groups,
            per_clip,
        }
    }

    pub fn metric(&self, name: &str) -> Option<f64> {
        self.metrics.get(name).copied()
    }

    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref();
        let text =
            std::fs::read_to_string(path).map_err(|e| Error::Config(format!("cannot read {}: {e}", path.display())))?;
        serde_json::from_str(&text).map_err(|e| Error::Config(format!("{}: {e}", path.display())))
    }

    pub fn save(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| Error::Config(e.to_string()))?;
        std::fs::write(path, json + "\n")?;
        Ok(())
    }

    /// The single line agents read.
    pub fn quick_line(&self) -> String {
        let f = |name: &str, scale: &str, prec: usize| match self.metric(name) {
            Some(v) => format!("{v:.prec$}{scale}"),
            None => "n/a".to_string(),
        };
        format!(
            "quick-eval wer={} wer_accent_worst={} lat_p95={} flicker={} halluc_per_h={} rtf={}",
            f("wer", "%", 2),
            f("wer_accent_worst", "%", 2),
            f("lat_p95", "s", 2),
            f("flicker", "%", 1),
            f("halluc_per_h", "", 1),
            f("rtf", "", 2),
        )
    }

    pub fn to_markdown(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "# Scorecard: {} on {}\n", self.backend, self.manifest);
        let _ = writeln!(
            s,
            "{} clips, {}, git {}\n",
            self.clips,
            self.created_at,
            self.git_sha.as_deref().unwrap_or("unknown"),
        );
        let _ = writeln!(s, "| metric | value |\n|---|---:|");
        for (k, v) in &self.metrics {
            let _ = writeln!(s, "| {k} | {v:.3} |");
        }
        for (kind, g) in &self.groups {
            let _ = writeln!(
                s,
                "\n## By {kind}\n\n| {kind} | clips | ref units | errors | error rate % |\n|---|---:|---:|---:|---:|"
            );
            for (name, st) in g {
                let _ = writeln!(
                    s,
                    "| {name} | {} | {} | {} | {:.2} |",
                    st.clips, st.ref_units, st.errors, st.error_rate
                );
            }
        }
        let _ = writeln!(s, "\n## Clips\n\n| id | lang | accent | unit | ref | S | D | I | error % | lat p95 s | flicker % | halluc | chrF |\n|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
        let opt = |v: Option<f64>| v.map_or("-".to_string(), |v| format!("{v:.2}"));
        for c in &self.per_clip {
            let _ = writeln!(
                s,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {:.2} | {} | {} | {} | {} |",
                c.id,
                c.lang,
                c.accent.as_deref().unwrap_or("-"),
                c.unit,
                c.ref_units,
                c.subs,
                c.dels,
                c.ins,
                c.error_rate,
                opt(c.lat_p95),
                opt(c.flicker),
                c.halluc_count.map_or("-".to_string(), |v| v.to_string()),
                opt(c.chrf),
            );
        }
        s
    }
}

/// `git rev-parse --short HEAD`, if git and a repository are available.
pub fn git_sha() -> Option<String> {
    let out = std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let sha = String::from_utf8(out.stdout).ok()?.trim().to_string();
    (!sha.is_empty()).then_some(sha)
}

pub(crate) fn rfc3339_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    rfc3339(secs)
}

/// Formats Unix seconds as UTC RFC 3339 (civil-from-days, Howard Hinnant).
pub fn rfc3339(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{ChrfStats, EditCounts};

    pub(crate) fn result(id: &str, lang: &str, accent: Option<&str>, subs: usize, ref_len: usize) -> ClipResult {
        ClipResult {
            id: id.into(),
            lang: lang.into(),
            accent: accent.map(String::from),
            unit: Unit::for_lang(lang),
            edits: EditCounts {
                subs,
                dels: 0,
                ins: 0,
                ref_len,
            },
            latency: vec![0.5, 1.0],
            tr_latency: vec![],
            flicker_drafts: 10,
            flicker_bad: 1,
            hallucination: Some((1, 1800.0)),
            chrf: None,
            audio_s: 10.0,
            wall_s: 1.0,
            stage_s: BTreeMap::new(),
        }
    }

    #[test]
    fn rfc3339_known_dates() {
        assert_eq!(rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339(1_709_210_096), "2024-02-29T12:34:56Z");
    }

    #[test]
    fn corpus_metrics_are_pooled_not_averaged() {
        let rs = vec![
            result("a", "en", Some("us"), 1, 10),
            result("b", "en", Some("uk"), 3, 30),
            result("c", "en", Some("in"), 0, 10),
        ];
        let sc = Scorecard::build(&rs, "fake", "m.jsonl", None);
        assert_eq!(sc.clips, 3);
        // 4 errors / 50 words
        assert!((sc.metric("wer").unwrap() - 8.0).abs() < 1e-9);
        // groups: us 10%, uk 10%, in 0% -> worst 10, median 10, ratio 1
        assert!((sc.metric("wer_accent_worst").unwrap() - 10.0).abs() < 1e-9);
        assert!((sc.metric("accent_worst_over_median").unwrap() - 1.0).abs() < 1e-9);
        assert!((sc.metric("flicker").unwrap() - 10.0).abs() < 1e-9);
        // 3 words over 3 * 0.5 h = 2 per hour
        assert!((sc.metric("halluc_per_h").unwrap() - 2.0).abs() < 1e-9);
        assert!((sc.metric("rtf").unwrap() - 0.1).abs() < 1e-9);
        assert_eq!(sc.metric("lat_p95"), Some(1.0));
        assert!(sc.metric("cer").is_none());
        assert!(sc.metric("chrf").is_none());
    }

    #[test]
    fn char_languages_report_cer_and_groups_work_without_accent() {
        let rs = vec![result("a", "en", None, 1, 10), result("z", "zh", None, 2, 20)];
        let sc = Scorecard::build(&rs, "fake", "m", None);
        assert!((sc.metric("wer").unwrap() - 10.0).abs() < 1e-9);
        assert!((sc.metric("cer").unwrap() - 10.0).abs() < 1e-9);
        assert!(sc.metric("wer_accent_worst").is_none());
        assert!(sc.groups.contains_key("lang"));
        assert!(!sc.groups.contains_key("accent"));
    }

    #[test]
    fn chrf_and_quick_line() {
        let mut r = result("a", "en", Some("us"), 0, 10);
        r.chrf = Some(ChrfStats::new("hola", "hola"));
        let sc = Scorecard::build(&[r], "fake", "m", Some("abc".into()));
        assert!((sc.metric("chrf").unwrap() - 100.0).abs() < 1e-9);
        let line = sc.quick_line();
        assert_eq!(
            line,
            "quick-eval wer=0.00% wer_accent_worst=0.00% lat_p95=1.00s flicker=10.0% halluc_per_h=2.0 rtf=0.10"
        );
        assert!(!line.contains('\n'));
        assert!(sc.to_markdown().contains("| wer |"));
    }

    #[test]
    fn json_roundtrip() {
        let sc = Scorecard::build(&[result("a", "en", Some("us"), 1, 10)], "fake", "m", None);
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("sub/s.json");
        sc.save(&p).unwrap();
        assert_eq!(Scorecard::load(&p).unwrap(), sc);
    }
}
