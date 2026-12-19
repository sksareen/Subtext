//! The merge gate: compare two scorecards against noise bands.
//!
//! `bench/thresholds.json` maps metric names to bands:
//! `{"wer": {"abs": 0.3}, "lat_p95": {"rel": 0.10}, "chrf": {"abs": 1.0, "higher_is_better": true}}`.
//! A metric regresses when it moves in the bad direction by more than the
//! band: `abs` is in the metric's own unit, `rel` is a fraction of the base
//! value; when both are given the larger allowance applies. Metrics without a
//! band are not gated. A gated metric present in base but missing in the new
//! scorecard is a regression; one missing in base is skipped.

use crate::scorecard::Scorecard;
use serde::Deserialize;
use std::collections::BTreeMap;
use subtext_core::{Error, Result};

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Band {
    pub abs: Option<f64>,
    pub rel: Option<f64>,
    #[serde(default)]
    pub higher_is_better: bool,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(transparent)]
pub struct Thresholds(pub BTreeMap<String, Band>);

impl Thresholds {
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref();
        let text =
            std::fs::read_to_string(path).map_err(|e| Error::Config(format!("cannot read {}: {e}", path.display())))?;
        serde_json::from_str(&text).map_err(|e| Error::Config(format!("{}: {e}", path.display())))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Ok,
    Improved,
    Regression,
    MissingInNew,
}

#[derive(Debug, Clone)]
pub struct Row {
    pub metric: String,
    pub base: f64,
    pub new: Option<f64>,
    /// Allowed worsening.
    pub allowance: f64,
    pub status: Status,
}

#[derive(Debug, Clone)]
pub struct Comparison {
    pub rows: Vec<Row>,
    pub warnings: Vec<String>,
}

impl Comparison {
    pub fn regressions(&self) -> Vec<&Row> {
        self.rows
            .iter()
            .filter(|r| matches!(r.status, Status::Regression | Status::MissingInNew))
            .collect()
    }

    pub fn report(&self) -> String {
        let mut s = String::new();
        for w in &self.warnings {
            s.push_str(&format!("warning: {w}\n"));
        }
        for r in &self.rows {
            let tag = match r.status {
                Status::Ok => "ok        ",
                Status::Improved => "improved  ",
                Status::Regression => "REGRESSION",
                Status::MissingInNew => "MISSING   ",
            };
            match r.new {
                Some(n) => s.push_str(&format!(
                    "{tag} {:<22} {:>10.3} -> {:>10.3}  (delta {:+.3}, allowed {:.3})\n",
                    r.metric,
                    r.base,
                    n,
                    n - r.base,
                    r.allowance
                )),
                None => s.push_str(&format!("{tag} {:<22} {:>10.3} -> missing\n", r.metric, r.base)),
            }
        }
        let n = self.regressions().len();
        if n == 0 {
            s.push_str("compare: no regressions\n");
        } else {
            s.push_str(&format!("compare: {n} regression(s)\n"));
        }
        s
    }
}

pub fn compare(base: &Scorecard, new: &Scorecard, thresholds: &Thresholds) -> Comparison {
    let mut warnings = Vec::new();
    if base.manifest != new.manifest {
        warnings.push(format!("manifests differ ({} vs {})", base.manifest, new.manifest));
    }
    if base.clips != new.clips {
        warnings.push(format!("clip counts differ ({} vs {})", base.clips, new.clips));
    }
    let mut rows = Vec::new();
    for (name, band) in &thresholds.0 {
        let Some(b) = base.metric(name) else { continue };
        let allowance = match (band.abs, band.rel) {
            (Some(a), Some(r)) => a.max(r * b.abs()),
            (Some(a), None) => a,
            (None, Some(r)) => r * b.abs(),
            (None, None) => 0.0,
        };
        let Some(n) = new.metric(name) else {
            rows.push(Row {
                metric: name.clone(),
                base: b,
                new: None,
                allowance,
                status: Status::MissingInNew,
            });
            continue;
        };
        // Positive worsening means the metric got worse.
        let worsening = if band.higher_is_better { b - n } else { n - b };
        let status = if worsening > allowance + 1e-9 {
            Status::Regression
        } else if worsening < -1e-9 {
            Status::Improved
        } else {
            Status::Ok
        };
        rows.push(Row {
            metric: name.clone(),
            base: b,
            new: Some(n),
            allowance,
            status,
        });
    }
    Comparison { rows, warnings }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(metrics: &[(&str, f64)]) -> Scorecard {
        Scorecard {
            created_at: "t".into(),
            git_sha: None,
            backend: "fake".into(),
            manifest: "m".into(),
            clips: 1,
            metrics: metrics.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
            groups: Default::default(),
            per_clip: vec![],
        }
    }

    fn th() -> Thresholds {
        serde_json::from_str(
            r#"{"wer":{"abs":0.3},"lat_p95":{"rel":0.1},"chrf":{"abs":1.0,"higher_is_better":true},"flicker":{"abs":1.0}}"#,
        )
        .unwrap()
    }

    fn status(c: &Comparison, m: &str) -> Status {
        c.rows.iter().find(|r| r.metric == m).unwrap().status
    }

    #[test]
    fn within_noise_is_ok_and_beyond_is_regression() {
        let base = card(&[("wer", 3.0), ("lat_p95", 1.0), ("chrf", 50.0), ("flicker", 2.0)]);
        let new = card(&[("wer", 3.25), ("lat_p95", 1.2), ("chrf", 48.5), ("flicker", 1.0)]);
        let c = compare(&base, &new, &th());
        assert_eq!(status(&c, "wer"), Status::Ok);
        assert_eq!(status(&c, "lat_p95"), Status::Regression);
        assert_eq!(status(&c, "chrf"), Status::Regression);
        assert_eq!(status(&c, "flicker"), Status::Improved);
        assert_eq!(c.regressions().len(), 2);
        assert!(c.report().contains("REGRESSION"));
    }

    #[test]
    fn exactly_at_the_band_passes_and_higher_is_better_improves() {
        let base = card(&[("wer", 3.0), ("chrf", 50.0)]);
        let new = card(&[("wer", 3.3), ("chrf", 60.0)]);
        let c = compare(&base, &new, &th());
        assert_eq!(status(&c, "wer"), Status::Ok);
        assert_eq!(status(&c, "chrf"), Status::Improved);
        assert!(c.regressions().is_empty());
    }

    #[test]
    fn missing_metrics() {
        let base = card(&[("wer", 3.0), ("chrf", 50.0)]);
        let new = card(&[("wer", 3.0)]);
        let c = compare(&base, &new, &th());
        assert_eq!(status(&c, "chrf"), Status::MissingInNew);
        assert_eq!(c.regressions().len(), 1);
        // Missing in base: skipped entirely.
        let c = compare(&new, &base, &th());
        assert!(c.rows.iter().all(|r| r.metric != "lat_p95"));
        assert!(c.regressions().is_empty());
    }

    #[test]
    fn warns_on_different_manifests() {
        let mut other = card(&[("wer", 1.0)]);
        other.manifest = "other".into();
        other.clips = 5;
        let c = compare(&card(&[("wer", 1.0)]), &other, &th());
        assert_eq!(c.warnings.len(), 2);
    }
}
