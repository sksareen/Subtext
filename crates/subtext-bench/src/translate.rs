//! Text-only translation eval: `subtext-bench translate --pairs PATH --backend hymt2|nllb`.
//!
//! Pairs come from `bench/datasets/fleurs_mt.py` (JSONL `{id, src_lang, tgt_lang, src, ref}`).
//! Reports corpus chrF2 per direction and overall plus per-sentence latency p50/p95.
//!
//! The result is saved as a normal [`Scorecard`] so `compare` works unchanged: `metrics`
//! has `chrf` (overall corpus chrF), `chrf_<src>-<tgt>` per direction, `tr_lat_p50`,
//! `tr_lat_p95` and `tr_lat_mean` (seconds per sentence); `per_clip` holds one entry per
//! sentence with its chrF. Translations are written next to it as `<out>.hyp.jsonl`.

use crate::metrics::{percentile, ChrfStats};
use crate::scorecard::{git_sha, ClipScore, Scorecard};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;
use subtext_core::{Error, Lang, Result, TranslationRequest, Translator};

/// Names accepted by `translate --backend`.
pub const TRANSLATE_BACKENDS: &[&str] = &["hymt2", "nllb"];

#[derive(Debug, Clone, Deserialize)]
pub struct Pair {
    pub id: String,
    pub src_lang: String,
    pub tgt_lang: String,
    pub src: String,
    #[serde(rename = "ref")]
    pub reference: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Hyp {
    pub id: String,
    pub src_lang: String,
    pub tgt_lang: String,
    pub hyp: String,
    pub seconds: f64,
}

pub fn load_pairs(path: &str) -> Result<Vec<Pair>> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::Config(format!("cannot read {path}: {e}")))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(i, l)| serde_json::from_str(l).map_err(|e| Error::Config(format!("{path}:{}: {e}", i + 1))))
        .collect()
}

pub fn make_translator(backend: &str) -> Result<Box<dyn Translator>> {
    match backend {
        #[cfg(feature = "mt")]
        "hymt2" => Ok(Box::new(subtext_translate::HyMtTranslator::from_default()?)),
        #[cfg(feature = "mt")]
        "nllb" => Ok(Box::new(subtext_translate::NllbTranslator::from_default()?)),
        other => Err(Error::Config(format!(
            "unknown translate backend '{other}' (available: {})",
            TRANSLATE_BACKENDS.join(", ")
        ))),
    }
}

/// Translates the first `limit` pairs, timing each sentence.
pub fn run_pairs(
    t: &mut dyn Translator,
    pairs: &[Pair],
    limit: Option<usize>,
    mut progress: impl FnMut(usize, &Pair),
) -> Result<Vec<Hyp>> {
    let n = limit.unwrap_or(usize::MAX).min(pairs.len());
    pairs
        .iter()
        .take(n)
        .enumerate()
        .map(|(i, p)| {
            progress(i, p);
            let req = TranslationRequest {
                text: p.src.clone(),
                source: Some(Lang::new(p.src_lang.clone())),
                target: Lang::new(p.tgt_lang.clone()),
                context: vec![],
                glossary: vec![],
            };
            let start = Instant::now();
            let out = t.translate(&req)?;
            Ok(Hyp {
                id: p.id.clone(),
                src_lang: p.src_lang.clone(),
                tgt_lang: p.tgt_lang.clone(),
                hyp: out.text,
                seconds: start.elapsed().as_secs_f64(),
            })
        })
        .collect()
}

/// Builds a scorecard from references (`pairs`) and hypotheses (same order, possibly fewer).
pub fn score(pairs: &[Pair], hyps: &[Hyp], backend: &str, pairs_path: &str, sha: Option<String>) -> Scorecard {
    let mut overall = ChrfStats::default();
    let mut by_dir: BTreeMap<String, ChrfStats> = BTreeMap::new();
    let mut lat: Vec<f64> = Vec::new();
    let mut per_clip = Vec::new();
    for (p, h) in pairs.iter().zip(hyps) {
        let st = ChrfStats::new(&p.reference, &h.hyp);
        overall.add(&st);
        by_dir
            .entry(format!("{}-{}", p.src_lang, p.tgt_lang))
            .or_default()
            .add(&st);
        lat.push(h.seconds);
        per_clip.push(ClipScore {
            id: format!("{}:{}-{}", p.id, p.src_lang, p.tgt_lang),
            lang: p.tgt_lang.clone(),
            accent: None,
            unit: "char".into(),
            ref_units: p.reference.chars().filter(|c| !c.is_whitespace()).count(),
            subs: 0,
            dels: 0,
            ins: 0,
            error_rate: 0.0,
            lat_p95: Some(h.seconds),
            flicker: None,
            halluc_count: None,
            chrf: Some(st.score()),
            rtf: 0.0,
        });
    }
    let mut metrics = BTreeMap::new();
    metrics.insert("chrf".to_string(), overall.score());
    for (dir, st) in &by_dir {
        metrics.insert(format!("chrf_{dir}"), st.score());
    }
    if let (Some(p50), Some(p95), Some(max)) = (percentile(&lat, 0.5), percentile(&lat, 0.95), percentile(&lat, 1.0)) {
        metrics.insert("tr_lat_p50".into(), p50);
        metrics.insert("tr_lat_p95".into(), p95);
        metrics.insert("tr_lat_max".into(), max);
        metrics.insert("tr_lat_mean".into(), lat.iter().sum::<f64>() / lat.len() as f64);
    }
    Scorecard {
        created_at: crate::scorecard::rfc3339_now(),
        git_sha: sha,
        backend: backend.into(),
        manifest: pairs_path.into(),
        clips: per_clip.len(),
        metrics,
        groups: BTreeMap::new(),
        per_clip,
    }
}

/// Entry point used by the CLI.
pub fn run_translate(pairs_path: &str, backend: &str, limit: Option<usize>, out: Option<&str>) -> Result<Scorecard> {
    let pairs = load_pairs(pairs_path)?;
    let mut t = make_translator(backend)?;
    // Warm-up so model load / first-call costs do not land in the first sentence's latency.
    if let Some(p) = pairs.first() {
        let _ = run_pairs(t.as_mut(), std::slice::from_ref(p), None, |_, _| {})?;
    }
    let total = limit.unwrap_or(usize::MAX).min(pairs.len());
    let hyps = run_pairs(t.as_mut(), &pairs, limit, |i, p| {
        eprintln!("[{}/{}] {}-{} {}", i + 1, total, p.src_lang, p.tgt_lang, p.id)
    })?;
    let card = score(&pairs, &hyps, backend, pairs_path, git_sha());
    if let Some(out) = out {
        card.save(out)?;
        let body: String = hyps
            .iter()
            .filter_map(|h| serde_json::to_string(h).ok())
            .map(|l| l + "\n")
            .collect();
        std::fs::write(format!("{out}.hyp.jsonl"), body)?;
    }
    Ok(card)
}

/// Markdown summary: overall, per direction, latency.
pub fn report(card: &Scorecard) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "# Translate: {} on {} ({} sentences)\n",
        card.backend, card.manifest, card.clips
    );
    let _ = writeln!(s, "| direction | chrF |\n|---|---:|");
    for (k, v) in &card.metrics {
        if let Some(d) = k.strip_prefix("chrf_") {
            let _ = writeln!(s, "| {d} | {v:.2} |");
        }
    }
    let g = |k: &str| card.metric(k).unwrap_or(f64::NAN);
    let _ = writeln!(
        s,
        "\nchrF overall {:.2}; latency per sentence p50 {:.3}s p95 {:.3}s mean {:.3}s",
        g("chrf"),
        g("tr_lat_p50"),
        g("tr_lat_p95"),
        g("tr_lat_mean")
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Echo;
    impl Translator for Echo {
        fn name(&self) -> &str {
            "echo"
        }
        fn translate(&mut self, r: &TranslationRequest) -> Result<subtext_core::Translation> {
            Ok(subtext_core::Translation { text: r.text.clone() })
        }
    }

    fn pair(src: &str, reference: &str) -> Pair {
        Pair {
            id: "1".into(),
            src_lang: "en".into(),
            tgt_lang: "es".into(),
            src: src.into(),
            reference: reference.into(),
        }
    }

    #[test]
    fn scores_directions_and_latency() {
        let pairs = vec![pair("hola mundo", "hola mundo"), pair("adios", "hasta luego")];
        let hyps = run_pairs(&mut Echo, &pairs, None, |_, _| {}).unwrap();
        let card = score(&pairs, &hyps, "echo", "p.jsonl", None);
        assert_eq!(card.clips, 2);
        assert!(card.metric("chrf").unwrap() > 0.0 && card.metric("chrf").unwrap() < 100.0);
        assert!(card.metric("chrf_en-es").is_some());
        assert!(card.metric("tr_lat_p95").is_some());
        assert!(report(&card).contains("en-es"));
    }

    #[test]
    fn limit_and_bad_input() {
        let pairs = vec![pair("a", "a"), pair("b", "b")];
        assert_eq!(run_pairs(&mut Echo, &pairs, Some(1), |_, _| {}).unwrap().len(), 1);
        assert!(load_pairs("/no/such/file").is_err());
        assert!(make_translator("nope").is_err());
    }
}
