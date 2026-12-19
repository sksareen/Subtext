use subtext_bench::compare::{compare, Thresholds};
use subtext_bench::golden::make_golden;
use subtext_bench::manifest::Manifest;
use subtext_bench::runner::run_manifest;
use subtext_bench::scorecard::Scorecard;

fn golden_card(dir: &std::path::Path) -> Scorecard {
    make_golden(dir).unwrap();
    let m = Manifest::load(dir.join("manifest.jsonl")).unwrap();
    assert_eq!(m.clips.len(), 8);
    let results = run_manifest(&m, "fake", None, |_, _| {}).unwrap();
    Scorecard::build(&results, "fake", "manifest.jsonl", None)
}

#[test]
fn golden_run_is_clean() {
    let dir = tempfile::tempdir().unwrap();
    let card = golden_card(dir.path());
    assert_eq!(card.metric("wer"), Some(0.0));
    assert_eq!(card.metric("cer"), Some(0.0));
    assert_eq!(card.metric("halluc_count"), Some(0.0));
    assert_eq!(card.metric("chrf"), Some(100.0));
    assert!(card.metric("lat_p95").unwrap() < 1.5);
    assert!(card.metric("tr_lat_p95").unwrap() < 1.5);
    // Revision noise shows up as flicker, but not everything flickers.
    let flicker = card.metric("flicker").unwrap();
    assert!(flicker > 0.0 && flicker < 100.0, "{flicker}");
    assert!(card.quick_line().starts_with("quick-eval wer=0.00%"));
}

#[test]
fn regression_is_caught_by_the_gate() {
    let dir = tempfile::tempdir().unwrap();
    let base = golden_card(dir.path());
    let thresholds: Thresholds = serde_json::from_str(include_str!("../../../bench/thresholds.json")).unwrap();
    assert!(compare(&base, &base, &thresholds).regressions().is_empty());

    let mut worse = base.clone();
    *worse.metrics.get_mut("wer").unwrap() += 0.5;
    *worse.metrics.get_mut("lat_p95").unwrap() *= 1.2;
    let c = compare(&base, &worse, &thresholds);
    let names: Vec<&str> = c.regressions().iter().map(|r| r.metric.as_str()).collect();
    assert_eq!(names, ["lat_p95", "wer"]);
}

#[test]
fn hallucinations_on_music_are_detected() {
    // A transcriber that invents words over non-speech audio must be flagged.
    use std::time::Duration;
    use subtext_bench::manifest::Clip;
    use subtext_bench::metrics::score_clip;
    use subtext_core::{RunReport, WordTiming};
    let clip = Clip {
        id: "m".into(),
        audio: "m.wav".into(),
        text: String::new(),
        lang: "en".into(),
        set: "s".into(),
        accent: None,
        target_lang: None,
        translation_ref: None,
        speech: Some(vec![]),
        audio_path: "m.wav".into(),
    };
    let report = RunReport {
        audio_duration: Duration::from_secs(36),
        transcript: vec!["thanks for watching".into()],
        words: vec![WordTiming {
            utterance_id: 1,
            text: "thanks".into(),
            spoken_end: Duration::from_secs(2),
            shown_original: Duration::from_secs(3),
            shown_translation: None,
        }],
        ..Default::default()
    };
    let r = score_clip(&clip, &report);
    assert_eq!(r.hallucination, Some((1, 36.0)));
    let card = Scorecard::build(&[r], "x", "m", None);
    assert!((card.metric("halluc_per_h").unwrap() - 100.0).abs() < 1e-9);
}
