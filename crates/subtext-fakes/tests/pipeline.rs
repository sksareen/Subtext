use std::time::Duration;
use subtext_core::{Lang, LocalAgreement, Pipeline, PipelineConfig, Stages};
use subtext_fakes::{DictionaryTranslator, EnergyGate, MemorySink, ScriptedTranscriber, Segment, SyntheticSource};

#[test]
fn hello_world_end_to_end() {
    let words: Vec<String> = "hello world how are you".split(' ').map(String::from).collect();
    let script = vec![
        Segment::Silence(Duration::from_millis(1000)),
        Segment::Speech {
            words,
            word_dur: Duration::from_millis(250),
        },
        Segment::Silence(Duration::from_millis(1500)),
    ];
    let source = SyntheticSource::new(script, 20);
    let reference = source.reference_words();
    let first_word_start = reference[0].start;
    let sink = MemorySink::new();
    let stages = Stages {
        source: Box::new(source),
        gate: Box::new(EnergyGate::default()),
        transcriber: Box::new(ScriptedTranscriber::new(reference).with_revision_noise(true)),
        stabilizer: Box::new(LocalAgreement::default()),
        translator: Some(Box::new(DictionaryTranslator::demo_en_es())),
        sink: Box::new(sink.clone()),
    };
    let config = PipelineConfig {
        target_lang: Some(Lang::new("es")),
        ..Default::default()
    };
    let report = Pipeline::new(stages, config).run().unwrap();

    assert_eq!(report.full_transcript(), "hello world how are you");
    assert_eq!(report.full_translation(), "hola mundo cómo estás tú");

    assert_eq!(report.words.len(), 5);
    for w in &report.words {
        let lat = w.original_latency();
        assert!(lat < Duration::from_millis(1500), "{} latency {lat:?}", w.text);
        let tl = w.translation_latency().expect("translated");
        assert!(
            tl < Duration::from_millis(1500),
            "{} translation latency {tl:?}",
            w.text
        );
    }

    let captions = sink.captions();
    assert_eq!(captions.len(), report.captions.len());
    assert!(!captions.is_empty());
    assert!(
        captions.iter().all(|c| c.stream_time >= first_word_start),
        "caption during leading silence"
    );
    assert!(captions.last().unwrap().is_final);
    // Revision noise produced at least one draft that later changed.
    assert!(captions.iter().any(|c| !c.original_draft.is_empty()));
}
