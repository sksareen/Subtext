use crate::{DictionaryTranslator, EnergyGate, ScriptedTranscriber, Segment, StdoutSink, SyntheticSource};
use std::time::Duration;
use subtext_core::{CaptionSink, Lang, LocalAgreement, PipelineConfig, Stages};

/// A ready pipeline that "speaks" `words` after half a second of silence,
/// prints captions to stdout, and translates to `target` when given.
pub fn demo_stages(words: &[&str], target: Option<&str>) -> (Stages, PipelineConfig) {
    demo_stages_with_sink(words, target, Box::new(StdoutSink))
}

/// Same as [`demo_stages`] with a caller-chosen sink.
pub fn demo_stages_with_sink(
    words: &[&str],
    target: Option<&str>,
    sink: Box<dyn CaptionSink>,
) -> (Stages, PipelineConfig) {
    let script = vec![
        Segment::Silence(Duration::from_millis(500)),
        Segment::Speech {
            words: words.iter().map(|w| w.to_string()).collect(),
            word_dur: Duration::from_millis(300),
        },
        Segment::Silence(Duration::from_millis(1000)),
    ];
    let source = SyntheticSource::new(script, 20);
    let transcriber = ScriptedTranscriber::new(source.reference_words()).with_revision_noise(true);
    let stages = Stages {
        source: Box::new(source),
        gate: Box::new(EnergyGate::default()),
        transcriber: Box::new(transcriber),
        stabilizer: Box::new(LocalAgreement::default()),
        translator: target.map(|_| Box::new(DictionaryTranslator::demo_en_es()) as _),
        sink,
    };
    let config = PipelineConfig {
        target_lang: target.map(Lang::new),
        ..Default::default()
    };
    (stages, config)
}
