//! The pipeline runner: pulls audio through the six stages on one thread and
//! records a [`RunReport`].

use crate::error::Result;
use crate::stages::{AudioSource, CaptionSink, SpeechGate, Stabilizer, Transcriber, Translator};
use crate::telemetry::{RunReport, Stage, StageCall, WordTiming};
use crate::types::{join_words, Caption, Lang, SpeechEvent, StableUpdate, TranslationRequest};
use std::time::{Duration, Instant};

/// When the translator runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranslateMode {
    /// Re-translate the committed text whenever new words commit. Lowest
    /// latency, more translator calls.
    OnCommit,
    /// Translate once per utterance, when it ends. Fewest calls.
    OnUtteranceEnd,
}

#[derive(Debug, Clone)]
pub struct PipelineConfig {
    /// How much new speech to accumulate between decode passes.
    pub decode_interval: Duration,
    /// Language of the speech, or None to let the transcriber detect it.
    pub source_lang: Option<Lang>,
    /// Caption language. None turns translation off (transcription only).
    pub target_lang: Option<Lang>,
    pub translate_mode: TranslateMode,
    /// How many earlier utterances to pass to the translator as context.
    pub context_utterances: usize,
    pub glossary: Vec<(String, String)>,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            decode_interval: Duration::from_millis(500),
            source_lang: None,
            target_lang: None,
            translate_mode: TranslateMode::OnCommit,
            context_utterances: 2,
            glossary: Vec::new(),
        }
    }
}

/// The stages a pipeline runs. Translator is optional.
pub struct Stages {
    pub source: Box<dyn AudioSource>,
    pub gate: Box<dyn SpeechGate>,
    pub transcriber: Box<dyn Transcriber>,
    pub stabilizer: Box<dyn Stabilizer>,
    pub translator: Option<Box<dyn Translator>>,
    pub sink: Box<dyn CaptionSink>,
}

pub struct Pipeline {
    stages: Stages,
    config: PipelineConfig,
    report: RunReport,
    utterance_id: u64,
    in_utterance: bool,
    since_decode: Duration,
    last_translation: Option<String>,
    history: Vec<String>,
    /// Indexes into `report.words` for the current utterance, waiting for a
    /// translation timestamp.
    pending_translation: Vec<usize>,
}

impl Pipeline {
    pub fn new(stages: Stages, config: PipelineConfig) -> Self {
        let mut backends = vec![
            (Stage::Capture, stages.source.name().to_string()),
            (Stage::Gate, stages.gate.name().to_string()),
            (Stage::Transcribe, stages.transcriber.name().to_string()),
            (Stage::Stabilize, stages.stabilizer.name().to_string()),
        ];
        if let Some(t) = &stages.translator {
            backends.push((Stage::Translate, t.name().to_string()));
        }
        backends.push((Stage::Show, stages.sink.name().to_string()));
        Self {
            stages,
            config,
            report: RunReport {
                backends,
                ..Default::default()
            },
            utterance_id: 0,
            in_utterance: false,
            since_decode: Duration::ZERO,
            last_translation: None,
            history: Vec::new(),
            pending_translation: Vec::new(),
        }
    }

    /// Runs until the source ends and returns the report.
    pub fn run(mut self) -> Result<RunReport> {
        let started = Instant::now();
        let mut stream_end = Duration::ZERO;
        loop {
            let t0 = Instant::now();
            let frame = self.stages.source.next_frame()?;
            let Some(frame) = frame else { break };
            self.call(Stage::Capture, frame.start, t0.elapsed());
            stream_end = frame.end();

            let t0 = Instant::now();
            let events = self.stages.gate.push(&frame)?;
            self.call(Stage::Gate, frame.start, t0.elapsed());
            for ev in events {
                self.handle(ev)?;
            }
        }
        let t0 = Instant::now();
        let events = self.stages.gate.flush()?;
        self.call(Stage::Gate, stream_end, t0.elapsed());
        for ev in events {
            self.handle(ev)?;
        }
        if self.in_utterance {
            // A gate that forgot to close the utterance on flush.
            self.end_utterance(stream_end)?;
        }
        self.report.audio_duration = stream_end;
        self.report.wall_time = started.elapsed();
        Ok(self.report)
    }

    fn call(&mut self, stage: Stage, stream_time: Duration, compute: Duration) {
        self.report.calls.push(StageCall {
            stage,
            stream_time,
            compute,
        });
    }

    fn handle(&mut self, ev: SpeechEvent) -> Result<()> {
        match ev {
            SpeechEvent::Start(_) => {
                if !self.in_utterance {
                    self.in_utterance = true;
                    self.utterance_id += 1;
                    self.since_decode = Duration::ZERO;
                    self.last_translation = None;
                    self.pending_translation.clear();
                }
            }
            SpeechEvent::Speech(frame) => {
                if !self.in_utterance {
                    // Tolerate gates that skip Start.
                    self.handle(SpeechEvent::Start(frame.start))?;
                }
                let t0 = Instant::now();
                self.stages.transcriber.push_audio(&frame)?;
                self.call(Stage::Transcribe, frame.start, t0.elapsed());
                self.since_decode += frame.duration();
                if self.since_decode >= self.config.decode_interval {
                    self.since_decode = Duration::ZERO;
                    self.cycle(false, frame.end())?;
                }
            }
            SpeechEvent::End(t) => {
                if self.in_utterance {
                    self.end_utterance(t)?;
                }
            }
        }
        Ok(())
    }

    fn end_utterance(&mut self, t: Duration) -> Result<()> {
        self.cycle(true, t)?;
        self.stages.transcriber.reset();
        self.stages.stabilizer.reset();
        self.in_utterance = false;
        Ok(())
    }

    /// One decode, stabilize, (maybe) translate, show cycle.
    fn cycle(&mut self, is_final: bool, stream_time: Duration) -> Result<()> {
        let t0 = Instant::now();
        let hyp = if is_final {
            self.stages.transcriber.finish()?
        } else {
            self.stages.transcriber.decode()?
        };
        let asr = t0.elapsed();
        self.call(Stage::Transcribe, stream_time, asr);

        let t0 = Instant::now();
        let update = self.stages.stabilizer.update(&hyp);
        let stab = t0.elapsed();
        self.call(Stage::Stabilize, stream_time, stab);

        // Simulated real time at which the original text reaches the screen.
        let shown_original = stream_time + asr + stab;
        for w in &update.newly_committed {
            self.pending_translation.push(self.report.words.len());
            self.report.words.push(WordTiming {
                utterance_id: self.utterance_id,
                text: w.text.clone(),
                spoken_end: w.end,
                shown_original,
                shown_translation: None,
            });
        }

        let mut shown_at = shown_original;
        if self.should_translate(&update, is_final) {
            let committed_text = join_words(&update.committed);
            if !committed_text.is_empty() {
                let t0 = Instant::now();
                let translation = self.translate(&committed_text, hyp.lang.clone())?;
                let mt = t0.elapsed();
                self.call(Stage::Translate, stream_time, mt);
                shown_at = shown_original + mt;
                for i in self.pending_translation.drain(..) {
                    self.report.words[i].shown_translation = Some(shown_at);
                }
                self.last_translation = Some(translation);
            }
        }

        let caption = Caption {
            utterance_id: self.utterance_id,
            original_committed: join_words(&update.committed),
            original_draft: join_words(&update.draft),
            translation: self.last_translation.clone(),
            is_final,
            stream_time: shown_at,
        };
        let t0 = Instant::now();
        self.stages.sink.show(&caption)?;
        self.call(Stage::Show, stream_time, t0.elapsed());
        self.report.captions.push(caption.clone());

        if is_final {
            self.report.transcript.push(caption.original_committed.clone());
            if self.config.target_lang.is_some() && self.stages.translator.is_some() {
                self.report
                    .translations
                    .push(caption.translation.clone().unwrap_or_default());
            }
            if !caption.original_committed.is_empty() {
                self.history.push(caption.original_committed);
            }
        }
        Ok(())
    }

    fn should_translate(&self, update: &StableUpdate, is_final: bool) -> bool {
        if self.stages.translator.is_none() || self.config.target_lang.is_none() {
            return false;
        }
        match self.config.translate_mode {
            TranslateMode::OnCommit => is_final || !update.newly_committed.is_empty(),
            TranslateMode::OnUtteranceEnd => is_final,
        }
    }

    fn translate(&mut self, text: &str, detected: Option<Lang>) -> Result<String> {
        let keep = self.config.context_utterances;
        let context = self.history[self.history.len().saturating_sub(keep)..].to_vec();
        let req = TranslationRequest {
            text: text.to_string(),
            source: self.config.source_lang.clone().or(detected),
            target: self.config.target_lang.clone().expect("checked by should_translate"),
            context,
            glossary: self.config.glossary.clone(),
        };
        let translator = self.stages.translator.as_mut().expect("checked by should_translate");
        Ok(translator.translate(&req)?.text)
    }
}
