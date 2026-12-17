//! Runs clips through a backend and scores them.
//!
//! [`build_stages`] is the backend registry: add a match arm there when a real
//! backend lands. It gets the clip (so it can open the audio) and returns the
//! stages and pipeline config for that clip.

use crate::manifest::{Clip, Manifest};
use crate::metrics::{score_clip, ClipResult};
use std::time::Duration;
use subtext_core::{Error, Lang, LocalAgreement, Pipeline, PipelineConfig, Result, SpeechGate, Stages};
use subtext_fakes::{DictionaryTranslator, EnergyGate, MemorySink, ScriptedTranscriber, WavSource};

/// Names accepted by `--backend`.
/// A `+gate` suffix swaps the speech gate: `fake+silero` uses [`subtext_ears::SileroGate`]
/// (needs ONNX Runtime, see crates/subtext-ears/scripts/fetch-ort.sh) instead of `EnergyGate`.
pub const BACKENDS: &[&str] = &[
    "fake",
    "fake+silero",
    "moonshine-base",
    "parakeet-v3",
    "qwen3-asr-0.6b",
    "whisper-turbo",
    "whisper-small",
];

pub fn build_stages(backend: &str, clip: &Clip) -> Result<(Stages, PipelineConfig)> {
    match backend {
        "fake" => fake_stages(clip, Box::new(EnergyGate::default())),
        "fake+silero" => fake_stages(clip, Box::new(subtext_ears::SileroGate::new()?)),
        #[cfg(feature = "whisper")]
        "whisper-turbo" => whisper_stages(clip, "ggml-large-v3-turbo-q5_0.bin", "whisper-turbo"),
        #[cfg(feature = "whisper")]
        "whisper-small" => whisper_stages(clip, "ggml-small.bin", "whisper-small"),
        #[cfg(feature = "sherpa")]
        name if subtext_speech::Model::from_backend_name(name).is_some() => sherpa_stages(name, clip),
        other => Err(Error::Config(format!(
            "unknown backend '{other}' (available: {})",
            BACKENDS.join(", ")
        ))),
    }
}

#[cfg(feature = "whisper")]
/// Whisper (whisper.cpp) + SileroGate + LocalAgreement + DictionaryTranslator + MemorySink.
/// Model dir from SUBTEXT_MODELS (default bench/models), threads from SUBTEXT_THREADS (default 4).
fn whisper_stages(clip: &Clip, model_file: &str, name: &str) -> Result<(Stages, PipelineConfig)> {
    let dir = std::env::var("SUBTEXT_MODELS").unwrap_or_else(|_| "bench/models".into());
    let threads = std::env::var("SUBTEXT_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(4);
    let model = std::path::Path::new(&dir).join("whisper").join(model_file);
    let tr = subtext_whisper::WhisperTranscriber::new(name, model, threads, Some(Lang::new(clip.lang.clone())))?;
    let (mut stages, config) = fake_stages(clip, Box::new(subtext_ears::SileroGate::new()?))?;
    stages.transcriber = Box::new(tr);
    Ok((stages, config))
}

/// Splits `text` across `segments` in proportion to their length.
fn spread_over_segments(text: &str, segments: &[(Duration, Duration)]) -> Vec<subtext_core::Word> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let total: f64 = segments.iter().map(|(s, e)| (*e - *s).as_secs_f64()).sum();
    if tokens.is_empty() || total <= 0.0 {
        return Vec::new();
    }
    let (mut words, mut used_len, mut taken) = (Vec::new(), 0.0, 0);
    for (s, e) in segments {
        used_len += (*e - *s).as_secs_f64();
        let upto = ((tokens.len() as f64 * used_len / total).round() as usize).min(tokens.len());
        if upto > taken {
            words.extend(ScriptedTranscriber::spread(&tokens[taken..upto].join(" "), *s, *e));
            taken = upto;
        }
    }
    words
}

/// WavSource + EnergyGate + ScriptedTranscriber (reference text spread over
/// the speech segments) + LocalAgreement + DictionaryTranslator + MemorySink.
fn fake_stages(clip: &Clip, gate: Box<dyn SpeechGate>) -> Result<(Stages, PipelineConfig)> {
    let source = WavSource::open(&clip.audio_path)?;
    let segments: Vec<(Duration, Duration)> = match &clip.speech {
        Some(s) => s
            .iter()
            .map(|[a, b]| (Duration::from_secs_f64(a.max(0.0)), Duration::from_secs_f64(b.max(0.0))))
            .collect(),
        None => vec![(Duration::ZERO, source.duration())],
    };
    let script = spread_over_segments(&clip.text, &segments);
    let stages = Stages {
        source: Box::new(source),
        gate,
        transcriber: Box::new(ScriptedTranscriber::new(script).with_revision_noise(true)),
        stabilizer: Box::new(LocalAgreement::default()),
        translator: clip
            .target_lang
            .as_ref()
            .map(|_| Box::new(DictionaryTranslator::demo_en_es()) as _),
        sink: Box::new(MemorySink::new()),
    };
    let config = PipelineConfig {
        source_lang: Some(Lang::new(clip.lang.clone())),
        target_lang: clip.target_lang.as_ref().map(|t| Lang::new(t.clone())),
        ..Default::default()
    };
    Ok((stages, config))
}

#[cfg(feature = "sherpa")]
/// Real speech-to-text through sherpa-onnx (crates/subtext-speech): WavSource + SileroGate
/// (EnergyGate when `SUBTEXT_GATE=energy`) + SherpaTranscriber + LocalAgreement +
/// DictionaryTranslator (only with a target language) + MemorySink.
/// Env: `SUBTEXT_MODELS` (model directory, default `bench/models`), `SUBTEXT_THREADS` (default 4).
fn sherpa_stages(backend: &str, clip: &Clip) -> Result<(Stages, PipelineConfig)> {
    let model = subtext_speech::Model::from_backend_name(backend)
        .ok_or_else(|| Error::Config(format!("not a sherpa backend: {backend}")))?;
    let models = std::env::var_os("SUBTEXT_MODELS").unwrap_or_else(|| "bench/models".into());
    let threads = std::env::var("SUBTEXT_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(4);
    let gate: Box<dyn SpeechGate> = match std::env::var("SUBTEXT_GATE").as_deref() {
        Ok("energy") => Box::new(EnergyGate::default()),
        _ => Box::new(subtext_ears::SileroGate::new()?),
    };
    let transcriber = subtext_speech::SherpaTranscriber::new(model, std::path::Path::new(&models), threads)?;
    let stages = Stages {
        source: Box::new(WavSource::open(&clip.audio_path)?),
        gate,
        transcriber: Box::new(transcriber),
        stabilizer: Box::new(LocalAgreement::default()),
        translator: clip
            .target_lang
            .as_ref()
            .map(|_| Box::new(DictionaryTranslator::demo_en_es()) as _),
        sink: Box::new(MemorySink::new()),
    };
    let config = PipelineConfig {
        source_lang: Some(Lang::new(clip.lang.clone())),
        target_lang: clip.target_lang.as_ref().map(|t| Lang::new(t.clone())),
        ..Default::default()
    };
    Ok((stages, config))
}

/// `SUBTEXT_DECODE_INTERVAL_MS` overrides how often the pipeline re-decodes an open utterance.
/// A very large value (e.g. 3600000) means one decode per utterance, which isolates accuracy and
/// compute cost from streaming re-decode overhead.
fn decode_interval_override() -> Result<Option<u64>> {
    match std::env::var("SUBTEXT_DECODE_INTERVAL_MS") {
        Ok(v) => v
            .parse()
            .map(Some)
            .map_err(|_| Error::Config(format!("SUBTEXT_DECODE_INTERVAL_MS expects milliseconds, got '{v}'"))),
        Err(_) => Ok(None),
    }
}

pub fn run_clip(backend: &str, clip: &Clip) -> Result<ClipResult> {
    let (stages, mut config) = build_stages(backend, clip)?;
    if let Some(ms) = decode_interval_override()? {
        config.decode_interval = Duration::from_millis(ms);
    }
    let report = Pipeline::new(stages, config).run()?;
    Ok(score_clip(clip, &report))
}

/// Runs the first `limit` clips (all when None). `progress` is called before each clip.
pub fn run_manifest(
    manifest: &Manifest,
    backend: &str,
    limit: Option<usize>,
    mut progress: impl FnMut(usize, &Clip),
) -> Result<Vec<ClipResult>> {
    let n = limit.unwrap_or(usize::MAX).min(manifest.clips.len());
    manifest
        .clips
        .iter()
        .take(n)
        .enumerate()
        .map(|(i, clip)| {
            progress(i, clip);
            run_clip(backend, clip).map_err(|e| Error::Config(format!("clip '{}': {e}", clip.id)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn spreads_words_by_segment_length() {
        let w = spread_over_segments("a b c d e", &[(ms(0), ms(400)), (ms(1000), ms(1600))]);
        assert_eq!(w.len(), 5);
        assert!(w[1].end <= ms(400));
        assert!(w[2].start >= ms(1000));
        assert!(spread_over_segments("", &[(ms(0), ms(10))]).is_empty());
        assert!(spread_over_segments("a", &[]).is_empty());
    }

    #[test]
    fn unknown_backend_lists_available() {
        let clip = Clip {
            id: "x".into(),
            audio: "x.wav".into(),
            text: String::new(),
            lang: "en".into(),
            set: "s".into(),
            accent: None,
            target_lang: None,
            translation_ref: None,
            speech: None,
            audio_path: "x.wav".into(),
        };
        let err = build_stages("nope", &clip).err().unwrap().to_string();
        assert!(err.contains("fake"), "{err}");
    }
}
