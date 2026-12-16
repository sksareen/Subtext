//! Golden clips: tiny synthetic WAVs with known transcripts. They exercise the
//! harness and the gate without any model or dataset.

use crate::manifest::{Clip, Manifest};
use std::f32::consts::TAU;
use std::path::Path;
use std::time::Duration;
use subtext_core::{Error, Result, SAMPLE_RATE};
use subtext_fakes::{write_wav, Segment, SyntheticSource};

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

fn speech(text: &str, word_ms: u64) -> Segment {
    Segment::Speech {
        words: text.split_whitespace().map(String::from).collect(),
        word_dur: ms(word_ms),
    }
}

struct Spec {
    id: &'static str,
    text: &'static str,
    lang: &'static str,
    accent: &'static str,
    target: Option<(&'static str, &'static str)>,
    script: Vec<Segment>,
}

fn specs() -> Vec<Spec> {
    vec![
        Spec {
            id: "g01-hello-world",
            text: "hello world",
            lang: "en",
            accent: "us",
            target: Some(("es", "hola mundo")),
            script: vec![
                Segment::Silence(ms(500)),
                speech("hello world", 300),
                Segment::Silence(ms(1000)),
            ],
        },
        Spec {
            id: "g02-greeting",
            text: "hello how are you today my friend",
            lang: "en",
            accent: "uk",
            target: Some(("es", "hola cómo estás tú hoy mi amigo")),
            script: vec![
                Segment::Silence(ms(800)),
                speech("hello how are you today my friend", 280),
                Segment::Silence(ms(1200)),
            ],
        },
        Spec {
            id: "g03-long",
            text: "thank you for the meeting today we start the work tomorrow in the morning",
            lang: "en",
            accent: "in",
            target: None,
            script: vec![
                Segment::Silence(ms(300)),
                speech(
                    "thank you for the meeting today we start the work tomorrow in the morning",
                    260,
                ),
                Segment::Silence(ms(600)),
            ],
        },
        Spec {
            id: "g04-no-lead",
            text: "good morning",
            lang: "en",
            accent: "au",
            target: Some(("es", "buen día")),
            script: vec![speech("good morning", 350), Segment::Silence(ms(500))],
        },
        Spec {
            id: "g05-two-utterances",
            text: "good morning thank you friend",
            lang: "en",
            accent: "us",
            target: None,
            script: vec![
                Segment::Silence(ms(400)),
                speech("good morning", 300),
                Segment::Silence(ms(1200)),
                speech("thank you friend", 300),
                Segment::Silence(ms(800)),
            ],
        },
        Spec {
            id: "g06-silence",
            text: "",
            lang: "en",
            accent: "us",
            target: None,
            script: vec![Segment::Silence(ms(3000))],
        },
        Spec {
            id: "g07-music",
            text: "",
            lang: "en",
            accent: "uk",
            target: None,
            script: vec![],
        },
        Spec {
            id: "g08-zh",
            text: "你好世界",
            lang: "zh",
            accent: "mandarin",
            target: None,
            script: vec![
                Segment::Silence(ms(500)),
                speech("你好世界", 1200),
                Segment::Silence(ms(1000)),
            ],
        },
    ]
}

/// Sustained chord with a slow vibrato: loud, tonal, and not speech.
fn music(seconds: f32) -> Vec<f32> {
    let n = (seconds * SAMPLE_RATE as f32) as usize;
    (0..n)
        .map(|i| {
            let t = i as f32 / SAMPLE_RATE as f32;
            let vib = 1.0 + 0.003 * (TAU * 5.0 * t).sin();
            0.12 * [196.0f32, 247.0, 294.0]
                .iter()
                .map(|f| (TAU * f * vib * t).sin())
                .sum::<f32>()
        })
        .collect()
}

fn round3(d: Duration) -> f64 {
    (d.as_secs_f64() * 1000.0).round() / 1000.0
}

/// Writes the golden WAV clips and `manifest.jsonl` into `out`.
pub fn make_golden(out: &Path) -> Result<Vec<Clip>> {
    std::fs::create_dir_all(out).map_err(Error::Io)?;
    let mut clips = Vec::new();
    for spec in specs() {
        let (samples, segments) = if spec.id == "g07-music" {
            (music(5.0), Some(vec![]))
        } else {
            let src = SyntheticSource::new(spec.script.clone(), 20);
            let segs = src
                .speech_segments()
                .into_iter()
                .map(|(s, e)| [round3(s), round3(e)])
                .collect::<Vec<_>>();
            (src.samples().to_vec(), Some(segs))
        };
        let audio = format!("{}.wav", spec.id);
        write_wav(out.join(&audio), &samples)?;
        clips.push(Clip {
            id: spec.id.into(),
            audio,
            text: spec.text.into(),
            lang: spec.lang.into(),
            set: "golden-synthetic".into(),
            accent: Some(spec.accent.into()),
            target_lang: spec.target.map(|t| t.0.into()),
            translation_ref: spec.target.map(|t| t.1.into()),
            speech: segments,
            audio_path: out.join(format!("{}.wav", spec.id)),
        });
    }
    Manifest::write(out.join("manifest.jsonl"), &clips)?;
    Ok(clips)
}
