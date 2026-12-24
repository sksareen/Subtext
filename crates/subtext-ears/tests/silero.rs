//! Runs the real Silero model. Needs ONNX Runtime: set ORT_DYLIB_PATH
//! (see scripts/fetch-ort.sh). Without it these tests print a note and pass,
//! unless SUBTEXT_REQUIRE_ORT=1 is set.

use std::time::Duration;
use subtext_core::{AudioFrame, SpeechEvent, SpeechGate, SAMPLE_RATE};
use subtext_ears::resample::ToMono16k;
use subtext_ears::SileroGate;

fn gate() -> Option<SileroGate> {
    // Windows ships an old onnxruntime.dll in System32 that load-dynamic would pick up (and hang on).
    if cfg!(windows) && std::env::var_os("ORT_DYLIB_PATH").is_none() {
        eprintln!("skipping: set ORT_DYLIB_PATH to run Silero on Windows");
        return None;
    }
    match SileroGate::new() {
        Ok(g) => Some(g),
        Err(e) => {
            assert!(
                std::env::var_os("SUBTEXT_REQUIRE_ORT").is_none(),
                "ONNX Runtime required but unavailable: {e}"
            );
            eprintln!("skipping: {e}");
            None
        }
    }
}

fn run(g: &mut SileroGate, samples: &[f32]) -> Vec<SpeechEvent> {
    let mut out = Vec::new();
    for (i, c) in samples.chunks(320).enumerate() {
        let f = AudioFrame::new(Duration::from_secs_f64((i * 320) as f64 / 16000.0), c.to_vec());
        out.extend(g.push(&f).unwrap());
    }
    out.extend(g.flush().unwrap());
    out
}

/// xorshift noise, deterministic.
fn noise(n: usize, amp: f32) -> Vec<f32> {
    let mut x = 0x2545F491u32;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as f32 / u32::MAX as f32 * 2.0 - 1.0) * amp
        })
        .collect()
}

#[test]
fn silence_yields_no_events() {
    let Some(mut g) = gate() else { return };
    assert!(run(&mut g, &vec![0.0; 16_000 * 5]).is_empty());
}

#[test]
fn low_level_white_noise_is_not_speech() {
    let Some(mut g) = gate() else { return };
    assert!(run(&mut g, &noise(16_000 * 5, 0.02)).is_empty());
}

#[test]
fn pure_tone_is_not_speech() {
    let Some(mut g) = gate() else { return };
    let tone: Vec<f32> = (0..16_000 * 3)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin() * 0.3)
        .collect();
    assert!(run(&mut g, &tone).is_empty());
}

fn load_clip() -> Vec<f32> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/speech_en.wav");
    let mut r = hound::WavReader::open(path).unwrap();
    let spec = r.spec();
    let raw: Vec<f32> = r.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect();
    ToMono16k::new(spec.sample_rate, spec.channels as usize)
        .unwrap()
        .process(&raw)
        .unwrap()
}

#[test]
fn synthetic_speech_is_detected_with_padding() {
    let Some(mut g) = gate() else { return };
    let speech = load_clip();
    let sr = SAMPLE_RATE as usize;
    let mut audio = noise(sr, 0.003); // 1 s near-silence
    audio.extend(&speech);
    audio.extend(noise(sr, 0.003)); // 1 s tail
    let ev = run(&mut g, &audio);
    let starts: Vec<_> = ev
        .iter()
        .filter_map(|e| if let SpeechEvent::Start(t) = e { Some(*t) } else { None })
        .collect();
    let ends: Vec<_> = ev
        .iter()
        .filter_map(|e| if let SpeechEvent::End(t) = e { Some(*t) } else { None })
        .collect();
    eprintln!("starts {starts:?} ends {ends:?}");
    assert!(!starts.is_empty(), "speech not detected");
    assert_eq!(starts.len(), ends.len());
    // First detected start is near where the speech begins (1 s), not before the pad allows.
    assert!(
        starts[0] >= Duration::from_millis(700) && starts[0] <= Duration::from_millis(1400),
        "{:?}",
        starts[0]
    );
    let speech_end = Duration::from_secs_f64(1.0 + speech.len() as f64 / 16000.0);
    assert!(*ends.last().unwrap() >= speech_end - Duration::from_millis(500));
    // Speech audio is contiguous and covers most of the clip's speech.
    let total: usize = ev
        .iter()
        .map(|e| {
            if let SpeechEvent::Speech(f) = e {
                f.samples.len()
            } else {
                0
            }
        })
        .sum();
    assert!(total as f64 > speech.len() as f64 * 0.6, "{total} vs {}", speech.len());
}
