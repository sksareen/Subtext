//! Captures audio, runs the Silero gate, writes a WAV and prints speech segments.
//!
//! ```text
//! ears-probe [--secs N] [--pid PID] [--out probe.wav]   # capture (macOS / Windows)
//! ears-probe --wav input.wav [--out probe.wav]          # run VAD on a file (any OS)
//! ears-probe --list                                     # list capture sources
//! ```
//! Needs ONNX Runtime: export ORT_DYLIB_PATH (see scripts/fetch-ort.sh) unless built
//! with `--features ort-download`.

use std::time::{Duration, Instant};
use subtext_core::{AudioFrame, AudioSource, SpeechEvent, SpeechGate};
use subtext_ears::resample::ToMono16k;
use subtext_ears::{list_sources, CaptureSource, SileroGate, Target};

struct Args {
    secs: f64,
    pid: Option<u32>,
    out: String,
    wav: Option<String>,
    list: bool,
}

fn parse() -> Args {
    let mut a = Args {
        secs: 10.0,
        pid: None,
        out: "probe.wav".into(),
        wav: None,
        list: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| panic!("{k} needs a value"));
        match k.as_str() {
            "--secs" => a.secs = val().parse().expect("--secs number"),
            "--pid" => a.pid = Some(val().parse().expect("--pid number")),
            "--out" => a.out = val(),
            "--wav" => a.wav = Some(val()),
            "--list" => a.list = true,
            other => panic!("unknown argument {other}"),
        }
    }
    a
}

fn read_wav(path: &str) -> Vec<f32> {
    let mut r = hound::WavReader::open(path).expect("open wav");
    let spec = r.spec();
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().map(|s| s.unwrap()).collect(),
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>().map(|s| s.unwrap() as f32 / scale).collect()
        }
    };
    ToMono16k::new(spec.sample_rate, spec.channels as usize)
        .unwrap()
        .process(&raw)
        .unwrap()
}

fn main() {
    let args = parse();
    if args.list {
        for s in list_sources() {
            println!("{:<12} {}", s.id, s.name);
        }
        return;
    }
    let mut gate = SileroGate::new().expect("silero gate");
    let mut all: Vec<f32> = Vec::new();
    let mut events: Vec<SpeechEvent> = Vec::new();

    if let Some(path) = &args.wav {
        let samples = read_wav(path);
        for (i, c) in samples.chunks(320).enumerate() {
            let f = AudioFrame::new(Duration::from_secs_f64((i * 320) as f64 / 16000.0), c.to_vec());
            events.extend(gate.push(&f).unwrap());
        }
        all = samples;
    } else {
        let target = args.pid.map_or(Target::System, Target::Process);
        let mut src = CaptureSource::open(target).expect("open capture");
        eprintln!("capturing {} for {} s ...", src.name(), args.secs);
        let t0 = Instant::now();
        let stop = src.stop_handle();
        let secs = args.secs;
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs_f64(secs));
            stop.stop();
        });
        while let Some(f) = src.next_frame().expect("frame") {
            all.extend_from_slice(&f.samples);
            events.extend(gate.push(&f).unwrap());
        }
        eprintln!(
            "captured {:.1} s of audio in {:.1} s wall, {} samples dropped",
            all.len() as f64 / 16000.0,
            t0.elapsed().as_secs_f64(),
            src.dropped_samples()
        );
    }
    events.extend(gate.flush().unwrap());

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(&args.out, spec).expect("create wav");
    for s in &all {
        w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16).unwrap();
    }
    w.finalize().unwrap();

    let peak = all.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    println!(
        "wrote {} ({:.1} s, peak {:.3})",
        args.out,
        all.len() as f64 / 16000.0,
        peak
    );
    let mut start = None;
    let mut n = 0;
    for e in &events {
        match e {
            SpeechEvent::Start(t) => start = Some(*t),
            SpeechEvent::End(t) => {
                n += 1;
                println!(
                    "segment {n}: {:.2}s - {:.2}s",
                    start.unwrap_or_default().as_secs_f64(),
                    t.as_secs_f64()
                );
            }
            SpeechEvent::Speech(_) => {}
        }
    }
    if n == 0 {
        println!("no speech segments");
    }
}
