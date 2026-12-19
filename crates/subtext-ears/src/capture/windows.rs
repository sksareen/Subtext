//! Windows capture through WASAPI loopback (the `wasapi` crate).
//!
//! * `Target::System`: the default render endpoint opened as a loopback capture
//!   (Direction::Capture on a render device).
//! * `Target::Process(pid)`: process loopback (Windows 10 build 20348 / Windows 11),
//!   including the process tree, via `AudioClient::new_application_loopback_client`.
//!
//! A worker thread owns the COM objects, requests 48 kHz stereo f32 with Windows' autoconvert,
//! and feeds the shared [`Converter`] (our sinc resampler does the final step to 16 kHz mono).
//!
//! Type-checks from Linux (`--target x86_64-pc-windows-msvc`) but has NEVER been run. Checklist:
//!
//! TODO(win) 1. `cargo build -p subtext-ears --example ears-probe` on Windows (links, runs).
//! TODO(win) 2. System loopback while music plays: WAV audible, no pitch shift.
//! TODO(win) 3. Loopback delivers no packets while nothing is playing (WASAPI quirk): confirm the
//!              stream still ends on stop and that long silences do not drop the capture.
//! TODO(win) 4. Process loopback on a browser: tree capture catches the audio helper process.
//! TODO(win) 5. Default device change mid-capture is not handled (capture stops with an error).

use super::{Converter, Guard, SourceInfo, Target};
use crate::ring::RingProducer;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;
use std::time::Duration;
use subtext_core::{Error, Result};
use wasapi::{AudioClient, DeviceEnumerator, Direction, SampleType, StreamMode, WaveFormat};

fn werr(what: &str, e: impl std::fmt::Display) -> Error {
    Error::backend("source", "wasapi", format!("{what}: {e}"))
}

pub fn list_sources() -> Vec<SourceInfo> {
    let mut out = vec![SourceInfo {
        id: "system".into(),
        name: "System audio".into(),
        target: Target::System,
    }];
    let _ = wasapi::initialize_mta();
    let sessions = (|| -> std::result::Result<Vec<(u32, String)>, Box<dyn std::error::Error>> {
        let dev = DeviceEnumerator::new()?.get_default_device(&Direction::Render)?;
        let en = dev.get_iaudiosessionmanager()?.get_audiosessionenumerator()?;
        let mut v = Vec::new();
        for i in 0..en.get_count()? {
            let s = en.get_session(i)?;
            let pid = s.get_process_id()?;
            if pid == 0 {
                continue; // the system sounds session
            }
            let name = s
                .get_display_name()
                .ok()
                .filter(|n| !n.is_empty())
                .or_else(|| {
                    // Session identifiers look like "...\\app.exe%b{...}|1|..."; take the exe name.
                    let id = s.get_session_identifier().ok()?;
                    let path = id.split('%').next()?;
                    path.rsplit('\\').next().map(str::to_string)
                })
                .unwrap_or_else(|| format!("pid {pid}"));
            v.push((pid, name));
        }
        Ok(v)
    })();
    for (pid, name) in sessions.unwrap_or_default() {
        if !out.iter().any(|s| s.target == Target::Process(pid)) {
            out.push(SourceInfo {
                id: format!("pid:{pid}"),
                name,
                target: Target::Process(pid),
            });
        }
    }
    out
}

struct Worker {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    tx: RingProducer,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        self.tx.close();
    }
}

fn capture(target: Target, tx: RingProducer, stop: Arc<AtomicBool>, ready: mpsc::Sender<Result<()>>) {
    let run = || -> Result<()> {
        let _ = wasapi::initialize_mta();
        let fmt = WaveFormat::new(32, 32, &SampleType::Float, 48_000, 2, None);
        let block = fmt.get_blockalign() as usize;
        let mut client = match &target {
            Target::System => {
                let dev = DeviceEnumerator::new()
                    .and_then(|e| e.get_default_device(&Direction::Render))
                    .map_err(|e| werr("default render device", e))?;
                dev.get_iaudioclient().map_err(|e| werr("audio client", e))?
            }
            Target::Process(pid) => AudioClient::new_application_loopback_client(*pid, true)
                .map_err(|e| werr("process loopback client", e))?,
        };
        let mode = StreamMode::EventsShared {
            autoconvert: true,
            buffer_duration_hns: 0,
        };
        // Capture direction on a render endpoint selects loopback.
        client
            .initialize_client(&fmt, &Direction::Capture, &mode)
            .map_err(|e| werr("initialize loopback client", e))?;
        let event = client.set_get_eventhandle().map_err(|e| werr("event handle", e))?;
        let reader = client.get_audiocaptureclient().map_err(|e| werr("capture client", e))?;
        let mut conv = Converter::new(48_000, 2, tx)?;
        client.start_stream().map_err(|e| werr("start stream", e))?;
        let _ = ready.send(Ok(()));

        let mut bytes: VecDeque<u8> = VecDeque::new();
        let mut floats: Vec<f32> = Vec::new();
        while !stop.load(Ordering::SeqCst) {
            // Times out while nothing plays; that is normal for loopback.
            let _ = event.wait_for_event(100);
            reader
                .read_from_device_to_deque(&mut bytes)
                .map_err(|e| werr("read from device", e))?;
            let whole = bytes.len() / block * block;
            if whole == 0 {
                continue;
            }
            floats.clear();
            let raw: Vec<u8> = bytes.drain(..whole).collect();
            floats.extend(
                raw.chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            );
            conv.push(&floats);
        }
        let _ = client.stop_stream();
        Ok(())
    };
    if let Err(e) = run() {
        let _ = ready.send(Err(e));
    }
}

pub fn start(target: &Target, tx: RingProducer) -> Result<Guard> {
    let stop = Arc::new(AtomicBool::new(false));
    let (ready_tx, ready_rx) = mpsc::channel();
    let thread = {
        let (target, tx, stop) = (target.clone(), tx.clone(), stop.clone());
        std::thread::Builder::new()
            .name("subtext-wasapi".into())
            .spawn(move || {
                capture(target, tx.clone(), stop, ready_tx);
                tx.close(); // the stream ends if the worker stops for any reason
            })
            .map_err(Error::Io)?
    };
    let worker = Worker {
        stop,
        thread: Some(thread),
        tx,
    };
    match ready_rx.recv_timeout(Duration::from_secs(10)) {
        Ok(Ok(())) => Ok(Box::new(worker)),
        Ok(Err(e)) => Err(e),
        Err(_) => Err(Error::backend("source", "wasapi", "capture thread did not start")),
    }
}
