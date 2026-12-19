//! macOS capture through Core Audio process taps (macOS 14.4+).
//!
//! Flow (Apple "Capturing system audio with Core Audio taps"):
//! 1. Build a `CATapDescription`: a stereo mixdown of one process (`Target::Process`) or a
//!    global tap that excludes only Subtext's own process (`Target::System`). Private, unmuted.
//! 2. `AudioHardwareCreateProcessTap` -> tap `AudioObjectID`; read `kAudioTapPropertyFormat`.
//! 3. Create a private aggregate device whose tap list holds the tap UUID (and the default output
//!    device as main sub-device, as Apple's sample does so the aggregate has a clock).
//! 4. `AudioDeviceCreateIOProcID` on the aggregate, `AudioDeviceStart`; the IOProc's input buffers
//!    carry the tapped audio, which is converted (downmix + sinc resample) and pushed to the ring.
//!
//! The permission prompt is "System Audio Recording Only" (TCC `kTCCServiceAudioCapture`); a
//! bundled app needs `NSAudioCaptureUsageDescription` in Info.plist. A bare CLI binary is
//! attributed to the terminal app.
//!
//! Type-checks from Linux (`--target aarch64-apple-darwin`) but has NEVER been run. Verification checklist (do on a Mac running 14.4 or later):
//!
//! TODO(mac) 1. `cargo build -p subtext-ears --example ears-probe` compiles (objc2 binding names).
//! TODO(mac) 2. `ears-probe --list` shows running audio apps with sensible names.
//! TODO(mac) 3. `ears-probe --secs 10` while music plays: WAV is audible, peak > 0, no pitch shift
//!              (confirms the format read and resampler rate), `dropped` stays 0.
//! TODO(mac) 4. `ears-probe --pid <Safari/Music pid>` captures only that app, not other audio.
//! TODO(mac) 5. Tap format: confirm Float32; non-interleaved vs interleaved handling in `io_proc`.
//! TODO(mac) 6. Whether the aggregate needs the default output as main sub-device (we add it), and
//!              what happens when the output device changes mid-capture (probably needs a rebuild).
//! TODO(mac) 7. TCC prompt wording and behaviour when denied: today the IOProc just delivers
//!              silence; detect and surface an error instead.
//! TODO(mac) 8. PID -> process object: children of a browser/Electron app play audio from helper
//!              processes; may need to tap the whole process tree (list helpers, pass all ids).
//! TODO(mac) 9. Teardown order in `Drop` leaves no orphan aggregate device in Audio MIDI Setup.
//! TODO(mac) 10. ScreenCaptureKit fallback (feature `screencapturekit`, not implemented): needs
//!              Screen Recording permission, works on macOS 13+; add a `screencapturekit`-crate
//!              backend here if taps are unavailable (check `sw_vers` >= 14.4 at runtime).

use super::{Converter, Guard, SourceInfo, Target};
use crate::ring::RingProducer;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2::{AnyThread, Message};
use objc2_app_kit::NSRunningApplication;
use objc2_core_audio::*;
use objc2_core_audio_types::{AudioBufferList, AudioStreamBasicDescription};
use objc2_core_foundation::CFDictionary;
use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSString, NSUUID};
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use subtext_core::{Error, Result};

const NON_INTERLEAVED: u32 = 1 << 5; // kAudioFormatFlagIsNonInterleaved
const FLOAT: u32 = 1 << 0; // kAudioFormatFlagIsFloat

fn fourcc(s: i32) -> String {
    let b = (s as u32).to_be_bytes();
    if b.iter().all(|c| c.is_ascii_graphic()) {
        format!("'{}'", String::from_utf8_lossy(&b))
    } else {
        s.to_string()
    }
}

fn check(status: i32, what: &str) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error::backend(
            "source",
            "coreaudio-tap",
            format!(
                "{what} failed: OSStatus {} (macOS 14.4+ and audio-capture permission required)",
                fourcc(status)
            ),
        ))
    }
}

fn addr(selector: u32) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress {
        mSelector: selector,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain,
    }
}

const SYSTEM_OBJECT: AudioObjectID = kAudioObjectSystemObject as AudioObjectID;

/// Reads a fixed-size property value.
unsafe fn get<T>(object: AudioObjectID, selector: u32, qualifier: Option<&[u8]>, what: &str) -> Result<T> {
    let mut a = addr(selector);
    let mut out = MaybeUninit::<T>::zeroed();
    let mut size = std::mem::size_of::<T>() as u32;
    let (qsize, qptr) = qualifier.map_or((0, std::ptr::null()), |q| (q.len() as u32, q.as_ptr() as *const c_void));
    check(
        AudioObjectGetPropertyData(
            object,
            NonNull::from(&mut a),
            qsize,
            qptr,
            NonNull::from(&mut size),
            NonNull::new_unchecked(out.as_mut_ptr() as *mut c_void),
        ),
        what,
    )?;
    Ok(out.assume_init())
}

/// Reads a CFString property (the caller owns the returned +1 reference).
unsafe fn get_string(object: AudioObjectID, selector: u32, what: &str) -> Result<String> {
    let ptr: *const NSString = get(object, selector, None, what)?;
    let s = Retained::from_raw(ptr as *mut NSString)
        .ok_or_else(|| Error::backend("source", "coreaudio-tap", format!("{what}: null string")))?;
    Ok(s.to_string())
}

unsafe fn pid_to_object(pid: u32) -> Result<AudioObjectID> {
    let pid = pid as i32;
    let id: AudioObjectID = get(
        SYSTEM_OBJECT,
        kAudioHardwarePropertyTranslatePIDToProcessObject,
        Some(&pid.to_ne_bytes()),
        "translate PID to audio process object",
    )?;
    if id == 0 {
        // kAudioObjectUnknown: the process has not touched audio yet.
        return Err(Error::Config(format!(
            "process {pid} has no Core Audio process object (is it playing audio?)"
        )));
    }
    Ok(id)
}

pub fn list_sources() -> Vec<SourceInfo> {
    let mut out = vec![SourceInfo {
        id: "system".into(),
        name: "System audio".into(),
        target: Target::System,
    }];
    // Processes known to Core Audio (those that have used audio).
    let objects: Vec<AudioObjectID> = unsafe {
        let mut a = addr(kAudioHardwarePropertyProcessObjectList);
        let mut size = 0u32;
        if AudioObjectGetPropertyDataSize(
            SYSTEM_OBJECT,
            NonNull::from(&mut a),
            0,
            std::ptr::null(),
            NonNull::from(&mut size),
        ) != 0
            || size == 0
        {
            return out;
        }
        let mut ids = vec![0 as AudioObjectID; size as usize / 4];
        let st = AudioObjectGetPropertyData(
            SYSTEM_OBJECT,
            NonNull::from(&mut a),
            0,
            std::ptr::null(),
            NonNull::from(&mut size),
            NonNull::new_unchecked(ids.as_mut_ptr() as *mut c_void),
        );
        if st != 0 {
            return out;
        }
        ids.truncate(size as usize / 4);
        ids
    };
    for obj in objects {
        let (pid, bundle) = unsafe {
            let pid: Result<i32> = get(obj, kAudioProcessPropertyPID, None, "process pid");
            let bundle = get_string(obj, kAudioProcessPropertyBundleID, "process bundle id").unwrap_or_default();
            (pid, bundle)
        };
        let Ok(pid) = pid else { continue };
        let name = NSRunningApplication::runningApplicationWithProcessIdentifier(pid)
            .and_then(|a| a.localizedName())
            .map(|n| n.to_string())
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| {
                if bundle.is_empty() {
                    format!("pid {pid}")
                } else {
                    bundle.clone()
                }
            });
        out.push(SourceInfo {
            id: format!("pid:{pid}"),
            name,
            target: Target::Process(pid as u32),
        });
    }
    out
}

/// State owned by the IOProc (called only from the Core Audio IO thread).
struct Client {
    conv: Converter,
    channels: usize,
    non_interleaved: bool,
    scratch: Vec<f32>,
}

unsafe extern "C-unwind" fn io_proc(
    _device: AudioObjectID,
    _now: NonNull<objc2_core_audio_types::AudioTimeStamp>,
    input: NonNull<AudioBufferList>,
    _input_time: NonNull<objc2_core_audio_types::AudioTimeStamp>,
    _output: NonNull<AudioBufferList>,
    _output_time: NonNull<objc2_core_audio_types::AudioTimeStamp>,
    client: *mut c_void,
) -> i32 {
    let c = &mut *(client as *mut Client);
    let list = input.as_ref();
    let bufs = std::slice::from_raw_parts(list.mBuffers.as_ptr(), list.mNumberBuffers as usize);
    if c.non_interleaved {
        // One buffer per channel: interleave into scratch.
        let Some(first) = bufs.first() else { return 0 };
        let frames = first.mDataByteSize as usize / 4;
        c.scratch.clear();
        c.scratch.reserve(frames * c.channels);
        for f in 0..frames {
            for b in bufs.iter().take(c.channels) {
                let v = if b.mData.is_null() {
                    0.0
                } else {
                    *(b.mData as *const f32).add(f)
                };
                c.scratch.push(v);
            }
        }
        let scratch = std::mem::take(&mut c.scratch);
        c.conv.push(&scratch);
        c.scratch = scratch;
    } else if let Some(b) = bufs.first() {
        if !b.mData.is_null() {
            let samples = std::slice::from_raw_parts(b.mData as *const f32, b.mDataByteSize as usize / 4);
            c.conv.push(samples);
        }
    }
    0
}

struct TapCapture {
    tap: AudioObjectID,
    aggregate: AudioObjectID,
    proc_id: AudioDeviceIOProcID,
    client: *mut Client,
    tx: RingProducer,
}

// The raw client pointer is only dereferenced by the IO thread, which is stopped before it is freed.
unsafe impl Send for TapCapture {}

impl Drop for TapCapture {
    fn drop(&mut self) {
        unsafe {
            if self.aggregate != 0 {
                AudioDeviceStop(self.aggregate, self.proc_id);
                AudioDeviceDestroyIOProcID(self.aggregate, self.proc_id);
                AudioHardwareDestroyAggregateDevice(self.aggregate);
            }
            if self.tap != 0 {
                AudioHardwareDestroyProcessTap(self.tap);
            }
            if !self.client.is_null() {
                drop(Box::from_raw(self.client));
            }
        }
        self.tx.close();
    }
}

fn any<T: Message>(r: Retained<T>) -> Retained<AnyObject> {
    // SAFETY: every Objective-C object is an AnyObject.
    unsafe { Retained::cast_unchecked(r) }
}

fn dict(pairs: Vec<(&str, Retained<AnyObject>)>) -> Retained<NSDictionary<NSString, AnyObject>> {
    let keys: Vec<Retained<NSString>> = pairs.iter().map(|(k, _)| NSString::from_str(k)).collect();
    let key_refs: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
    let vals: Vec<Retained<AnyObject>> = pairs.into_iter().map(|(_, v)| v).collect();
    NSDictionary::from_retained_objects(&key_refs, &vals)
}

pub fn start(target: &Target, tx: RingProducer) -> Result<Guard> {
    unsafe {
        // 1. Tap description.
        let processes: Vec<Retained<NSNumber>> = match target {
            Target::Process(pid) => vec![NSNumber::new_u32(pid_to_object(*pid)?)],
            // Leave our own output (spoken translations) out of the mix. Best effort: the process
            // object may not exist yet, and then the engine mutes capture while it speaks instead.
            Target::System => pid_to_object(std::process::id())
                .map(|o| vec![NSNumber::new_u32(o)])
                .unwrap_or_default(),
        };
        let procs = NSArray::from_retained_slice(&processes);
        let desc = match target {
            Target::Process(_) => CATapDescription::initStereoMixdownOfProcesses(CATapDescription::alloc(), &procs),
            Target::System => {
                CATapDescription::initStereoGlobalTapButExcludeProcesses(CATapDescription::alloc(), &procs)
            }
        };
        let uuid = NSUUID::new();
        desc.setUUID(&uuid);
        desc.setName(&NSString::from_str("Subtext tap"));
        desc.setPrivate(true);
        desc.setMuteBehavior(CATapMuteBehavior::Unmuted);

        // 2. Create the tap.
        let mut tap: AudioObjectID = 0;
        check(
            AudioHardwareCreateProcessTap(Some(&desc), &mut tap),
            "AudioHardwareCreateProcessTap",
        )?;
        let mut cap = TapCapture {
            tap,
            aggregate: 0,
            proc_id: None,
            client: std::ptr::null_mut(),
            tx: tx.clone(),
        };

        let fmt: AudioStreamBasicDescription = get(tap, kAudioTapPropertyFormat, None, "read tap format")?;
        if fmt.mFormatFlags & FLOAT == 0 || fmt.mBitsPerChannel != 32 {
            return Err(Error::backend(
                "source",
                "coreaudio-tap",
                format!("unexpected tap format {fmt:?}; expected 32-bit float PCM"),
            ));
        }

        // 3. Aggregate device holding the tap.
        let out_dev: AudioObjectID = get(
            SYSTEM_OBJECT,
            kAudioHardwarePropertyDefaultSystemOutputDevice,
            None,
            "default output device",
        )?;
        let out_uid = get_string(out_dev, kAudioDevicePropertyDeviceUID, "output device UID")?;
        let agg_uid = NSUUID::new().UUIDString();
        let tap_entry = dict(vec![
            (kAudioSubTapUIDKey.to_str().unwrap(), any(uuid.UUIDString())),
            (
                kAudioSubTapDriftCompensationKey.to_str().unwrap(),
                any(NSNumber::new_bool(true)),
            ),
        ]);
        let sub_entry = dict(vec![(
            kAudioSubDeviceUIDKey.to_str().unwrap(),
            any(NSString::from_str(&out_uid)),
        )]);
        let agg = dict(vec![
            (
                kAudioAggregateDeviceNameKey.to_str().unwrap(),
                any(NSString::from_str("Subtext capture")),
            ),
            (kAudioAggregateDeviceUIDKey.to_str().unwrap(), any(agg_uid)),
            (
                kAudioAggregateDeviceMainSubDeviceKey.to_str().unwrap(),
                any(NSString::from_str(&out_uid)),
            ),
            (
                kAudioAggregateDeviceIsPrivateKey.to_str().unwrap(),
                any(NSNumber::new_bool(true)),
            ),
            (
                kAudioAggregateDeviceIsStackedKey.to_str().unwrap(),
                any(NSNumber::new_bool(false)),
            ),
            (
                kAudioAggregateDeviceTapAutoStartKey.to_str().unwrap(),
                any(NSNumber::new_bool(true)),
            ),
            (
                kAudioAggregateDeviceSubDeviceListKey.to_str().unwrap(),
                any(NSArray::from_retained_slice(&[sub_entry])),
            ),
            (
                kAudioAggregateDeviceTapListKey.to_str().unwrap(),
                any(NSArray::from_retained_slice(&[tap_entry])),
            ),
        ]);
        // NSDictionary is toll-free bridged to CFDictionary.
        let cf: &CFDictionary = &*(Retained::as_ptr(&agg) as *const CFDictionary);
        let mut aggregate: AudioObjectID = 0;
        check(
            AudioHardwareCreateAggregateDevice(cf, NonNull::from(&mut aggregate)),
            "AudioHardwareCreateAggregateDevice",
        )?;
        cap.aggregate = aggregate;

        // 4. IOProc.
        let channels = fmt.mChannelsPerFrame.max(1) as usize;
        let client = Box::new(Client {
            conv: Converter::new(fmt.mSampleRate as u32, channels, tx)?,
            channels,
            non_interleaved: fmt.mFormatFlags & NON_INTERLEAVED != 0,
            scratch: Vec::new(),
        });
        cap.client = Box::into_raw(client);
        check(
            AudioDeviceCreateIOProcID(
                aggregate,
                Some(io_proc),
                cap.client as *mut c_void,
                NonNull::from(&mut cap.proc_id),
            ),
            "AudioDeviceCreateIOProcID",
        )?;
        check(AudioDeviceStart(aggregate, cap.proc_id), "AudioDeviceStart")?;
        Ok(Box::new(cap))
    }
}
