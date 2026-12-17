//! macOS window tweaks: floats above fullscreen apps, on every Space, and
//! never takes focus.
//!
//! This uses plain NSWindow calls through objc2 rather than the
//! `tauri-nspanel` plugin (2.1.1 on crates.io). Setting the non-activating
//! style bit on an existing NSWindow is enough for a click-through overlay;
//! a true NSPanel subclass is the fallback if the Mac bake-off shows
//! activation problems. Not compiled on Linux; verify on a Mac.

use objc2::rc::Retained;
use objc2_app_kit::{NSWindow, NSWindowCollectionBehavior, NSWindowStyleMask};

/// NSPopUpMenuWindowLevel; above the main menu and fullscreen app windows.
const OVERLAY_LEVEL: isize = 101;

pub fn make_overlay_panel(window: &tauri::WebviewWindow) {
    let Ok(ptr) = window.ns_window() else { return };
    // SAFETY: Tauri returns a valid NSWindow pointer that lives as long as the window.
    let Some(ns): Option<Retained<NSWindow>> = (unsafe { Retained::retain(ptr.cast::<NSWindow>()) }) else {
        return;
    };
    ns.setLevel(OVERLAY_LEVEL);
    ns.setCollectionBehavior(
        NSWindowCollectionBehavior::CanJoinAllSpaces
            | NSWindowCollectionBehavior::FullScreenAuxiliary
            | NSWindowCollectionBehavior::Stationary
            | NSWindowCollectionBehavior::IgnoresCycle,
    );
    ns.setStyleMask(ns.styleMask() | NSWindowStyleMask::NonactivatingPanel);
    ns.setHasShadow(false);
    ns.setOpaque(false);
}
