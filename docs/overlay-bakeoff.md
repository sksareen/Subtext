# Overlay bake-off: Tauri vs native

Two renderers draw the same `Frame` from `subtext-overlay-model`:

- **A, Tauri v2**: `apps/subtext-desktop` (webview, HTML/CSS text, tray menu).
- **B, native**: `crates/subtext-overlay-native` (winit + softbuffer + fontdue, CPU rasterised, no webview, no menu yet).

Both run the fake pipeline (English to Spanish demo phrases, one caption update about every 300 ms) so numbers are comparable. Run each on the same Mac, release build, one at a time, after 2 minutes of warm-up:

```sh
cargo run --release -p subtext-desktop
cargo run --release -p subtext-overlay-native
```

## What to measure

| Check | How |
|---|---|
| RSS memory | Activity Monitor, or `ps -o rss= -p <pid>`. For Tauri add the `WebKit Web Content` and `WebKit Networking` helper processes. |
| CPU while captions update (about 2 Hz) | `top -pid <pid>` averaged over 60 s; for Tauri sum app and WebKit helpers. Also try idle (no captions, window hidden). |
| Visible over fullscreen video | QuickTime or a browser video in native fullscreen; the overlay must stay on top without leaving the fullscreen Space. |
| Click-through | Click and scroll through the overlay onto the video, window, or desktop below; overlay must never take focus or steal keystrokes. |
| Readable on white and black video | Play a white clip and a black clip; text and pill stay legible, no halo artifacts around the pill. |
| Spaces | Switch Spaces (ctrl+arrow) and use Mission Control; overlay follows to every Space and is absent from Cmd+Tab. |
| Multi-monitor and notch | Placement on the primary display bottom-centre, 70% width; behaviour when the display changes. |
| Retina rendering | Text crisp at 2x scale; no blur or wrong size. |
| Menu bar (A only, B lacks one) | Start/Stop, Show original, Caption size S/M/L, Quit all work. |
| Reflow | Frames never jump by more than one line (watch long sentences). |

## Results

| Metric | A: Tauri | B: native | Notes |
|---|---|---|---|
| RSS idle (MB) | | | |
| RSS at 2 Hz updates (MB) | | | |
| CPU at 2 Hz updates (%) | | | |
| CPU idle (%) | | | |
| Over fullscreen video | | | |
| Click-through | | | |
| Readable on white | | | |
| Readable on black | | | |
| All Spaces | | | |
| Not in Cmd+Tab / no focus steal | | | |
| Binary size (MB) | | | |
| Text quality (subjective 1-5) | | | |

## Known gaps before the Mac run

- A: the macOS code (`apps/subtext-desktop/src/macos.rs`) sets window level, collection behaviour and the non-activating style bit through objc2 on the existing NSWindow. It is not compiled on Linux. If it fails to float above fullscreen apps, try the `tauri-nspanel` plugin (2.1.1) to make a true NSPanel.
- B: no macOS-specific window setup yet (level above fullscreen, all Spaces, accessory policy) and no menu; add through `winit::platform::macos` and objc2 if B wins on resource use. Text uses a system font via fontdue (no fallback shaping for CJK or RTL); cosmic-text would be the upgrade.
- Both: draw-time alpha for transparent windows may differ (B writes premultiplied ARGB through softbuffer).
