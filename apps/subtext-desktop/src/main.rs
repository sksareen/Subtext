//! Renderer A: Tauri overlay. Runs the fake pipeline and pushes `Frame` JSON
//! to a transparent, click-through, always-on-top window.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod controller;
mod engine;
#[cfg(target_os = "macos")]
mod macos;
mod models;

use controller::Controller;
use engine::{Engine, Paths, Spec, Status};
use std::sync::Arc;
use tauri::menu::{CheckMenuItem, Menu, MenuItem, PredefinedMenuItem, Submenu};
use tauri::tray::TrayIconBuilder;
use tauri::{LogicalPosition, LogicalSize, Manager};

/// Conversation mode's microphone engine (a second `Engine` needs its own managed type).
struct MicEngine(Engine);

const WINDOW_HEIGHT: f64 = 240.0;
const BOTTOM_MARGIN: f64 = 48.0;

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            #[cfg(target_os = "macos")]
            app.set_activation_policy(tauri::ActivationPolicy::Accessory);

            let window = app.get_webview_window("overlay").ok_or("overlay window missing")?;
            place_window(&window)?;
            window.set_ignore_cursor_events(true)?;
            window.set_always_on_top(true)?;
            window.set_visible_on_all_workspaces(true)?;
            #[cfg(target_os = "macos")]
            macos::make_overlay_panel(&window);
            window.show()?;

            let width = window.inner_size()?.width as f64 / window.scale_factor()?;
            // Defaults for a self-contained app; run.sh-style env overrides still win.
            let paths = Paths::from_env();
            let paths_home = paths.home.clone();
            let _ = std::fs::create_dir_all(&paths.home);
            let speak_file = paths.home.join("speak");
            for (key, file) in [
                ("SUBTEXT_FEED", "feed.jsonl"),
                ("SUBTEXT_LANG_FILE", "target_lang"),
                ("SUBTEXT_SRC_FILE", "source_lang"),
            ] {
                if std::env::var_os(key).is_none() {
                    std::env::set_var(key, paths.home.join(file));
                }
            }
            for (file, default) in [("target_lang", "spa_Latn"), ("source_lang", "auto")] {
                let p = paths.home.join(file);
                if std::fs::read_to_string(&p).map(|s| s.trim().is_empty()).unwrap_or(true) {
                    let _ = std::fs::write(&p, default);
                }
            }
            if std::env::var_os("SUBTEXT_SHOW_ORIGINAL").is_none() {
                std::env::set_var("SUBTEXT_SHOW_ORIGINAL", "1");
            }
            let ctl = Arc::new(Controller::new(app.handle().clone(), width));
            app.manage(ctl.clone());

            let status_item = MenuItem::with_id(app, "status", "Stopped", false, None::<&str>)?;
            let toggle = MenuItem::with_id(app, "toggle", "Start captions", true, None::<&str>)?;
            let (status_c, toggle_s) = (status_item.clone(), toggle.clone());
            let engine = Engine::new(paths, move |st| {
                let _ = status_c.set_text(st.label());
                let _ = toggle_s.set_text(match st {
                    Status::Stopped | Status::Error(_) => "Start captions",
                    _ => "Stop captions",
                });
            });
            app.manage(engine.clone());
            // Conversation mode: a second engine turns your microphone into speech in their language.
            let their_file = paths_home.join("their_lang");
            let conv_file = paths_home.join("conversation");
            let (their_c, status_m) = (their_file.clone(), status_item.clone());
            let mic = Engine::with_spec(
                Paths::from_env(),
                Spec::mic(move || {
                    std::fs::read_to_string(&their_c)
                        .map(|s| s.trim().to_string())
                        .ok()
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| "eng_Latn".into())
                }),
                move |st| {
                    if let Status::Error(e) = st {
                        let _ = status_m.set_text(format!("Microphone: {e}"));
                    }
                },
            );
            app.manage(MicEngine(mic.clone()));
            let original = CheckMenuItem::with_id(app, "original", "Show original", true, false, None::<&str>)?;
            // Read translations aloud with an on-device voice; the engine re-reads this file per caption.
            let speaking = std::fs::read_to_string(&speak_file)
                .map(|s| s.trim() == "on")
                .unwrap_or(false);
            let speak = CheckMenuItem::with_id(app, "speak", "Speak translations", true, speaking, None::<&str>)?;
            let sizes = [("s", "Small"), ("m", "Medium"), ("l", "Large")].map(|(id, label)| {
                CheckMenuItem::with_id(app, format!("size-{id}"), label, true, id == "m", None::<&str>)
            });
            let sizes = sizes.into_iter().collect::<Result<Vec<_>, _>>()?;
            let size_refs: Vec<&dyn tauri::menu::IsMenuItem<_>> =
                sizes.iter().map(|i| i as &dyn tauri::menu::IsMenuItem<_>).collect();
            let size_menu = Submenu::with_items(app, "Caption size", true, &size_refs)?;
            // Target language picker: Hy-MT2's 32 languages, the 13 most asked-for first, written to SUBTEXT_LANG_FILE for the pipeline.
            const LANGS: [(&str, &str); 32] = [
                ("eng_Latn", "English"),
                ("spa_Latn", "Spanish"),
                ("fra_Latn", "French"),
                ("deu_Latn", "German"),
                ("por_Latn", "Portuguese"),
                ("ita_Latn", "Italian"),
                ("hin_Deva", "Hindi"),
                ("zho_Hans", "Chinese"),
                ("jpn_Jpan", "Japanese"),
                ("kor_Hang", "Korean"),
                ("arb_Arab", "Arabic"),
                ("rus_Cyrl", "Russian"),
                ("tur_Latn", "Turkish"),
                ("ben_Beng", "Bengali"),
                ("khm_Khmr", "Khmer"),
                ("mya_Mymr", "Burmese"),
                ("ces_Latn", "Czech"),
                ("nld_Latn", "Dutch"),
                ("tgl_Latn", "Filipino"),
                ("guj_Gujr", "Gujarati"),
                ("heb_Hebr", "Hebrew"),
                ("ind_Latn", "Indonesian"),
                ("zsm_Latn", "Malay"),
                ("mar_Deva", "Marathi"),
                ("pes_Arab", "Persian"),
                ("pol_Latn", "Polish"),
                ("tam_Taml", "Tamil"),
                ("tel_Telu", "Telugu"),
                ("tha_Thai", "Thai"),
                ("ukr_Cyrl", "Ukrainian"),
                ("urd_Arab", "Urdu"),
                ("vie_Latn", "Vietnamese"),
            ];
            let lang_file = std::env::var("SUBTEXT_LANG_FILE").ok();
            let current = lang_file
                .as_ref()
                .and_then(|p| std::fs::read_to_string(p).ok())
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|| "spa_Latn".into());
            let langs = LANGS.map(|(code, label)| {
                CheckMenuItem::with_id(app, format!("lang-{code}"), label, true, code == current, None::<&str>)
            });
            let langs = langs.into_iter().collect::<Result<Vec<_>, _>>()?;
            let lang_refs: Vec<&dyn tauri::menu::IsMenuItem<_>> =
                langs.iter().map(|i| i as &dyn tauri::menu::IsMenuItem<_>).collect();
            let lang_menu = Submenu::with_items(app, "Translate to", true, &lang_refs)?;

            let conversing = std::fs::read_to_string(&conv_file)
                .map(|s| s.trim() == "on")
                .unwrap_or(false);
            let conv =
                CheckMenuItem::with_id(app, "conversation", "Conversation mode", true, conversing, None::<&str>)?;
            let their_current = std::fs::read_to_string(&their_file)
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|_| "eng_Latn".into());
            let theirs = LANGS.map(|(code, label)| {
                CheckMenuItem::with_id(
                    app,
                    format!("their-{code}"),
                    label,
                    true,
                    code == their_current,
                    None::<&str>,
                )
            });
            let theirs = theirs.into_iter().collect::<Result<Vec<_>, _>>()?;
            let their_refs: Vec<&dyn tauri::menu::IsMenuItem<_>> =
                theirs.iter().map(|i| i as &dyn tauri::menu::IsMenuItem<_>).collect();
            let their_menu = Submenu::with_items(app, "Their language", true, &their_refs)?;

            // Spoken language: whisper codes, "auto" detects it per caption.
            const SOURCES: [(&str, &str); 14] = [
                ("auto", "Auto-detect"),
                ("en", "English"),
                ("es", "Spanish"),
                ("hi", "Hindi"),
                ("fr", "French"),
                ("de", "German"),
                ("it", "Italian"),
                ("pt", "Portuguese"),
                ("ja", "Japanese"),
                ("ko", "Korean"),
                ("zh", "Chinese"),
                ("ar", "Arabic"),
                ("ru", "Russian"),
                ("tr", "Turkish"),
            ];
            let src_file = std::env::var("SUBTEXT_SRC_FILE").ok();
            let current_src = src_file
                .as_ref()
                .and_then(|p| std::fs::read_to_string(p).ok())
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|| "auto".into());
            let srcs = SOURCES.map(|(code, label)| {
                CheckMenuItem::with_id(
                    app,
                    format!("src-{code}"),
                    label,
                    true,
                    code == current_src,
                    None::<&str>,
                )
            });
            let srcs = srcs.into_iter().collect::<Result<Vec<_>, _>>()?;
            let src_refs: Vec<&dyn tauri::menu::IsMenuItem<_>> =
                srcs.iter().map(|i| i as &dyn tauri::menu::IsMenuItem<_>).collect();
            let src_menu = Submenu::with_items(app, "Spoken language", true, &src_refs)?;
            let srcs_c = srcs.clone();
            let quit = PredefinedMenuItem::quit(app, Some("Quit Subtext"))?;
            let menu = Menu::with_items(
                app,
                &[
                    &status_item,
                    &toggle,
                    &PredefinedMenuItem::separator(app)?,
                    &lang_menu,
                    &src_menu,
                    &conv,
                    &their_menu,
                    &original,
                    &speak,
                    &size_menu,
                    &quit,
                ],
            )?;
            let langs_c = langs.clone();

            let (original_c, sizes_c, ctl_c, engine_c) = (original.clone(), sizes.clone(), ctl.clone(), engine.clone());
            let speak_c = speak.clone();
            let (conv_c, mic_c, theirs_c) = (conv.clone(), mic.clone(), theirs.clone());
            let mut tray =
                TrayIconBuilder::new()
                    .menu(&menu)
                    .tooltip("Subtext")
                    .on_menu_event(move |_app, ev| match ev.id().as_ref() {
                        "toggle" => {
                            if engine_c.is_active() {
                                engine_c.stop();
                                mic_c.stop();
                            } else {
                                engine_c.start();
                                if conv_c.is_checked().unwrap_or(false) {
                                    mic_c.start();
                                }
                            }
                        }
                        "conversation" => {
                            let on = conv_c.is_checked().unwrap_or(false);
                            let _ = std::fs::write(&conv_file, if on { "on" } else { "off" });
                            if on && engine_c.is_active() {
                                mic_c.start();
                            } else if !on {
                                mic_c.stop();
                            }
                        }
                        id if id.starts_with("their-") => {
                            for item in &theirs_c {
                                let _ = item.set_checked(item.id().as_ref() == id);
                            }
                            let _ = std::fs::write(&their_file, &id[6..]);
                            if mic_c.is_active() {
                                mic_c.stop();
                                mic_c.start(); // the language is an argument, so restart
                            }
                        }
                        "speak" => {
                            let on = speak_c.is_checked().unwrap_or(false);
                            let _ = std::fs::write(&speak_file, if on { "on" } else { "off" });
                        }
                        "original" => {
                            let on = original_c.is_checked().unwrap_or(false);
                            ctl_c.set_show_original(on);
                        }
                        id if id.starts_with("lang-") => {
                            for item in &langs_c {
                                let _ = item.set_checked(item.id().as_ref() == id);
                            }
                            if let Some(p) = &lang_file {
                                let _ = std::fs::write(p, &id[5..]);
                            }
                        }
                        id if id.starts_with("src-") => {
                            for item in &srcs_c {
                                let _ = item.set_checked(item.id().as_ref() == id);
                            }
                            if let Some(p) = &src_file {
                                let _ = std::fs::write(p, &id[4..]);
                            }
                        }
                        id if id.starts_with("size-") => {
                            let key = &id[5..];
                            for item in &sizes_c {
                                let _ = item.set_checked(item.id().as_ref() == id);
                            }
                            ctl_c.set_size(key);
                        }
                        _ => {}
                    });
            if let Some(icon) = app.default_window_icon() {
                tray = tray.icon(icon.clone());
            }
            tray.build(app)?;

            ctl.start();
            engine.start();
            if conversing {
                mic.start();
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Subtext")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                if let Some(engine) = app.try_state::<Engine>() {
                    engine.stop();
                }
                if let Some(mic) = app.try_state::<MicEngine>() {
                    mic.0.stop();
                }
            }
        });
}

/// 70% of the primary monitor's width, anchored bottom-center.
fn place_window(window: &tauri::WebviewWindow) -> tauri::Result<()> {
    let Some(monitor) = window.primary_monitor()?.or(window.current_monitor()?) else {
        return Ok(());
    };
    let scale = monitor.scale_factor();
    let size = monitor.size().to_logical::<f64>(scale);
    let pos = monitor.position().to_logical::<f64>(scale);
    let width = (size.width * 0.7).round();
    window.set_size(LogicalSize::new(width, WINDOW_HEIGHT))?;
    window.set_position(LogicalPosition::new(
        pos.x + (size.width - width) / 2.0,
        pos.y + size.height - WINDOW_HEIGHT - BOTTOM_MARGIN,
    ))?;
    Ok(())
}
