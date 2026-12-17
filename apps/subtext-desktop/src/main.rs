//! Renderer A: Tauri overlay. Runs the fake pipeline and pushes `Frame` JSON
//! to a transparent, click-through, always-on-top window.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod controller;
#[cfg(target_os = "macos")]
mod macos;

use controller::Controller;
use std::sync::Arc;
use tauri::menu::{CheckMenuItem, Menu, MenuItem, PredefinedMenuItem, Submenu};
use tauri::tray::TrayIconBuilder;
use tauri::{LogicalPosition, LogicalSize, Manager};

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
            let ctl = Arc::new(Controller::new(app.handle().clone(), width));
            app.manage(ctl.clone());

            let toggle = MenuItem::with_id(app, "toggle", "Stop", true, None::<&str>)?;
            let original = CheckMenuItem::with_id(app, "original", "Show original", true, false, None::<&str>)?;
            let sizes = [("s", "Small"), ("m", "Medium"), ("l", "Large")].map(|(id, label)| {
                CheckMenuItem::with_id(app, format!("size-{id}"), label, true, id == "m", None::<&str>)
            });
            let sizes = sizes.into_iter().collect::<Result<Vec<_>, _>>()?;
            let size_refs: Vec<&dyn tauri::menu::IsMenuItem<_>> =
                sizes.iter().map(|i| i as &dyn tauri::menu::IsMenuItem<_>).collect();
            let size_menu = Submenu::with_items(app, "Caption size", true, &size_refs)?;
            let quit = PredefinedMenuItem::quit(app, Some("Quit Subtext"))?;
            let menu = Menu::with_items(app, &[&toggle, &original, &size_menu, &quit])?;

            let (toggle_c, original_c, sizes_c, ctl_c) = (toggle.clone(), original.clone(), sizes.clone(), ctl.clone());
            let mut tray =
                TrayIconBuilder::new()
                    .menu(&menu)
                    .tooltip("Subtext")
                    .on_menu_event(move |_app, ev| match ev.id().as_ref() {
                        "toggle" => {
                            let running = ctl_c.toggle();
                            let _ = toggle_c.set_text(if running { "Stop" } else { "Start" });
                        }
                        "original" => {
                            let on = original_c.is_checked().unwrap_or(false);
                            ctl_c.set_show_original(on);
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
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running Subtext");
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
