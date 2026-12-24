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
            let models_dir = paths.models.clone();
            let _ = std::fs::create_dir_all(&paths.home);
            let speak_file = paths.home.join("speak");
            let voice_file = paths.home.join("voice");
            for (key, file) in [
                ("SUBTEXT_FEED", "feed.jsonl"),
                ("SUBTEXT_LANG_FILE", "target_lang"),
                ("SUBTEXT_SRC_FILE", "source_lang"),
            ] {
                if std::env::var_os(key).is_none() {
                    std::env::set_var(key, paths.home.join(file));
                }
            }
            let default_target = default_target();
            for (file, default) in [("target_lang", default_target), ("source_lang", "auto")] {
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
            let ctl_s = ctl.clone();
            let engine = Engine::new(paths, move |st| {
                ctl_s.engine_status(st);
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
            let showing_original = std::env::var_os("SUBTEXT_SHOW_ORIGINAL").is_some();
            let original =
                CheckMenuItem::with_id(app, "original", "Show original", true, showing_original, None::<&str>)?;
            // Read translations aloud with an on-device voice; the engine re-reads this file per caption.
            let speaking = std::fs::read_to_string(&speak_file)
                .map(|s| s.trim() == "on")
                .unwrap_or(false);
            let speak = CheckMenuItem::with_id(app, "speak", "Speak translations", true, speaking, None::<&str>)?;
            // English spoken in a voice cloned from whoever is talking (Pocket TTS, downloaded on first use).
            let cloning = std::fs::read_to_string(&voice_file)
                .map(|s| s.trim() == "clone")
                .unwrap_or(false);
            let clone = CheckMenuItem::with_id(
                app,
                "clone",
                "Voice like the speaker (English, 190 MB download)",
                true,
                cloning,
                None::<&str>,
            )?;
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
            let mut langs = langs.into_iter().collect::<Result<Vec<_>, _>>()?;
            // Every other language NLLB-200 translates into: picking one downloads it once (about 620 MB).
            const MORE: [(&str, &str); 170] = [
                ("ace_Arab", "Achinese (Arabic script)"),
                ("ace_Latn", "Achinese (Latin)"),
                ("afr_Latn", "Afrikaans"),
                ("aka_Latn", "Akan"),
                ("als_Latn", "Albanian"),
                ("amh_Ethi", "Amharic"),
                ("hye_Armn", "Armenian"),
                ("asm_Beng", "Assamese"),
                ("ast_Latn", "Asturian"),
                ("awa_Deva", "Awadhi"),
                ("azj_Latn", "Azerbaijani"),
                ("ban_Latn", "Balinese"),
                ("bam_Latn", "Bambara"),
                ("bjn_Arab", "Banjar (Arabic script)"),
                ("bjn_Latn", "Banjar (Latin)"),
                ("bak_Cyrl", "Bashkir"),
                ("eus_Latn", "Basque"),
                ("bel_Cyrl", "Belarusian"),
                ("bem_Latn", "Bemba"),
                ("bho_Deva", "Bhojpuri"),
                ("bos_Latn", "Bosnian"),
                ("bug_Latn", "Buginese"),
                ("bul_Cyrl", "Bulgarian"),
                ("yue_Hant", "Cantonese"),
                ("cat_Latn", "Catalan"),
                ("ceb_Latn", "Cebuano"),
                ("tzm_Tfng", "Central Atlas Tamazight"),
                ("ayr_Latn", "Central Aymara"),
                ("hne_Deva", "Chhattisgarhi"),
                ("nya_Latn", "Chichewa"),
                ("zho_Hant", "Chinese (Traditional)"),
                ("cjk_Latn", "Chokwe"),
                ("crh_Latn", "Crimean Tatar"),
                ("hrv_Latn", "Croatian"),
                ("dan_Latn", "Danish"),
                ("prs_Arab", "Dari"),
                ("dik_Latn", "Dinka"),
                ("dyu_Latn", "Dyula"),
                ("dzo_Tibt", "Dzongkha"),
                ("arz_Arab", "Egyptian Arabic"),
                ("epo_Latn", "Esperanto"),
                ("est_Latn", "Estonian"),
                ("ewe_Latn", "Ewe"),
                ("fao_Latn", "Faroese"),
                ("fij_Latn", "Fijian"),
                ("fin_Latn", "Finnish"),
                ("fon_Latn", "Fon"),
                ("fur_Latn", "Friulian"),
                ("fuv_Latn", "Fulfulde"),
                ("glg_Latn", "Galician"),
                ("lug_Latn", "Ganda"),
                ("kat_Geor", "Georgian"),
                ("ell_Grek", "Greek"),
                ("grn_Latn", "Guarani"),
                ("hat_Latn", "Haitian"),
                ("hau_Latn", "Hausa"),
                ("hun_Latn", "Hungarian"),
                ("isl_Latn", "Icelandic"),
                ("ibo_Latn", "Igbo"),
                ("ilo_Latn", "Iloko"),
                ("acm_Arab", "Iraqi Arabic"),
                ("gle_Latn", "Irish"),
                ("jav_Latn", "Javanese"),
                ("kbp_Latn", "Kabiyè"),
                ("kea_Latn", "Kabuverdianu"),
                ("kab_Latn", "Kabyle"),
                ("kac_Latn", "Kachin"),
                ("kam_Latn", "Kamba"),
                ("kan_Knda", "Kannada"),
                ("knc_Arab", "Kanuri (Arabic script)"),
                ("knc_Latn", "Kanuri (Latin)"),
                ("kas_Arab", "Kashmiri (Arabic script)"),
                ("kas_Deva", "Kashmiri (Devanagari)"),
                ("kaz_Cyrl", "Kazakh"),
                ("kik_Latn", "Kikuyu"),
                ("kmb_Latn", "Kimbundu"),
                ("kin_Latn", "Kinyarwanda"),
                ("kir_Cyrl", "Kirghiz"),
                ("kon_Latn", "Kongo"),
                ("kmr_Latn", "Kurdish (Kurmanji)"),
                ("ckb_Arab", "Kurdish (Sorani)"),
                ("lao_Laoo", "Lao"),
                ("ltg_Latn", "Latgalian"),
                ("lvs_Latn", "Latvian"),
                ("lij_Latn", "Ligurian"),
                ("lim_Latn", "Limburgan"),
                ("lin_Latn", "Lingala"),
                ("lit_Latn", "Lithuanian"),
                ("lmo_Latn", "Lombard"),
                ("lua_Latn", "Luba-Lulua"),
                ("luo_Latn", "Luo"),
                ("lus_Latn", "Lushai"),
                ("ltz_Latn", "Luxembourgish"),
                ("mkd_Cyrl", "Macedonian"),
                ("mag_Deva", "Magahi"),
                ("mai_Deva", "Maithili"),
                ("plt_Latn", "Malagasy"),
                ("mal_Mlym", "Malayalam"),
                ("mlt_Latn", "Maltese"),
                ("mni_Beng", "Manipuri"),
                ("mri_Latn", "Maori"),
                ("min_Latn", "Minangkabau"),
                ("khk_Cyrl", "Mongolian"),
                ("ary_Arab", "Moroccan Arabic"),
                ("mos_Latn", "Mossi"),
                ("ars_Arab", "Najdi Arabic"),
                ("npi_Deva", "Nepali"),
                ("apc_Arab", "North Levantine Arabic"),
                ("nob_Latn", "Norwegian Bokmål"),
                ("nno_Latn", "Norwegian Nynorsk"),
                ("nus_Latn", "Nuer"),
                ("oci_Latn", "Occitan"),
                ("ory_Orya", "Odia"),
                ("gaz_Latn", "Oromo"),
                ("pag_Latn", "Pangasinan"),
                ("pan_Guru", "Panjabi"),
                ("pap_Latn", "Papiamento"),
                ("pbt_Arab", "Pashto"),
                ("nso_Latn", "Pedi"),
                ("quy_Latn", "Quechua"),
                ("ron_Latn", "Romanian"),
                ("run_Latn", "Rundi"),
                ("smo_Latn", "Samoan"),
                ("sag_Latn", "Sango"),
                ("san_Deva", "Sanskrit"),
                ("sat_Beng", "Santali"),
                ("srd_Latn", "Sardinian"),
                ("gla_Latn", "Scottish Gaelic"),
                ("srp_Cyrl", "Serbian"),
                ("shn_Mymr", "Shan"),
                ("sna_Latn", "Shona"),
                ("scn_Latn", "Sicilian"),
                ("szl_Latn", "Silesian"),
                ("snd_Arab", "Sindhi"),
                ("sin_Sinh", "Sinhala"),
                ("slk_Latn", "Slovak"),
                ("slv_Latn", "Slovenian"),
                ("som_Latn", "Somali"),
                ("azb_Arab", "South Azerbaijani"),
                ("ajp_Arab", "South Levantine Arabic"),
                ("sot_Latn", "Southern Sotho"),
                ("sun_Latn", "Sundanese"),
                ("swh_Latn", "Swahili"),
                ("ssw_Latn", "Swati"),
                ("swe_Latn", "Swedish"),
                ("acq_Arab", "Ta'izzi-Adeni Arabic"),
                ("tgk_Cyrl", "Tajik"),
                ("taq_Latn", "Tamasheq (Latin)"),
                ("taq_Tfng", "Tamasheq (Tifinagh)"),
                ("tat_Cyrl", "Tatar"),
                ("bod_Tibt", "Tibetan"),
                ("tir_Ethi", "Tigrinya"),
                ("tpi_Latn", "Tok Pisin"),
                ("tso_Latn", "Tsonga"),
                ("tsn_Latn", "Tswana"),
                ("tum_Latn", "Tumbuka"),
                ("aeb_Arab", "Tunisian Arabic"),
                ("tuk_Latn", "Turkmen"),
                ("twi_Latn", "Twi"),
                ("uig_Arab", "Uighur"),
                ("umb_Latn", "Umbundu"),
                ("uzn_Latn", "Uzbek"),
                ("vec_Latn", "Venetian"),
                ("war_Latn", "Waray"),
                ("cym_Latn", "Welsh"),
                ("wol_Latn", "Wolof"),
                ("xho_Latn", "Xhosa"),
                ("ydd_Hebr", "Yiddish"),
                ("yor_Latn", "Yoruba"),
                ("zul_Latn", "Zulu"),
            ];
            let more = MORE
                .map(|(code, label)| {
                    CheckMenuItem::with_id(app, format!("lang-{code}"), label, true, code == current, None::<&str>)
                })
                .into_iter()
                .collect::<Result<Vec<_>, _>>()?;
            let more_refs: Vec<&dyn tauri::menu::IsMenuItem<_>> =
                more.iter().map(|i| i as &dyn tauri::menu::IsMenuItem<_>).collect();
            let more_menu = Submenu::with_items(app, "More languages (620 MB download)", true, &more_refs)?;
            let mut lang_refs: Vec<&dyn tauri::menu::IsMenuItem<_>> =
                langs.iter().map(|i| i as &dyn tauri::menu::IsMenuItem<_>).collect();
            let more_sep = PredefinedMenuItem::separator(app)?;
            lang_refs.push(&more_sep);
            lang_refs.push(&more_menu);
            let lang_menu = Submenu::with_items(app, "Translate to", true, &lang_refs)?;
            let more_codes: Vec<&'static str> = MORE.iter().map(|(c, _)| *c).collect();
            langs.extend(more.iter().cloned());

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
            const SOURCES: [(&str, &str); 15] = [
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
                ("omni", "Other language (1,600+, 360 MB download)"),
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
                    &clone,
                    &size_menu,
                    &quit,
                ],
            )?;
            let langs_c = langs.clone();

            let (original_c, sizes_c, ctl_c, engine_c) = (original.clone(), sizes.clone(), ctl.clone(), engine.clone());
            let (speak_c, clone_c) = (speak.clone(), clone.clone());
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
                        "clone" => {
                            let on = clone_c.is_checked().unwrap_or(false);
                            let _ = std::fs::write(&voice_file, if on { "clone" } else { "system" });
                            if on && !models::pocket_model().is_present(&models_dir) {
                                // First use: fetch Pocket TTS, then restart the engine so the voice loads it.
                                let _ = std::fs::write(models_dir.join(models::WANT_POCKET), "");
                                if engine_c.is_active() {
                                    engine_c.stop();
                                    engine_c.start();
                                }
                            }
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
                            if more_codes.contains(&&id[5..]) && !models::nllb_present(&models_dir) {
                                // First NLLB-only language: fetch NLLB-200, then restart the engine with it.
                                let _ = std::fs::write(models_dir.join(models::WANT_NLLB), "");
                                if engine_c.is_active() {
                                    engine_c.stop();
                                    engine_c.start();
                                }
                            }
                        }
                        id if id.starts_with("src-") => {
                            for item in &srcs_c {
                                let _ = item.set_checked(item.id().as_ref() == id);
                            }
                            if let Some(p) = &src_file {
                                let _ = std::fs::write(p, &id[4..]);
                            }
                            if !models::can_defer(&id[4..])
                                && models::later_missing(&models_dir)
                                && engine_c.is_active()
                            {
                                // Pinned to a language that needs Qwen3-ASR before it finished downloading:
                                // restart so the download happens now, with progress on screen.
                                engine_c.stop();
                                engine_c.start();
                            }
                            if id == "src-omni" && !models::omni_model().is_present(&models_dir) {
                                // First pick of "Other language": fetch Omnilingual ASR, then restart with it.
                                let _ = std::fs::write(models_dir.join(models::WANT_OMNI), "");
                                if engine_c.is_active() {
                                    engine_c.stop();
                                    engine_c.start();
                                }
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

/// First run translates into the language the Mac is set to (English if it is not one of ours).
fn default_target() -> &'static str {
    #[cfg(target_os = "macos")]
    let preferred = std::process::Command::new("defaults")
        .args(["read", "-g", "AppleLanguages"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .and_then(|s| {
            s.split('"')
                .nth(1)
                .map(str::to_string)
                .or_else(|| s.lines().nth(1).map(|l| l.trim().trim_end_matches(',').to_string()))
        });
    #[cfg(not(target_os = "macos"))]
    let preferred: Option<String> = None;
    let tag = preferred.or_else(|| std::env::var("LANG").ok()).unwrap_or_default();
    target_for_locale(&tag)
}

/// "en-US", "zh-Hans-CN", "pt_BR.UTF-8" -> an NLLB target code.
fn target_for_locale(tag: &str) -> &'static str {
    let lang = tag.split(['-', '_', '.']).next().unwrap_or("").to_ascii_lowercase();
    match lang.as_str() {
        "es" => "spa_Latn",
        "fr" => "fra_Latn",
        "de" => "deu_Latn",
        "pt" => "por_Latn",
        "it" => "ita_Latn",
        "hi" => "hin_Deva",
        "zh" => "zho_Hans",
        "ja" => "jpn_Jpan",
        "ko" => "kor_Hang",
        "ar" => "arb_Arab",
        "ru" => "rus_Cyrl",
        "tr" => "tur_Latn",
        "bn" => "ben_Beng",
        "km" => "khm_Khmr",
        "my" => "mya_Mymr",
        "cs" => "ces_Latn",
        "nl" => "nld_Latn",
        "fil" | "tl" => "tgl_Latn",
        "gu" => "guj_Gujr",
        "he" | "iw" => "heb_Hebr",
        "id" => "ind_Latn",
        "ms" => "zsm_Latn",
        "mr" => "mar_Deva",
        "fa" => "pes_Arab",
        "pl" => "pol_Latn",
        "ta" => "tam_Taml",
        "te" => "tel_Telu",
        "th" => "tha_Thai",
        "uk" => "ukr_Cyrl",
        "ur" => "urd_Arab",
        "vi" => "vie_Latn",
        _ => "eng_Latn",
    }
}

#[cfg(test)]
mod locale_tests {
    use super::target_for_locale;

    #[test]
    fn locales() {
        assert_eq!(target_for_locale("en-US"), "eng_Latn");
        assert_eq!(target_for_locale("zh-Hans-CN"), "zho_Hans");
        assert_eq!(target_for_locale("pt_BR.UTF-8"), "por_Latn");
        assert_eq!(target_for_locale(""), "eng_Latn");
        assert_eq!(target_for_locale("C"), "eng_Latn");
    }
}
