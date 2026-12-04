//! Actuator Desktop Tauri 2 application lifecycle.
//!
//! Coordinates single-instance locking, managed backend startup + auto-token handshake,
//! native menus, system tray keep-running-on-close when training jobs are active,
//! and idle-sleep prevention.

mod backend;
mod power;

use backend::{BackendManager, ServerInfo};
use power::SleepGuard;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem, Submenu};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, RunEvent, State, WindowEvent};

struct AppState {
    backend: BackendManager,
    active_jobs: Arc<AtomicUsize>,
    quitting: Arc<AtomicBool>,
}

#[tauri::command]
fn get_server_info(state: State<'_, AppState>) -> ServerInfo {
    state.backend.info()
}

#[tauri::command]
fn has_active_jobs(state: State<'_, AppState>) -> bool {
    state.active_jobs.load(Ordering::Relaxed) > 0
}

#[tauri::command]
fn restart_backend(app: AppHandle, state: State<'_, AppState>) {
    state.backend.start_async(app);
}

#[tauri::command]
fn quit_app(app: AppHandle, state: State<'_, AppState>) {
    state.quitting.store(true, Ordering::SeqCst);
    state.backend.shutdown();
    app.exit(0);
}

fn show_main_window(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    }
}

fn build_app_menu(app: &AppHandle) -> tauri::Result<Menu<tauri::Wry>> {
    let new_project = MenuItem::with_id(app, "new_project", "New Project", true, Some("CmdOrCtrl+N"))?;
    let show_models = MenuItem::with_id(app, "show_models", "Starting Models", true, None::<&str>)?;
    let show_addons = MenuItem::with_id(app, "show_addons", "Add-ons", true, None::<&str>)?;
    let show_server = MenuItem::with_id(app, "show_server", "Server & Hardware", true, Some("CmdOrCtrl+,"))?;
    let quit_item = MenuItem::with_id(app, "quit", "Quit Actuator", true, Some("CmdOrCtrl+Q"))?;

    let file_menu = Submenu::with_items(
        app,
        "File",
        true,
        &[
            &new_project,
            &PredefinedMenuItem::separator(app)?,
            &show_models,
            &show_addons,
            &show_server,
            &PredefinedMenuItem::separator(app)?,
            &quit_item,
        ],
    )?;

    let edit_menu = Submenu::with_items(
        app,
        "Edit",
        true,
        &[
            &PredefinedMenuItem::undo(app, None)?,
            &PredefinedMenuItem::redo(app, None)?,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::cut(app, None)?,
            &PredefinedMenuItem::copy(app, None)?,
            &PredefinedMenuItem::paste(app, None)?,
            &PredefinedMenuItem::select_all(app, None)?,
        ],
    )?;

    let window_menu = Submenu::with_items(
        app,
        "Window",
        true,
        &[
            &PredefinedMenuItem::minimize(app, None)?,
            &PredefinedMenuItem::close_window(app, None)?,
        ],
    )?;

    Menu::with_items(app, &[&file_menu, &edit_menu, &window_menu])
}

fn build_tray(app: &AppHandle) -> tauri::Result<()> {
    let show_item = MenuItem::with_id(app, "tray_show", "Show Actuator Studio", true, None::<&str>)?;
    let status_item = MenuItem::with_id(app, "tray_status", "Idle — no active jobs", false, None::<&str>)?;
    let quit_item = MenuItem::with_id(app, "tray_quit", "Quit Actuator", true, None::<&str>)?;
    let tray_menu = Menu::with_items(
        app,
        &[
            &show_item,
            &status_item,
            &PredefinedMenuItem::separator(app)?,
            &quit_item,
        ],
    )?;

    let mut builder = TrayIconBuilder::with_id("actuator-tray")
        .menu(&tray_menu)
        .tooltip("Actuator Studio")
        .on_menu_event(|app, event| match event.id().as_ref() {
            "tray_show" => show_main_window(app),
            "tray_quit" => {
                let state = app.state::<AppState>();
                state.quitting.store(true, Ordering::SeqCst);
                state.backend.shutdown();
                app.exit(0);
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                show_main_window(tray.app_handle());
            }
        });

    if let Some(icon) = app.default_window_icon().cloned() {
        builder = builder.icon(icon);
    }
    let _ = builder.build(app)?;
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let backend = BackendManager::new();
    let active_jobs = Arc::new(AtomicUsize::new(0));
    let quitting = Arc::new(AtomicBool::new(false));

    let backend_for_exit = backend.clone();
    let active_for_close = active_jobs.clone();
    let quitting_for_close = quitting.clone();

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| {
            show_main_window(app);
        }))
        .manage(AppState {
            backend: backend.clone(),
            active_jobs: active_jobs.clone(),
            quitting: quitting.clone(),
        })
        .invoke_handler(tauri::generate_handler![
            get_server_info,
            has_active_jobs,
            restart_backend,
            quit_app
        ])
        .setup(move |app| {
            let handle = app.handle().clone();
            if let Ok(menu) = build_app_menu(&handle) {
                let _ = app.set_menu(menu);
            }
            let _ = build_tray(&handle);

            app.on_menu_event(|app, event| {
                let id = event.id().as_ref();
                if id == "quit" {
                    let state = app.state::<AppState>();
                    state.quitting.store(true, Ordering::SeqCst);
                    state.backend.shutdown();
                    app.exit(0);
                    return;
                }
                if let Some(win) = app.get_webview_window("main") {
                    let _ = win.eval(&format!(
                        "window.dispatchEvent(new CustomEvent('actuator:menu', {{ detail: '{id}' }}));"
                    ));
                }
            });

            // Start managed backend + first-launch bootstrapper in background thread.
            backend.start_async(handle.clone());

            // Background watcher: polls active job count to manage sleep prevention and tray status.
            let watcher_backend = backend.clone();
            let watcher_jobs = active_jobs.clone();
            let watcher_quitting = quitting.clone();
            let watcher_handle = handle.clone();
            std::thread::spawn(move || {
                let mut sleep_guard = SleepGuard::new();
                while !watcher_quitting.load(Ordering::Relaxed) {
                    let count = watcher_backend.active_job_count();
                    watcher_jobs.store(count, Ordering::Relaxed);
                    sleep_guard.set_active(count > 0);
                    if let Some(tray) = watcher_handle.tray_by_id("actuator-tray") {
                        let tip = if count > 0 {
                            format!("Actuator Studio — {count} active job(s) running")
                        } else {
                            "Actuator Studio — Idle".to_string()
                        };
                        let _ = tray.set_tooltip(Some(tip));
                    }
                    std::thread::sleep(Duration::from_secs(3));
                }
                sleep_guard.set_active(false);
            });

            Ok(())
        })
        .on_window_event(move |window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                if quitting_for_close.load(Ordering::Relaxed) {
                    return;
                }
                let running = active_for_close.load(Ordering::Relaxed);
                // Keep training jobs running in background when the window is closed!
                if running > 0 || cfg!(target_os = "macos") {
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building Actuator desktop application");

    app.run(move |_handle, event| {
        if let RunEvent::Exit = event {
            backend_for_exit.shutdown();
        }
    });
}
