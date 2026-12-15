#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio;
mod config;
mod denoiser;
mod icon;

use crate::audio::{
    list_input_devices, list_output_devices, pick_default_input_name, pick_default_output_name,
    AudioPipeline, SharedControls,
};
use crate::config::{AppConfig, QualityProfile};
use crate::icon::{create_tray_icon, TrayState};
use std::collections::HashMap;
use std::sync::Arc;
use tray_icon::menu::{CheckMenuItem, Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem, Submenu};
use tray_icon::{TrayIcon, TrayIconBuilder};

const MIX_PRESETS: [(&str, f32); 3] = [
    ("100% (Full Denoise)", 1.0),
    ("85% (Natural)", 0.85),
    ("70% (Light)", 0.70),
];

const GAIN_PRESETS: [(&str, f32); 5] = [
    ("0 dB (Unity)", 0.0),
    ("+6 dB (2x)", 6.0),
    ("+12 dB (Recommended)", 12.0),
    ("+18 dB (Loud)", 18.0),
    ("+24 dB (Max)", 24.0),
];

#[cfg(target_os = "windows")]
mod startup {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::Registry::{
        RegCloseKey, RegDeleteValueW, RegOpenKeyExW, RegQueryValueExW, RegSetValueExW,
        HKEY_CURRENT_USER, KEY_READ, KEY_WRITE, REG_SZ,
    };

    const RUN_KEY: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\Run";
    const VALUE_NAME: &str = "LiveCrisp";

    fn to_wide(s: &str) -> Vec<u16> {
        OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
    }

    pub fn is_enabled() -> bool {
        unsafe {
            let mut hkey = std::ptr::null_mut();
            let sub = to_wide(RUN_KEY);
            if RegOpenKeyExW(HKEY_CURRENT_USER, sub.as_ptr(), 0, KEY_READ, &mut hkey) != 0 {
                return false;
            }
            let val = to_wide(VALUE_NAME);
            let mut size = 0u32;
            let ok = RegQueryValueExW(
                hkey,
                val.as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut size,
            ) == 0;
            RegCloseKey(hkey);
            ok
        }
    }

    pub fn set_enabled(enable: bool) {
        unsafe {
            let mut hkey = std::ptr::null_mut();
            let sub = to_wide(RUN_KEY);
            if RegOpenKeyExW(HKEY_CURRENT_USER, sub.as_ptr(), 0, KEY_WRITE, &mut hkey) != 0 {
                return;
            }
            let val = to_wide(VALUE_NAME);
            if enable {
                if let Ok(exe) = std::env::current_exe() {
                    let cmd = format!("\"{}\"", exe.display());
                    let data = to_wide(&cmd);
                    let _ = RegSetValueExW(
                        hkey,
                        val.as_ptr(),
                        0,
                        REG_SZ,
                        data.as_ptr() as *const u8,
                        (data.len() * 2) as u32,
                    );
                }
            } else {
                let _ = RegDeleteValueW(hkey, val.as_ptr());
            }
            RegCloseKey(hkey);
        }
    }
}

struct AppState {
    config: AppConfig,
    controls: Arc<SharedControls>,
    pipeline: Option<AudioPipeline>,
    last_error: Option<String>,
    tray: TrayIcon,
    status_item: MenuItem,
    toggle_item: CheckMenuItem,
    startup_item: CheckMenuItem,
    input_items: HashMap<MenuId, (String, CheckMenuItem)>,
    output_items: HashMap<MenuId, (String, CheckMenuItem)>,
    profile_items: HashMap<MenuId, (QualityProfile, CheckMenuItem)>,
    mix_items: HashMap<MenuId, (f32, CheckMenuItem)>,
    gain_items: HashMap<MenuId, (f32, CheckMenuItem)>,
    quit_id: MenuId,
    logical_threads: f32,
}

impl AppState {
    fn start_pipeline(&mut self) {
        self.pipeline = None;
        let Some(inp) = self.config.input_device.clone() else {
            self.last_error = Some("No input microphone found".into());
            self.refresh_ui();
            return;
        };
        let Some(out) = self.config.output_device.clone() else {
            self.last_error = Some("No output audio device found".into());
            self.refresh_ui();
            return;
        };

        self.controls.set_enabled(self.config.enabled);
        self.controls.set_mix(self.config.mix);
        self.controls.set_gain_db(self.config.gain_db);

        match AudioPipeline::start(&inp, &out, self.config.profile, Arc::clone(&self.controls)) {
            Ok(p) => {
                self.pipeline = Some(p);
                self.last_error = None;
            }
            Err(e) => {
                self.last_error = Some(e.to_string());
            }
        }
        self.refresh_ui();
    }

    fn refresh_ui(&self) {
        let (state, status_text, tooltip) = if let Some(err) = &self.last_error {
            let short = if err.len() > 48 { &err[..48] } else { err };
            (
                TrayState::Error,
                format!("Live Crisp • Error: {short}"),
                format!("Live Crisp — Error: {err}"),
            )
        } else if !self.config.enabled {
            (
                TrayState::Bypass,
                "Live Crisp • Bypass (Raw Mic)".to_string(),
                "Live Crisp — Bypass (pass-through)".to_string(),
            )
        } else {
            let ms = self.controls.frame_ms();
            // 10 ms frame budget; total CPU% = (ms / 10.0) / logical_threads * 100
            let cpu_pct = (ms / 10.0) * 100.0 / self.logical_threads.max(1.0);
            let prof = self.config.profile.short_label();
            let text = if ms > 0.01 {
                format!("Live Crisp • Active ({prof} | {ms:.2} ms | ~{cpu_pct:.1}% CPU)")
            } else {
                format!("Live Crisp • Active ({prof})")
            };
            let tip = format!(
                "Live Crisp — Active ({})\nIn: {}\nOut: {}",
                self.config.profile.label(),
                self.config.input_device.as_deref().unwrap_or("None"),
                self.config.output_device.as_deref().unwrap_or("None"),
            );
            (TrayState::Active, text, tip)
        };

        self.status_item.set_text(status_text);
        let _ = self.tray.set_icon(Some(create_tray_icon(state)));
        let _ = self.tray.set_tooltip(Some(tooltip));
    }

    fn sync_checkmarks(&self) {
        self.toggle_item.set_checked(self.config.enabled);
        for (name, item) in self.input_items.values() {
            item.set_checked(self.config.input_device.as_deref() == Some(name.as_str()));
        }
        for (name, item) in self.output_items.values() {
            item.set_checked(self.config.output_device.as_deref() == Some(name.as_str()));
        }
        for (prof, item) in self.profile_items.values() {
            item.set_checked(*prof == self.config.profile);
        }
        for (mix, item) in self.mix_items.values() {
            item.set_checked((*mix - self.config.mix).abs() < 0.02);
        }
        for (gain_db, item) in self.gain_items.values() {
            item.set_checked((*gain_db - self.config.gain_db).abs() < 0.5);
        }
    }

    fn handle_menu_event(&mut self, id: MenuId) -> bool {
        if id == self.quit_id {
            return true;
        }
        if id == *self.toggle_item.id() {
            self.config.enabled = !self.config.enabled;
            self.controls.set_enabled(self.config.enabled);
            self.config.save();
            self.sync_checkmarks();
            self.refresh_ui();
            return false;
        }
        #[cfg(target_os = "windows")]
        if id == *self.startup_item.id() {
            let next = !startup::is_enabled();
            startup::set_enabled(next);
            self.startup_item.set_checked(startup::is_enabled());
            return false;
        }
        if let Some((name, _)) = self.input_items.get(&id) {
            self.config.input_device = Some(name.clone());
            self.config.save();
            self.sync_checkmarks();
            self.start_pipeline();
            return false;
        }
        if let Some((name, _)) = self.output_items.get(&id) {
            self.config.output_device = Some(name.clone());
            self.config.save();
            self.sync_checkmarks();
            self.start_pipeline();
            return false;
        }
        if let Some((prof, _)) = self.profile_items.get(&id) {
            self.config.profile = *prof;
            self.config.save();
            self.sync_checkmarks();
            self.start_pipeline();
            return false;
        }
        if let Some((mix, _)) = self.mix_items.get(&id) {
            self.config.mix = *mix;
            self.controls.set_mix(*mix);
            self.config.save();
            self.sync_checkmarks();
            return false;
        }
        if let Some((gain_db, _)) = self.gain_items.get(&id) {
            self.config.gain_db = *gain_db;
            self.controls.set_gain_db(*gain_db);
            self.config.save();
            self.sync_checkmarks();
            return false;
        }
        false
    }
}

fn main() {
    let mut cfg = AppConfig::load();
    let inputs = list_input_devices();
    let outputs = list_output_devices();

    if cfg.input_device.as_ref().map_or(true, |n| !inputs.contains(n)) {
        cfg.input_device = pick_default_input_name(&inputs);
    }
    if cfg.output_device.as_ref().map_or(true, |n| !outputs.contains(n)) {
        cfg.output_device = pick_default_output_name(&outputs);
    }
    cfg.save();

    let menu = Menu::new();
    let status_item = MenuItem::new("Live Crisp • Starting...", false, None);
    let toggle_item = CheckMenuItem::new("Denoise Active", true, cfg.enabled, None);

    let input_menu = Submenu::new("Input Microphone", true);
    let mut input_items = HashMap::new();
    for name in &inputs {
        let checked = cfg.input_device.as_deref() == Some(name.as_str());
        let item = CheckMenuItem::new(name, true, checked, None);
        let _ = input_menu.append(&item);
        input_items.insert(item.id().clone(), (name.clone(), item));
    }

    let output_menu = Submenu::new("Output Virtual Cable", true);
    let mut output_items = HashMap::new();
    for name in &outputs {
        let checked = cfg.output_device.as_deref() == Some(name.as_str());
        let item = CheckMenuItem::new(name, true, checked, None);
        let _ = output_menu.append(&item);
        output_items.insert(item.id().clone(), (name.clone(), item));
    }

    let profile_menu = Submenu::new("Quality Profile", true);
    let mut profile_items = HashMap::new();
    for prof in QualityProfile::all() {
        let item = CheckMenuItem::new(prof.label(), true, prof == cfg.profile, None);
        let _ = profile_menu.append(&item);
        profile_items.insert(item.id().clone(), (prof, item));
    }

    let mix_menu = Submenu::new("Denoise Strength", true);
    let mut mix_items = HashMap::new();
    for &(label, val) in &MIX_PRESETS {
        let item = CheckMenuItem::new(label, true, (cfg.mix - val).abs() < 0.02, None);
        let _ = mix_menu.append(&item);
        mix_items.insert(item.id().clone(), (val, item));
    }

    let gain_menu = Submenu::new("Mic Pre-Gain (Boost)", true);
    let mut gain_items = HashMap::new();
    for &(label, db) in &GAIN_PRESETS {
        let item = CheckMenuItem::new(label, true, (cfg.gain_db - db).abs() < 0.5, None);
        let _ = gain_menu.append(&item);
        gain_items.insert(item.id().clone(), (db, item));
    }

    #[cfg(target_os = "windows")]
    let startup_checked = startup::is_enabled();
    #[cfg(not(target_os = "windows"))]
    let startup_checked = false;
    let startup_item = CheckMenuItem::new("Start with Windows", true, startup_checked, None);

    let quit_item = MenuItem::new("Quit", true, None);
    let quit_id = quit_item.id().clone();

    let _ = menu.append(&status_item);
    let _ = menu.append(&PredefinedMenuItem::separator());
    let _ = menu.append(&toggle_item);
    let _ = menu.append(&PredefinedMenuItem::separator());
    let _ = menu.append(&input_menu);
    let _ = menu.append(&output_menu);
    let _ = menu.append(&profile_menu);
    let _ = menu.append(&mix_menu);
    let _ = menu.append(&gain_menu);
    let _ = menu.append(&PredefinedMenuItem::separator());
    let _ = menu.append(&startup_item);
    let _ = menu.append(&quit_item);

    let tray = TrayIconBuilder::new()
        .with_menu(Box::new(menu))
        .with_tooltip("Live Crisp — Starting...")
        .with_icon(create_tray_icon(TrayState::Active))
        .build()
        .expect("failed to create system tray icon");

    let logical_threads = std::thread::available_parallelism()
        .map(|n| n.get() as f32)
        .unwrap_or(8.0);

    let controls = SharedControls::new(cfg.enabled, cfg.mix, cfg.gain_db);
    let mut app = AppState {
        config: cfg,
        controls,
        pipeline: None,
        last_error: None,
        tray,
        status_item,
        toggle_item,
        startup_item,
        input_items,
        output_items,
        profile_items,
        mix_items,
        gain_items,
        quit_id,
        logical_threads,
    };

    app.start_pipeline();

    // Native Windows message loop with 1.5s periodic timer for live stats & menu dispatch
    #[cfg(target_os = "windows")]
    unsafe {
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            DispatchMessageW, GetMessageW, KillTimer, SetTimer, TranslateMessage, MSG,
        };

        let timer_id = SetTimer(std::ptr::null_mut(), 0, 1500, None);
        let mut msg: MSG = std::mem::zeroed();
        let menu_rx = MenuEvent::receiver();

        while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);

            let mut should_quit = false;
            while let Ok(ev) = menu_rx.try_recv() {
                if app.handle_menu_event(ev.id) {
                    should_quit = true;
                    break;
                }
            }
            if should_quit {
                break;
            }
            app.refresh_ui();
        }
        if timer_id != 0 {
            KillTimer(std::ptr::null_mut(), timer_id);
        }
    }
}
