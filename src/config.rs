use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QualityProfile {
    /// 48 kHz DPDFNet8 INT8 (~3.1 ms/frame, ~1.9% CPU on 7800X3D) — strongest keyboard & voice denoising
    MaxDenoise48k,
    /// 48 kHz DPDFNet2 INT8 (~1.07 ms/frame, ~0.7% CPU on 7800X3D) — balanced speed & quality
    Balanced48k,
    /// 48 kHz DPDFNet2 FP32 (~1.25 ms/frame, ~0.8% CPU on 7800X3D) — studio FP32
    Studio48k,
    /// 16 kHz DPDFNet2 INT8 (~0.75 ms/frame, ~0.5% CPU on 7800X3D) — lowest CPU
    UltraLight16k,
}

impl QualityProfile {
    pub fn filename(self) -> &'static str {
        match self {
            QualityProfile::MaxDenoise48k => "dpdfnet8_48khz_hr_t1_qint8.onnx",
            QualityProfile::Balanced48k => "dpdfnet2_48khz_hr_t1_qint8.onnx",
            QualityProfile::Studio48k => "dpdfnet2_48khz_hr_t1_fp32.onnx",
            QualityProfile::UltraLight16k => "dpdfnet2_t1_qint8.onnx",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            QualityProfile::MaxDenoise48k => "Max Denoise (48 kHz DPDFNet8)",
            QualityProfile::Balanced48k => "Balanced (48 kHz DPDFNet2 INT8)",
            QualityProfile::Studio48k => "Studio (48 kHz DPDFNet2 FP32)",
            QualityProfile::UltraLight16k => "Ultra-Light (16 kHz INT8)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            QualityProfile::MaxDenoise48k => "48k DPDFNet8",
            QualityProfile::Balanced48k => "48k INT8",
            QualityProfile::Studio48k => "48k FP32",
            QualityProfile::UltraLight16k => "16k INT8",
        }
    }

    pub fn all() -> [QualityProfile; 4] {
        [
            QualityProfile::MaxDenoise48k,
            QualityProfile::Balanced48k,
            QualityProfile::Studio48k,
            QualityProfile::UltraLight16k,
        ]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub input_device: Option<String>,
    pub output_device: Option<String>,
    pub profile: QualityProfile,
    pub enabled: bool,
    /// Wet/dry mix: 1.0 = 100% denoised, 0.0 = raw mic
    pub mix: f32,
    /// Output gain in dB (0.0 ..= 24.0) with soft-limiter protection
    #[serde(default = "default_gain_db")]
    pub gain_db: f32,
}

fn default_gain_db() -> f32 {
    12.0
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            input_device: None,
            output_device: None,
            profile: QualityProfile::MaxDenoise48k,
            enabled: true,
            mix: 1.0,
            gain_db: default_gain_db(),
        }
    }
}

impl AppConfig {
    pub fn config_path() -> PathBuf {
        let base = dirs::config_dir().unwrap_or_else(|| PathBuf::from("."));
        base.join("live-crisp").join("config.json")
    }

    pub fn load() -> Self {
        let path = Self::config_path();
        fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        let path = Self::config_path();
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = fs::write(&path, json);
        }
    }
}

pub fn find_model_path(profile: QualityProfile) -> Option<PathBuf> {
    let fname = profile.filename();
    let mut candidates = Vec::new();

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models").join(fname));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("models").join(fname));
    }
    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join(".cache").join("live-crisp").join("models").join(fname));
    }
    if let Some(cfg) = dirs::config_dir() {
        candidates.push(cfg.join("live-crisp").join("models").join(fname));
    }

    candidates.into_iter().find(|p| p.is_file())
}

pub fn find_onnxruntime_dll() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let local = dir.join("onnxruntime.dll");
            if local.is_file() {
                return Some(local);
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let local = cwd.join("onnxruntime.dll");
        if local.is_file() {
            return Some(local);
        }
    }
    // Check common Python site-packages locations on Windows
    if let Some(local_app) = dirs::data_local_dir() {
        let py_root = local_app.join("Programs").join("Python");
        if let Ok(entries) = fs::read_dir(py_root) {
            for entry in entries.flatten() {
                let dll = entry
                    .path()
                    .join("Lib")
                    .join("site-packages")
                    .join("onnxruntime")
                    .join("capi")
                    .join("onnxruntime.dll");
                if dll.is_file() {
                    return Some(dll);
                }
            }
        }
    }
    None
}
