use crate::config::{find_model_path, QualityProfile};
use crate::denoiser::{DpdfNetDenoiser, Resampler48to16};
use anyhow::{anyhow, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, Host, SampleFormat, Stream, StreamConfig};
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::HeapRb;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const STREAM_SR: u32 = 48_000;
const HOP_48K: usize = 480; // 10 ms at 48 kHz
const MAX_BUFFER_SAMPLES: usize = HOP_48K * 8; // 80 ms anti-drift cap
const DRY_DELAY_HOPS: usize = 4; // Matches DPDFNet's 4-frame (40 ms) internal lookahead delay

pub struct SharedControls {
    pub enabled: AtomicBool,
    /// f32 bits of wet/dry mix (0.0..=1.0)
    pub mix_bits: AtomicU32,
    /// f32 bits of linear output gain
    pub gain_bits: AtomicU32,
    /// EMA of per-frame (10 ms) inference time in microseconds
    pub frame_us: AtomicU32,
    pub running: AtomicBool,
}

impl SharedControls {
    pub fn new(enabled: bool, mix: f32, gain_db: f32) -> Arc<Self> {
        let lin = 10.0f32.powf(gain_db / 20.0);
        Arc::new(Self {
            enabled: AtomicBool::new(enabled),
            mix_bits: AtomicU32::new(mix.to_bits()),
            gain_bits: AtomicU32::new(lin.to_bits()),
            frame_us: AtomicU32::new(0),
            running: AtomicBool::new(true),
        })
    }

    pub fn set_enabled(&self, v: bool) {
        self.enabled.store(v, Ordering::Relaxed);
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    pub fn set_mix(&self, mix: f32) {
        self.mix_bits.store(mix.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    pub fn mix(&self) -> f32 {
        f32::from_bits(self.mix_bits.load(Ordering::Relaxed))
    }

    pub fn set_gain_db(&self, gain_db: f32) {
        let lin = 10.0f32.powf(gain_db.clamp(-6.0, 24.0) / 20.0);
        self.gain_bits.store(lin.to_bits(), Ordering::Relaxed);
    }

    pub fn gain_linear(&self) -> f32 {
        f32::from_bits(self.gain_bits.load(Ordering::Relaxed))
    }

    pub fn frame_ms(&self) -> f32 {
        self.frame_us.load(Ordering::Relaxed) as f32 / 1000.0
    }
}

/// Transparent soft-limiter: unity below 0.8, smooth tanh saturation up to 0.99 so boosted speech never hard-clips.
#[inline]
fn soft_limit(x: f32) -> f32 {
    let a = x.abs();
    if a <= 0.8 {
        x
    } else {
        x.signum() * (0.8 + 0.19 * ((a - 0.8) / 0.19).tanh())
    }
}

pub fn wasapi_host() -> Host {
    #[cfg(target_os = "windows")]
    {
        cpal::host_from_id(cpal::HostId::Wasapi).unwrap_or_else(|_| cpal::default_host())
    }
    #[cfg(not(target_os = "windows"))]
    {
        cpal::default_host()
    }
}

fn device_name(d: &Device) -> Option<String> {
    d.description().ok().map(|desc| desc.name().to_string())
}

pub fn list_input_devices() -> Vec<String> {
    let host = wasapi_host();
    host.input_devices()
        .map(|it| it.filter_map(|d| device_name(&d)).collect())
        .unwrap_or_default()
}

pub fn list_output_devices() -> Vec<String> {
    let host = wasapi_host();
    host.output_devices()
        .map(|it| it.filter_map(|d| device_name(&d)).collect())
        .unwrap_or_default()
}

pub fn pick_default_input_name(devices: &[String]) -> Option<String> {
    devices
        .iter()
        .find(|n| n.to_lowercase().contains("fantech leviosa"))
        .cloned()
        .or_else(|| {
            wasapi_host()
                .default_input_device()
                .and_then(|d| device_name(&d))
        })
        .or_else(|| devices.first().cloned())
}

pub fn pick_default_output_name(devices: &[String]) -> Option<String> {
    devices
        .iter()
        .find(|n| {
            let l = n.to_lowercase();
            l.contains("cable input") && !l.contains("16ch")
        })
        .or_else(|| {
            devices
                .iter()
                .find(|n| n.to_lowercase().contains("vb-audio"))
        })
        .cloned()
        .or_else(|| {
            wasapi_host()
                .default_output_device()
                .and_then(|d| device_name(&d))
        })
        .or_else(|| devices.first().cloned())
}

fn find_input_device(host: &Host, name: &str) -> Result<Device> {
    host.input_devices()?
        .find(|d| device_name(d).as_deref() == Some(name))
        .ok_or_else(|| anyhow!("input device not found: {name}"))
}

fn find_output_device(host: &Host, name: &str) -> Result<Device> {
    host.output_devices()?
        .find(|d| device_name(d).as_deref() == Some(name))
        .ok_or_else(|| anyhow!("output device not found: {name}"))
}

pub struct AudioPipeline {
    _in_stream: Stream,
    _out_stream: Stream,
    controls: Arc<SharedControls>,
    worker: Option<JoinHandle<()>>,
    pub input_name: String,
    pub output_name: String,
    pub profile: QualityProfile,
}

impl AudioPipeline {
    pub fn start(
        input_name: &str,
        output_name: &str,
        profile: QualityProfile,
        controls: Arc<SharedControls>,
    ) -> Result<Self> {
        let model_path = find_model_path(profile).ok_or_else(|| {
            anyhow!(
                "Model file '{}' not found. Run scripts/prepare-models.py first.",
                profile.filename()
            )
        })?;

        let mut denoiser = DpdfNetDenoiser::load(&model_path)?;
        let is_16k = denoiser.model_sample_rate == 16_000;

        let host = wasapi_host();
        let in_dev = find_input_device(&host, input_name)?;
        let out_dev = find_output_device(&host, output_name)?;

        let in_default = in_dev.default_input_config().context("input default config")?;
        let out_default = out_dev.default_output_config().context("output default config")?;

        let in_channels = in_default.channels() as usize;
        let out_channels = out_default.channels() as usize;

        let in_cfg = StreamConfig {
            channels: in_default.channels(),
            sample_rate: STREAM_SR,
            buffer_size: cpal::BufferSize::Default,
        };
        let out_cfg = StreamConfig {
            channels: out_default.channels(),
            sample_rate: STREAM_SR,
            buffer_size: cpal::BufferSize::Default,
        };

        let in_rb = HeapRb::<f32>::new(HOP_48K * 16);
        let (mut in_prod, mut in_cons) = in_rb.split();

        let out_rb = HeapRb::<f32>::new(HOP_48K * 16);
        let (mut out_prod, mut out_cons) = out_rb.split();

        // Pre-fill 30 ms of silence in output buffer for glitch-free startup
        for _ in 0..(HOP_48K * 3) {
            let _ = out_prod.try_push(0.0);
        }

        let in_stream = match in_default.sample_format() {
            SampleFormat::F32 => in_dev.build_input_stream(
                in_cfg,
                move |data: &[f32], _| {
                    for frame in data.chunks_exact(in_channels) {
                        let mono = frame.iter().copied().sum::<f32>() / in_channels as f32;
                        let _ = in_prod.try_push(mono);
                    }
                },
                |err| eprintln!("input stream error: {err}"),
                None,
            )?,
            SampleFormat::I16 => in_dev.build_input_stream(
                in_cfg,
                move |data: &[i16], _| {
                    for frame in data.chunks_exact(in_channels) {
                        let mono = frame.iter().map(|&s| s as f32 / 32768.0).sum::<f32>()
                            / in_channels as f32;
                        let _ = in_prod.try_push(mono);
                    }
                },
                |err| eprintln!("input stream error: {err}"),
                None,
            )?,
            other => return Err(anyhow!("unsupported input sample format: {other:?}")),
        };

        let out_stream = match out_default.sample_format() {
            SampleFormat::F32 => out_dev.build_output_stream(
                out_cfg,
                move |data: &mut [f32], _| {
                    // Anti-drift: if output queue ever grows too large, drop oldest samples
                    if out_cons.occupied_len() > MAX_BUFFER_SAMPLES {
                        let excess = out_cons.occupied_len() - HOP_48K * 2;
                        out_cons.skip(excess);
                    }
                    for frame in data.chunks_exact_mut(out_channels) {
                        let sample = out_cons.try_pop().unwrap_or(0.0);
                        for ch in frame.iter_mut() {
                            *ch = sample;
                        }
                    }
                },
                |err| eprintln!("output stream error: {err}"),
                None,
            )?,
            SampleFormat::I16 => out_dev.build_output_stream(
                out_cfg,
                move |data: &mut [i16], _| {
                    if out_cons.occupied_len() > MAX_BUFFER_SAMPLES {
                        let excess = out_cons.occupied_len() - HOP_48K * 2;
                        out_cons.skip(excess);
                    }
                    for frame in data.chunks_exact_mut(out_channels) {
                        let sample = out_cons.try_pop().unwrap_or(0.0);
                        let s16 = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
                        for ch in frame.iter_mut() {
                            *ch = s16;
                        }
                    }
                },
                |err| eprintln!("output stream error: {err}"),
                None,
            )?,
            other => return Err(anyhow!("unsupported output sample format: {other:?}")),
        };

        controls.running.store(true, Ordering::Relaxed);
        let worker_controls = Arc::clone(&controls);

        let worker = thread::Builder::new()
            .name("live-crisp-dsp".to_string())
            .spawn(move || {
                #[cfg(target_os = "windows")]
                unsafe {
                    use windows_sys::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
                    };
                    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
                }

                let mut resampler = Resampler48to16::new();
                let mut raw_48k = [0.0f32; HOP_48K];
                let mut boosted_48k = [0.0f32; HOP_48K];
                let mut clean_48k = [0.0f32; HOP_48K];
                let mut raw_16k = [0.0f32; 160];
                let mut clean_16k = [0.0f32; 160];
                // 4-frame (40 ms) delay line so dry/wet mix is time-aligned (no metallic comb-filtering!)
                let mut dry_ring = [[0.0f32; HOP_48K]; DRY_DELAY_HOPS];
                let mut dry_idx = 0usize;
                let mut ema_us = 0.0f32;
                let mut was_enabled = worker_controls.is_enabled();

                while worker_controls.running.load(Ordering::Relaxed) {
                    // Anti-drift on input side
                    if in_cons.occupied_len() > MAX_BUFFER_SAMPLES {
                        let excess = in_cons.occupied_len() - HOP_48K;
                        in_cons.skip(excess);
                    }

                    if in_cons.occupied_len() < HOP_48K {
                        thread::sleep(Duration::from_millis(1));
                        continue;
                    }

                    let gain = worker_controls.gain_linear();
                    for i in 0..HOP_48K {
                        let s = in_cons.try_pop().unwrap_or(0.0);
                        raw_48k[i] = s;
                        // Apply input pre-gain BEFORE DPDFNet so quiet USB mics hit healthy speech levels
                        boosted_48k[i] = soft_limit(s * gain);
                    }

                    let enabled = worker_controls.is_enabled();
                    if enabled && !was_enabled {
                        denoiser.reset();
                        resampler.reset();
                        for slot in &mut dry_ring {
                            slot.fill(0.0);
                        }
                    }
                    was_enabled = enabled;

                    if !enabled {
                        worker_controls.frame_us.store(0, Ordering::Relaxed);
                        for &s in &boosted_48k {
                            let _ = out_prod.try_push(s);
                        }
                        continue;
                    }

                    let t0 = Instant::now();
                    let ok = if is_16k {
                        resampler.downsample_3x(&boosted_48k, &mut raw_16k);
                        let r = denoiser.process_hop(&raw_16k, &mut clean_16k);
                        resampler.upsample_3x(&clean_16k, &mut clean_48k);
                        r.is_ok()
                    } else {
                        denoiser.process_hop(&boosted_48k, &mut clean_48k).is_ok()
                    };
                    let elapsed_us = t0.elapsed().as_micros() as f32;
                    ema_us = if ema_us == 0.0 {
                        elapsed_us
                    } else {
                        ema_us * 0.92 + elapsed_us * 0.08
                    };
                    worker_controls
                        .frame_us
                        .store(ema_us as u32, Ordering::Relaxed);

                    let delayed_dry = dry_ring[dry_idx];
                    dry_ring[dry_idx] = boosted_48k;
                    dry_idx = (dry_idx + 1) % DRY_DELAY_HOPS;

                    let mix = worker_controls.mix();
                    if ok {
                        let dry = 1.0 - mix;
                        for i in 0..HOP_48K {
                            let out_s = if dry <= 0.001 {
                                soft_limit(clean_48k[i])
                            } else {
                                soft_limit(clean_48k[i] * mix + delayed_dry[i] * dry)
                            };
                            let _ = out_prod.try_push(out_s);
                        }
                    } else {
                        for &s in &boosted_48k {
                            let _ = out_prod.try_push(s);
                        }
                    }
                }
            })?;

        in_stream.play()?;
        out_stream.play()?;

        Ok(Self {
            _in_stream: in_stream,
            _out_stream: out_stream,
            controls,
            worker: Some(worker),
            input_name: input_name.to_string(),
            output_name: output_name.to_string(),
            profile,
        })
    }
}

impl Drop for AudioPipeline {
    fn drop(&mut self) {
        self.controls.running.store(false, Ordering::Relaxed);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}
