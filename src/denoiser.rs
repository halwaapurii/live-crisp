use crate::config::find_onnxruntime_dll;
use anyhow::{anyhow, Context, Result};
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::f32::consts::PI;
use std::path::Path;
use std::sync::{Arc, OnceLock};

static ORT_ENV: OnceLock<Environment> = OnceLock::new();

fn ort_environment() -> Result<&'static Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = if let Some(dll) = find_onnxruntime_dll() {
        ort::init_from(&dll)
            .map_err(|e| anyhow!("failed to load onnxruntime.dll ({}): {e}", dll.display()))?
            .with_name("live-crisp")
            .build()
            .map_err(|e| anyhow!("failed to build ORT environment: {e}"))?
    } else {
        ort::init()
            .with_name("live-crisp")
            .build()
            .map_err(|e| anyhow!("failed to build ORT environment: {e}"))?
    };
    let _ = ORT_ENV.set(env);
    Ok(ORT_ENV.get().expect("ORT_ENV initialized"))
}

/// Exact Vorbis analysis/synthesis window used by Ceva-IP/DPDFNet & fast-dpdfnet.
fn make_vorbis_window(n_fft: usize) -> Vec<f32> {
    (0..n_fft)
        .map(|i| {
            let s = (PI * (i as f32 + 0.5) / n_fft as f32).sin();
            (0.5 * PI * s * s).sin()
        })
        .collect()
}

fn parse_csv_f32(s: &str) -> Result<Vec<f32>> {
    s.split(',')
        .map(|v| v.trim().parse::<f32>().context("invalid float in model metadata"))
        .collect()
}

/// Real-time frame-by-frame (10 ms hop) DPDFNet denoiser using ONNX Runtime + SIMD RealFFT.
/// Supports both 48 kHz (`dpdfnet2_48khz_hr`) and 16 kHz (`dpdfnet2` / `dpdfnet4`) T=1 models.
pub struct DpdfNetDenoiser {
    session: Session,
    pub model_sample_rate: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub freq_bins: usize,

    window: Vec<f32>,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,

    // Reusable pre-allocated scratch buffers (zero heap allocations on the hot audio path!)
    prev_hop: Vec<f32>,
    ola_tail: Vec<f32>,
    time_buf: Vec<f32>,
    fft_scratch: Vec<realfft::num_complex::Complex<f32>>,
    ifft_scratch: Vec<realfft::num_complex::Complex<f32>>,
    complex_buf: Vec<realfft::num_complex::Complex<f32>>,
    spec_in: Vec<f32>,
    state: Vec<f32>,
    state_init: Vec<f32>,
}

impl DpdfNetDenoiser {
    pub fn load(model_path: &Path) -> Result<Self> {
        let env = ort_environment()?;
        let session = Session::builder(env)
            .map_err(|e| anyhow!("ort session builder failed: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("ort opt level failed: {e}"))?
            .with_intra_threads(1)
            .map_err(|e| anyhow!("ort intra threads failed: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| anyhow!("ort inter threads failed: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("failed to load ONNX model {}: {e}", model_path.display()))?;

        let meta = session.metadata()?;
        let model_sample_rate: u32 = meta
            .custom("sample_rate")
            .ok_or_else(|| anyhow!("missing sample_rate metadata"))?
            .parse()?;
        let n_fft: usize = meta
            .custom("n_fft")
            .ok_or_else(|| anyhow!("missing n_fft metadata"))?
            .parse()?;
        let hop_length: usize = meta
            .custom("hop_length")
            .ok_or_else(|| anyhow!("missing hop_length metadata"))?
            .parse()?;
        let state_size: usize = meta
            .custom("state_size")
            .ok_or_else(|| anyhow!("missing state_size metadata"))?
            .parse()?;
        let erb_init = parse_csv_f32(
            &meta
                .custom("erb_norm_init")
                .ok_or_else(|| anyhow!("missing erb_norm_init metadata"))?,
        )?;
        let spec_init = parse_csv_f32(
            &meta
                .custom("spec_norm_init")
                .ok_or_else(|| anyhow!("missing spec_norm_init metadata"))?,
        )?;
        drop(meta);

        let freq_bins = n_fft / 2 + 1;
        let mut state_init = vec![0.0f32; state_size];
        state_init[..erb_init.len()].copy_from_slice(&erb_init);
        state_init[erb_init.len()..erb_init.len() + spec_init.len()].copy_from_slice(&spec_init);

        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(n_fft);
        let c2r = planner.plan_fft_inverse(n_fft);

        let fft_scratch = r2c.make_scratch_vec();
        let ifft_scratch = c2r.make_scratch_vec();
        let complex_buf = r2c.make_output_vec();
        let time_buf = vec![0.0f32; n_fft];

        let mut denoiser = Self {
            session,
            model_sample_rate,
            n_fft,
            hop_length,
            freq_bins,
            window: make_vorbis_window(n_fft),
            r2c,
            c2r,
            prev_hop: vec![0.0f32; hop_length],
            ola_tail: vec![0.0f32; hop_length],
            time_buf,
            fft_scratch,
            ifft_scratch,
            complex_buf,
            spec_in: vec![0.0f32; freq_bins * 2],
            state: state_init.clone(),
            state_init,
        };

        // Warm up ONNX Runtime kernels once before live audio starts
        let zero_in = vec![0.0f32; hop_length];
        let mut zero_out = vec![0.0f32; hop_length];
        for _ in 0..5 {
            denoiser.process_hop(&zero_in, &mut zero_out)?;
        }
        denoiser.reset();
        Ok(denoiser)
    }

    pub fn reset(&mut self) {
        self.prev_hop.fill(0.0);
        self.ola_tail.fill(0.0);
        self.state.copy_from_slice(&self.state_init);
    }

    /// Process exactly `self.hop_length` (10 ms) mono samples at `self.model_sample_rate`.
    pub fn process_hop(&mut self, input: &[f32], output: &mut [f32]) -> Result<()> {
        debug_assert_eq!(input.len(), self.hop_length);
        debug_assert_eq!(output.len(), self.hop_length);

        let hop = self.hop_length;
        // 1. Assemble windowed frame: [prev_hop, input] * vorbis_window
        for i in 0..hop {
            self.time_buf[i] = self.prev_hop[i] * self.window[i];
            self.time_buf[hop + i] = input[i] * self.window[hop + i];
        }
        self.prev_hop.copy_from_slice(input);

        // 2. Forward real FFT -> interleaved [re, im] tensor [1, 1, freq_bins, 2]
        self.r2c
            .process_with_scratch(&mut self.time_buf, &mut self.complex_buf, &mut self.fft_scratch)
            .map_err(|e| anyhow!("rfft failed: {e}"))?;

        for (i, c) in self.complex_buf.iter().enumerate() {
            self.spec_in[i * 2] = c.re;
            self.spec_in[i * 2 + 1] = c.im;
        }

        // 3. Zero-copy ONNX Runtime inference
        let spec_shape = [1usize, 1, self.freq_bins, 2];
        let state_shape = [self.state.len()];
        let spec_tensor = TensorRef::from_array_view((spec_shape, self.spec_in.as_slice()))?;
        let state_tensor = TensorRef::from_array_view((state_shape, self.state.as_slice()))?;

        let outputs = self.session.run(ort::inputs![
            "spec" => spec_tensor,
            "state_in" => state_tensor,
        ])?;

        let (_, spec_e) = outputs["spec_e"].try_extract_tensor::<f32>()?;
        let (_, state_out) = outputs["state_out"].try_extract_tensor::<f32>()?;
        self.state.copy_from_slice(state_out);

        // 4. Inverse real FFT + Vorbis synthesis window + overlap-add
        for (i, c) in self.complex_buf.iter_mut().enumerate() {
            c.re = spec_e[i * 2];
            c.im = spec_e[i * 2 + 1];
        }
        // realfft requires DC and Nyquist imaginary parts to be strictly 0
        self.complex_buf[0].im = 0.0;
        self.complex_buf[self.freq_bins - 1].im = 0.0;

        self.c2r
            .process_with_scratch(&mut self.complex_buf, &mut self.time_buf, &mut self.ifft_scratch)
            .map_err(|e| anyhow!("irfft failed: {e}"))?;

        let inv_n = 1.0f32 / self.n_fft as f32;
        for i in 0..hop {
            output[i] = (self.ola_tail[i] + self.time_buf[i] * inv_n * self.window[i]).clamp(-1.0, 1.0);
            self.ola_tail[i] = self.time_buf[hop + i] * inv_n * self.window[hop + i];
        }

        Ok(())
    }
}

/// Lightweight 3x FIR anti-aliasing decimation / interpolation filter for 48 kHz <-> 16 kHz.
pub struct Resampler48to16 {
    taps: Vec<f32>,
    dec_hist: Vec<f32>,
    int_hist: Vec<f32>,
}

impl Resampler48to16 {
    pub fn new() -> Self {
        // 27-tap windowed-sinc lowpass at cutoff = 1/6 of 48 kHz (7.2 kHz passband)
        const N: usize = 27;
        let half = (N - 1) as f32 / 2.0;
        let fc = 0.155f32; // slightly below Nyquist/3 (0.1667)
        let mut taps = vec![0.0f32; N];
        let mut sum = 0.0f32;
        for i in 0..N {
            let x = i as f32 - half;
            let sinc = if x.abs() < 1e-6 {
                2.0 * fc
            } else {
                (2.0 * PI * fc * x).sin() / (PI * x)
            };
            // Hann window
            let w = 0.5 * (1.0 - (2.0 * PI * i as f32 / (N - 1) as f32).cos());
            taps[i] = sinc * w;
            sum += taps[i];
        }
        for t in &mut taps {
            *t /= sum;
        }
        Self {
            dec_hist: vec![0.0f32; N - 1],
            int_hist: vec![0.0f32; N - 1],
            taps,
        }
    }

    pub fn reset(&mut self) {
        self.dec_hist.fill(0.0);
        self.int_hist.fill(0.0);
    }

    /// 480 samples @ 48 kHz -> 160 samples @ 16 kHz
    pub fn downsample_3x(&mut self, in_48k: &[f32], out_16k: &mut [f32]) {
        let hist_len = self.dec_hist.len();
        let mut buf = Vec::with_capacity(hist_len + in_48k.len());
        buf.extend_from_slice(&self.dec_hist);
        buf.extend_from_slice(in_48k);
        for (k, out) in out_16k.iter_mut().enumerate() {
            let start = k * 3;
            let mut acc = 0.0f32;
            for (j, &t) in self.taps.iter().enumerate() {
                acc += buf[start + j] * t;
            }
            *out = acc;
        }
        self.dec_hist.copy_from_slice(&buf[buf.len() - hist_len..]);
    }

    /// 160 samples @ 16 kHz -> 480 samples @ 48 kHz
    pub fn upsample_3x(&mut self, in_16k: &[f32], out_48k: &mut [f32]) {
        let hist_len = self.int_hist.len();
        let mut buf = Vec::with_capacity(hist_len + in_16k.len() * 3);
        buf.extend_from_slice(&self.int_hist);
        for &s in in_16k {
            buf.push(s * 3.0);
            buf.push(0.0);
            buf.push(0.0);
        }
        for (k, out) in out_48k.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for (j, &t) in self.taps.iter().enumerate() {
                acc += buf[k + j] * t;
            }
            *out = acc.clamp(-1.0, 1.0);
        }
        self.int_hist.copy_from_slice(&buf[buf.len() - hist_len..]);
    }
}
