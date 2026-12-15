# live-crisp

Ultra-low-CPU, real-time Windows system tray microphone denoiser written in **Rust**, powered by [fast-dpdfnet](https://github.com/suyash-singh101/fast-dpdfnet) (optimized [Ceva-IP/DPDFNet](https://github.com/ceva-ip/DPDFNet)) and ONNX Runtime.

Removes background voices, fans, keyboards, and street noise live from your USB microphone (e.g. **Fantech Leviosa**) and routes crisp, clean audio to a virtual microphone (**VB-Cable**) with **0% GPU usage** and **< 1% CPU usage**.

## Features

- **Native Rust + WASAPI + Lock-Free Ring Buffers:** Zero Python runtime, zero GIL/GC audio crackles, ~20 MB RAM, single native `.exe` running silently in the Windows tray.
- **Zero-Copy ONNX Runtime Inference:** Pre-allocated SIMD FFT/IFFT (`realfft`) + zero-copy `ort` tensor views on the hot 10 ms audio frame path.
- **3 Quality / CPU Profiles (switchable live from tray):**
  | Profile | Sample Rate | Model Size | Speed (Ryzen 7 7800X3D, 1 thread) | Total CPU |
  | :--- | :---: | :---: | :---: | :---: |
  | **Balanced (Default)** | 48 kHz Full-Band | 4.1 MB (INT8) | **9.4× RT** (~1.07 ms / 10 ms frame) | **~0.7%** |
  | **Studio** | 48 kHz Full-Band | 9.9 MB (FP32) | **8.0× RT** (~1.25 ms / 10 ms frame) | **~0.8%** |
  | **Ultra-Light** | 16 kHz Wideband | 3.8 MB (INT8) | **13.3× RT** (~0.75 ms / 10 ms frame) | **~0.5%** |
- **Live Tray Controls:**
  - Instant **Denoise On / Bypass** toggle (amber icon in bypass, mint green when active)
  - Live **Input Microphone** & **Output Virtual Cable** device pickers
  - **Denoise Strength (Mix):** 100%, 85% (Natural), or 70% (Light)
  - **Start with Windows** toggle (Registry `HKCU\...\Run`)
  - Live per-frame inference ms & CPU% readout

## Quick Setup (Windows)

1. **Install [VB-Cable](https://vb-audio.com/Cable/)** (run `VBCABLE_Setup_x64.exe` as Administrator).
2. **Prepare optimized ONNX models:**
   ```powershell
   pip install onnx "git+https://github.com/suyash-singh101/fast-dpdfnet.git"
   python scripts/prepare-models.py
   ```
3. **Build & Run:**
   ```powershell
   cargo build --release
   .\target\release\live-crisp.exe
   ```
   *(Make sure `onnxruntime.dll` is next to `live-crisp.exe`, in `ORT_DYLIB_PATH`, or installed via `pip install onnxruntime`.)*
4. **Select the Virtual Mic:** In Discord, OBS, Zoom, or Windows Sound Settings, choose **`CABLE Output (VB-Audio Virtual Cable)`** as your microphone.

## License

Apache License 2.0. Pretrained DPDFNet models are by Ceva, Inc. ([ceva-ip/DPDFNet](https://github.com/ceva-ip/DPDFNet)); ONNX graph optimizations are by [fast-dpdfnet](https://github.com/suyash-singh101/fast-dpdfnet).
