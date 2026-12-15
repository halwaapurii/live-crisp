"""Download and optimize DPDFNet ONNX models into ~/.cache/live-crisp/models using fast-dpdfnet."""

from pathlib import Path
from fast_dpdfnet.graph_opt import optimize_t1_onnx
from fast_dpdfnet.hub import resolve_upstream_onnx


def main() -> None:
    out_dir = Path.home() / ".cache" / "live-crisp" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        ("dpdfnet8_48khz_hr", True, "dpdfnet8_48khz_hr_t1_qint8.onnx"),
        ("dpdfnet2_48khz_hr", True, "dpdfnet2_48khz_hr_t1_qint8.onnx"),
        ("dpdfnet2_48khz_hr", False, "dpdfnet2_48khz_hr_t1_fp32.onnx"),
        ("dpdfnet2", True, "dpdfnet2_t1_qint8.onnx"),
    ]

    for model_name, quantize, filename in targets:
        dst = out_dir / filename
        if dst.is_file():
            print(f"[skip] {dst} already exists ({dst.stat().st_size / 1048576:.2f} MB)")
            continue
        src = resolve_upstream_onnx(model_name)
        print(f"[opt ] {model_name} -> {dst.name} (qint8={quantize})...")
        optimize_t1_onnx(src, dst, quantize_qint8=quantize)
        print(f"[done] {dst} ({dst.stat().st_size / 1048576:.2f} MB)")


if __name__ == "__main__":
    main()
