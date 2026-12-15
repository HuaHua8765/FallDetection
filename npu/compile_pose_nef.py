"""Quantize and compile the cut YOLOv8n-pose ONNX into a KL730 NEF.

Runs INSIDE the Kneron toolchain Docker image (kneron/toolchain:v0.25.0, matching
the KNEO Pi KL730 firmware 2.0.0):

    docker run --rm -v "${PWD}:/data" -w /data kneron/toolchain:v0.25.0 bash -c \
        'export PATH=/workspace/miniconda/envs/onnx1.13/bin:$PATH; python npu/compile_pose_nef.py'

Inputs:
    npu/yolov8n_pose_<size>_cut.onnx
    calib/*.jpg                      (>= 10 representative images; git-ignored)
Output:
    npu/build/nef/pose_730.nef       (and optionally copied to models/pose_730.nef)
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys

import numpy as np
import onnx
from PIL import Image

import ktc

PLATFORM = "730"
POSE_MODEL_ID = 32769


def letterbox_pil(img: Image.Image, size: int = 320) -> tuple[np.ndarray, float, int, int]:
    """MUST match fall_guard/pose_post.py letterbox()."""
    w, h = img.size
    r = min(size / w, size / h)
    nw, nh = round(w * r), round(h * r)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (left, top))
    return np.asarray(canvas), r, left, top


def pose_input(path: str, size: int = 320) -> np.ndarray:
    rgb, *_ = letterbox_pil(Image.open(path).convert("RGB"), size=size)
    return (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


def optimize_onnx(src: str, dst: str) -> tuple[str, str]:
    m = onnx.load(src)
    if m.opset_import[0].version < 11:
        from onnx import version_converter
        m = version_converter.convert_version(m, 11)
    m = ktc.onnx_optimizer.onnx2onnx_flow(m, eliminate_tail=False)
    onnx.save(m, dst)
    return dst, m.graph.input[0].name


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile cut YOLOv8n-pose ONNX to KL730 NEF")
    ap.add_argument("--work", default=os.getcwd())
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--onnx", default="", help="Path to cut ONNX (default: npu/yolov8n_pose_<imgsz>_cut.onnx)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-calib", type=int, default=100)
    ap.add_argument("--model-id", type=int, default=POSE_MODEL_ID)
    ap.add_argument("--evaluate-only", action="store_true", help="Only optimize ONNX and run KL730 km.evaluate()")
    args = ap.parse_args()

    work = os.path.abspath(args.work)
    sys.path.insert(0, work)

    cut_onnx = args.onnx or os.path.join(work, "npu", f"yolov8n_pose_{args.imgsz}_cut.onnx")
    if not os.path.isfile(cut_onnx):
        sys.exit(f"Cut ONNX not found: {cut_onnx}. Run npu/cut_yolov8_pose.py first.")

    build_root = os.path.join(work, "npu", "build")
    out_dir = os.path.join(build_root, "out")
    bie_dir = os.path.join(build_root, "bie")
    nef_dir = os.path.join(build_root, "nef")
    for d in (out_dir, bie_dir, nef_dir):
        os.makedirs(d, exist_ok=True)

    opt_path, in_name = optimize_onnx(cut_onnx, os.path.join(out_dir, "pose_opt.onnx"))
    print(f"[optimize] input={in_name!r} -> {opt_path}")

    km = ktc.ModelConfig(args.model_id, "0001", PLATFORM, onnx_path=opt_path)
    rep = str(km.evaluate())
    print("[evaluate] " + " | ".join(
        line.strip() for line in rep.splitlines()
        if any(k in line.lower() for k in ("fps", "cpu_node", "success", "error", "warning", "npu"))
    ))
    if args.evaluate_only:
        print("\n[evaluate] Full report:\n" + rep)
        return

    calib = sorted(glob.glob(os.path.join(work, "calib", "*.jpg")))[: args.max_calib]
    if len(calib) < 10:
        sys.exit(f"Need at least 10 calibration images in {work}/calib (found {len(calib)}).")
    print(f"[calib] {len(calib)} images, input size {args.imgsz}x{args.imgsz}")

    print("[analysis] INT8 quantization...")
    calib_tensors = [pose_input(p, size=args.imgsz) for p in calib]
    bie_path = km.analysis({in_name: calib_tensors}, output_dir=os.path.join(out_dir, "pose"), threads=args.threads)
    bie_saved = shutil.copy(bie_path, os.path.join(bie_dir, "pose.bie"))

    print("[compile] Compiling KL730 NEF...")
    nef = ktc.compile([km])
    dst_nef = os.path.join(nef_dir, "pose_730.nef")
    shutil.copy(nef, dst_nef)
    models_dir = os.path.join(work, "models")
    os.makedirs(models_dir, exist_ok=True)
    shutil.copy(dst_nef, os.path.join(models_dir, "pose_730.nef"))
    print(f"[compile] NEF: {dst_nef} ({os.path.getsize(dst_nef) / 1e6:.2f} MB)")

    # Verify float vs quantized outputs in an isolated /tmp directory
    sim_dir = "/tmp/nefcheck_pose"
    os.makedirs(sim_dir, exist_ok=True)
    sim_nef = os.path.join(sim_dir, "pose_730.nef")
    shutil.copy(dst_nef, sim_nef)
    check_quantization(cut_onnx, sim_nef, bie_saved, calib[0::max(1, len(calib) // 5)][:5],
                       in_name, args.imgsz, args.model_id)


def check_quantization(
    cut_onnx: str,
    nef_path: str,
    bie_path: str,
    images: list[str],
    in_name: str,
    imgsz: int,
    model_id: int,
) -> None:
    from fall_guard.pose_post import decode_pose_heads, order_pose_heads

    mode = {"kind": "nef"}

    def run_npu(x: np.ndarray):
        if mode["kind"] == "nef":
            try:
                return ktc.kneron_inference(
                    [x], nef_file=nef_path, model_id=model_id, platform=int(PLATFORM), input_names=[in_name]
                )
            except Exception as e:  # noqa: BLE001
                print(f"  (NEF simulator failed: {e}; falling back to BIE fixed-point simulator)")
                mode["kind"] = "bie"
        return ktc.kneron_inference(
            [x], bie_file=bie_path, platform=int(PLATFORM), input_names=[in_name]
        )

    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(cut_onnx)
        ort_in = sess.get_inputs()[0].name

        def run_float(x: np.ndarray):
            return sess.run(None, {ort_in: x.astype(np.float32)})
    except ImportError:
        def run_float(x: np.ndarray):
            return ktc.kneron_inference([x], onnx_file=cut_onnx, input_names=[in_name])

    print("\n[check] float ONNX vs quantized KL730 (person max score & top-1 keypoint MAE in model px)")
    for idx, p in enumerate(images):
        x = pose_input(p, size=imgsz)
        yf = run_float(x)
        yn = run_npu(x)
        if idx == 0:
            print(f"  [{mode['kind']}] NPU output shapes:", [np.asarray(o).shape for o in yn])
        bf, sf, kf = decode_pose_heads(order_pose_heads(yf, imgsz), conf_threshold=0.35)
        bn, sn, kn = decode_pose_heads(order_pose_heads(yn, imgsz), conf_threshold=0.35)
        max_f = float(sf.max()) if sf.size else 0.0
        max_n = float(sn.max()) if sn.size else 0.0
        kpt_msg = "n/a"
        if sf.size and sn.size:
            top_f = kf[int(sf.argmax())]
            top_n = kn[int(sn.argmax())]
            vis = (top_f[:, 2] >= 0.35) & (top_n[:, 2] >= 0.35)
            if vis.any():
                mae = float(np.linalg.norm(top_f[vis, :2] - top_n[vis, :2], axis=1).mean())
                kpt_msg = f"{mae:.2f}px ({int(vis.sum())}/17 pts)"
        print(f"  {os.path.basename(p):28s} score float={max_f:.2f} npu={max_n:.2f} | kpt MAE={kpt_msg}")


if __name__ == "__main__":
    main()
