"""Cut a YOLOv8n-pose ONNX before its post-processing so it compiles cleanly for Kneron KL730 NPU.

The KL730 NPU handles convolutions efficiently, whereas DFL Softmax, Sigmoid,
anchor grid addition, and large Concat/Reshape decoding hurt INT8 accuracy or fail
compilation. We keep everything up to the 9 final head convolutions across strides
(8, 16, 32) and run decoding + NMS on the ARM CPU (fall_guard/pose_post.py):

    stride 8, 16, 32:
      box_s  (1, 64, H, W)  raw DFL logits (4 sides x 16 bins)
      cls_s  (1,  1, H, W)  raw person logit (before sigmoid)
      kpt_s  (1, 51, H, W)  raw 17 keypoints x (dx, dy, vis_logit)

Usage (on PC):
    python npu/cut_yolov8_pose.py models/yolov8n_pose_320.onnx npu/yolov8n_pose_320_cut.onnx
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import onnx
from onnx import shape_inference, utils as onnx_utils


def _tensor_shape_map(model: onnx.ModelProto) -> dict[str, tuple[int, ...]]:
    inferred = shape_inference.infer_shapes(model)
    shapes: dict[str, tuple[int, ...]] = {}
    for vi in list(inferred.graph.value_info) + list(inferred.graph.output) + list(inferred.graph.input):
        if not vi.type.HasField("tensor_type"):
            continue
        dims = tuple(
            d.dim_value if d.HasField("dim_value") else -1
            for d in vi.type.tensor_type.shape.dim
        )
        shapes[vi.name] = dims
    return shapes


def find_pose_head_outputs(model: onnx.ModelProto) -> tuple[str, list[str]]:
    """Locate the input name and the 9 Conv output tensors (cv2, cv3, cv4 across 3 scales).

    Tries standard Ultralytics naming first, then falls back to pattern matching by
    (branch, scale) + inferred output channel counts (64, 1, 51).
    """
    input_name = model.graph.input[0].name
    conv_outputs = [n.output[0] for n in model.graph.node if n.op_type == "Conv" and n.output]
    conv_set = set(conv_outputs)

    # 1) Standard Ultralytics Pose head names (/model.22/cv2.i/cv2.i.2/Conv_output_0, etc.)
    # Note: in some Ultralytics versions cv4 has 3 layers (cv4.i.2) and in others cv4.i.2 is the final Conv.
    shapes = _tensor_shape_map(model)
    expected_channels = {"cv2": 64, "cv3": 1, "cv4": 51}

    selected: list[str] = []
    for scale_idx in range(3):
        for branch in ("cv2", "cv3", "cv4"):
            want_c = expected_channels[branch]
            # Find the last Conv in this branch & scale whose output channel matches want_c
            pattern = re.compile(rf"/{branch}\.{scale_idx}/.*Conv_output_0$")
            matches = [name for name in conv_outputs if pattern.search(name)]
            if not matches:
                # Fallback if node names differ slightly (e.g. without leading slash)
                alt = re.compile(rf"{branch}[./_]{scale_idx}.*Conv")
                matches = [name for name in conv_outputs if alt.search(name)]
            # Prefer matches whose inferred shape is (1, want_c, H, W)
            typed_matches = [
                m for m in matches
                if len(shapes.get(m, ())) == 4 and shapes[m][1] == want_c
            ]
            chosen = typed_matches[-1] if typed_matches else (matches[-1] if matches else None)
            if chosen is None or chosen not in conv_set:
                raise RuntimeError(
                    f"Could not find final Conv output for {branch}.{scale_idx} (expected C={want_c}).\n"
                    f"Candidate Conv outputs near end of graph:\n  "
                    + "\n  ".join(f"{o} {shapes.get(o, ())}" for o in conv_outputs[-20:])
                )
            selected.append(chosen)
    return input_name, selected


def cut_model(src: str | Path, dst: str | Path) -> list[tuple[str, tuple[int, ...]]]:
    src_path, dst_path = Path(src), Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    model = onnx.load(str(src_path))
    input_name, head_outs = find_pose_head_outputs(model)
    print(f"[cut] Input tensor : {input_name}")
    print(f"[cut] Selected 9 head outputs:")
    for o in head_outs:
        print(f"      - {o}")

    onnx_utils.extract_model(str(src_path), str(dst_path), [input_name], head_outs)
    cut = onnx.load(str(dst_path))
    onnx.checker.check_model(cut)

    inferred = shape_inference.infer_shapes(cut)
    out_summary: list[tuple[str, tuple[int, ...]]] = []
    for out in inferred.graph.output:
        dims = tuple(
            d.dim_value if d.HasField("dim_value") else -1
            for d in out.type.tensor_type.shape.dim
        )
        out_summary.append((out.name, dims))

    ops = sorted({n.op_type for n in cut.graph.node})
    print(f"[cut] Saved cut ONNX: {dst_path} ({dst_path.stat().st_size / 1e6:.2f} MB)")
    print(f"[cut] Ops ({len(ops)}): {ops}")
    print("[cut] Output shapes:")
    for name, dims in out_summary:
        print(f"      {name:45s} {dims}")
    return out_summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Cut YOLOv8n-pose ONNX before post-processing for KL730 NPU")
    ap.add_argument("src", help="Source full YOLOv8n-pose ONNX path")
    ap.add_argument("dst", help="Destination cut ONNX path")
    args = ap.parse_args()
    try:
        cut_model(args.src, args.dst)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"[cut] ERROR: {e}")


if __name__ == "__main__":
    main()
