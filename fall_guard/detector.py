"""YOLOv8n-pose detector backends: KL730 NPU (kneron_nef) and CPU (cut_onnx).

Both backends execute the exact same preprocessing (letterbox RGB/255) and CPU
post-processing (fall_guard/pose_post.py), so fall-detection algorithms developed
and verified with `cut_onnx` on PC behave identically on KNEO Pi's KL730 NPU.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import DetectorConfig
from .pose_post import PoseDetection, postprocess_pose, preprocess_bgr

log = logging.getLogger(__name__)


class PoseBackend(Protocol):
    name: str

    def run(self, nchw: np.ndarray) -> list[np.ndarray]: ...
    def close(self) -> None: ...


def nef_toolchain_version(path: str | Path) -> tuple[int, int] | None:
    m = re.search(rb"kneron/toolchain:v(\d+)\.(\d+)", Path(path).read_bytes())
    return (int(m.group(1)), int(m.group(2))) if m else None


class _NpuInputConverter:
    """Vectorized ONNX NCHW float32 -> KL730 NPU quantized byte layout converter."""

    def __init__(self, kp, tensor_descriptor):
        L = kp.ModelTensorDataLayout
        layout = tensor_descriptor.data_layout
        if layout in (
            L.KP_MODEL_TENSOR_DATA_LAYOUT_4W4C8B,
            L.KP_MODEL_TENSOR_DATA_LAYOUT_1W16C8B,
            L.KP_MODEL_TENSOR_DATA_LAYOUT_16W1C8B,
            L.KP_MODEL_TENSOR_DATA_LAYOUT_RAW_8B,
        ):
            self.dtype, self.mask16 = np.int8, False
        elif layout in (L.KP_MODEL_TENSOR_DATA_LAYOUT_8W1C16B, L.KP_MODEL_TENSOR_DATA_LAYOUT_RAW_16B):
            self.dtype, self.mask16 = np.int16, True
        else:
            raise NotImplementedError(f"Unsupported KL730 input layout: {layout}")

        info = tensor_descriptor.tensor_shape_info
        shape = np.array(info.v2.shape, dtype=np.int64)
        stride_onnx = np.array(info.v2.stride_onnx, dtype=np.int64)
        stride_npu = np.array(info.v2.stride_npu, dtype=np.int64)
        idx = np.indices(tuple(shape)).reshape(len(shape), -1).T
        self.onnx_off = idx @ stride_onnx
        self.npu_off = idx @ stride_npu
        self.npu_len = int(max(shape * stride_npu))
        self.shape = tuple(int(s) for s in shape)

        q = tensor_descriptor.quantization_parameters.v1
        radix = np.array([d.radix for d in q.quantized_fixed_point_descriptor_list], dtype=np.float64)
        scale = np.array([d.scale.value for d in q.quantized_fixed_point_descriptor_list], dtype=np.float64)
        factor = np.power(2.0, radix) * scale
        if factor.size > 1:
            axes = tuple(d for d in range(len(shape)) if d != q.quantized_axis)
            factor = np.broadcast_to(np.expand_dims(factor, axis=axes), self.shape)
        self.factor = factor
        iinfo = np.iinfo(self.dtype)
        self.lo, self.hi = iinfo.min, iinfo.max

    def __call__(self, x: np.ndarray) -> bytes:
        q = np.clip(np.round(x.reshape(self.shape) * self.factor), self.lo, self.hi).astype(self.dtype)
        if self.mask16:
            q = (q.view(np.uint16) & 0xFFFE).view(np.int16)
        buf = np.zeros(self.npu_len, dtype=self.dtype)
        buf[self.npu_off] = q.ravel()[self.onnx_off]
        return buf.tobytes()


class KneronNpuBackend:
    """Kneron KL730 NPU backend via Kneron PLUS (`kp`, preinstalled on KNEO Pi)."""

    name = "kneron_nef"

    def __init__(self, nef_path: str, firmware_path: str, model_id: int = 32769, usb_port_id: int | None = None):
        import kp

        self.kp = kp
        self.model_id = model_id
        for p in (nef_path, firmware_path):
            if not Path(p).is_file():
                raise FileNotFoundError(f"Required KL730 file not found: {p}")
        if usb_port_id is None:
            devices = kp.core.scan_devices()
            kl730 = [d for d in devices.device_descriptor_list if d.product_id == kp.ProductId.KP_DEVICE_KL730.value]
            if not kl730:
                raise RuntimeError("No KL730 device found (kp.core.scan_devices)")
            usb_port_id = kl730[0].usb_port_id

        self.dg = kp.core.connect_devices(usb_port_ids=[usb_port_id])
        kp.core.set_timeout(device_group=self.dg, milliseconds=5000)
        kp.core.load_firmware_from_file(device_group=self.dg, scpu_fw_path=firmware_path, ncpu_fw_path="")
        nef = kp.core.load_model_from_file(device_group=self.dg, file_path=nef_path)
        models = {m.id: m for m in nef.models}
        if model_id not in models:
            raise KeyError(f"Model id {model_id} not in NEF (available: {sorted(models)})")
        self.converter = _NpuInputConverter(kp, models[model_id].input_nodes[0])
        tc = nef_toolchain_version(nef_path)
        log.info("KL730 ready on USB port %s; model_id=%d (toolchain %s)",
                 usb_port_id, model_id, f"v{tc[0]}.{tc[1]}" if tc else "?")

    def run(self, nchw: np.ndarray) -> list[np.ndarray]:
        kp = self.kp
        desc = kp.GenericDataInferenceDescriptor(
            model_id=self.model_id,
            inference_number=0,
            input_node_data_list=[kp.GenericInputNodeData(buffer=self.converter(nchw))],
        )
        kp.inference.generic_data_inference_send(device_group=self.dg, generic_inference_input_descriptor=desc)
        raw = kp.inference.generic_data_inference_receive(device_group=self.dg)
        return [
            kp.inference.generic_inference_retrieve_float_node(
                node_idx=i,
                generic_raw_result=raw,
                channels_ordering=kp.ChannelOrdering.KP_CHANNEL_ORDERING_DEFAULT,
            ).ndarray
            for i in range(raw.header.num_output_node)
        ]

    def close(self) -> None:
        try:
            self.kp.core.disconnect_devices(device_group=self.dg)
        except Exception:  # noqa: BLE001
            pass


class CutOnnxBackend:
    """CPU backend running the cut 9-head YOLOv8n-pose ONNX (onnxruntime preferred, OpenCV DNN fallback)."""

    name = "cut_onnx"

    def __init__(self, onnx_path: str):
        if not Path(onnx_path).is_file():
            raise FileNotFoundError(f"Cut ONNX file not found: {onnx_path}")
        self._ort_sess = None
        self._ort_input = ""
        self._cv_net = None
        try:
            import onnxruntime as ort

            self._ort_sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            self._ort_input = self._ort_sess.get_inputs()[0].name
            self.name = "cut_onnx(ort)"
            log.info("Loaded cut ONNX via onnxruntime: %s", onnx_path)
        except ImportError:
            import cv2

            self._cv_net = cv2.dnn.readNetFromONNX(onnx_path)
            self.name = "cut_onnx(cv2)"
            log.info("Loaded cut ONNX via OpenCV DNN: %s", onnx_path)

    def run(self, nchw: np.ndarray) -> list[np.ndarray]:
        x = nchw.astype(np.float32)
        if self._ort_sess is not None:
            return list(self._ort_sess.run(None, {self._ort_input: x}))
        assert self._cv_net is not None
        self._cv_net.setInput(x)
        return list(self._cv_net.forward(self._cv_net.getUnconnectedOutLayersNames()))

    def close(self) -> None:
        pass


class PoseDetector:
    """High-level pose detector combining preprocessing, backend inference, and CPU pose decoding."""

    def __init__(self, cfg: DetectorConfig, backend: PoseBackend | None = None):
        self.cfg = cfg
        if backend is not None:
            self.backend = backend
        elif cfg.type == "kneron_nef":
            self.backend = KneronNpuBackend(cfg.nef_path, cfg.firmware_path, model_id=cfg.pose_model_id)
        elif cfg.type == "cut_onnx":
            self.backend = CutOnnxBackend(cfg.onnx_path)
        else:
            raise ValueError(f"Unsupported detector.type: {cfg.type!r} (expected 'kneron_nef' or 'cut_onnx')")
        self.last_infer_ms: float = 0.0

    @property
    def backend_name(self) -> str:
        return self.backend.name

    def detect(self, frame_bgr: np.ndarray) -> list[PoseDetection]:
        t0 = time.perf_counter()
        nchw, scale, pad_left, pad_top = preprocess_bgr(frame_bgr, size=self.cfg.input_size)
        raw_outputs = self.backend.run(nchw)
        detections = postprocess_pose(
            raw_outputs,
            orig_shape=frame_bgr.shape[:2],
            scale=scale,
            pad_left=pad_left,
            pad_top=pad_top,
            input_size=self.cfg.input_size,
            conf_threshold=self.cfg.conf_threshold,
            nms_threshold=self.cfg.nms_threshold,
        )
        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        return detections

    def close(self) -> None:
        self.backend.close()
