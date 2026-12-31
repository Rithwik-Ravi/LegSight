"""Pre/post-processing and model loading. PyTorch is never imported here.

A model is a pair of files: `name.engine` (Jetson) or `name.onnx` (PC tests), plus `name.json`
holding the input size and, for the baseline, a table from its own classes to our 12.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from .classes import NAMES


def letterbox(rgb, size):
    """Resize with grey bars to `size` (h, w), the same way Ultralytics does.

    Returns (float32 1x3xHxW array in 0-1, content box (top, left, height, width)).
    """
    H, W = size
    h, w = rgb.shape[:2]
    r = min(H / h, W / w)
    nw, nh = round(w * r), round(h * r)
    if (w, h) != (nw, nh):
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dh, dw = (H - nh) / 2, (W - nw) / 2
    top, left = round(dh - 0.1), round(dw - 0.1)
    canvas = np.full((H, W, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = rgb
    x = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x), (top, left, nh, nw)


def engine_payload(raw: bytes):
    """Remove the metadata header that Ultralytics puts in front of its .engine files."""
    n = int.from_bytes(raw[:4], "little", signed=True)
    if 0 < n < 1_000_000 and raw[4:5] == b"{":
        try:
            json.loads(raw[4:4 + n].decode())
            return raw[4 + n:]
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass
    return raw


class SegModel:
    def __init__(self, path):
        path = Path(path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"model not found: {path}")
        meta = json.loads(path.with_suffix(".json").read_text())
        self.size = tuple(meta["imgsz"])
        self.lut = None if meta.get("lut") is None else np.asarray(meta["lut"], np.uint8)
        if self.lut is None and meta["names"] != NAMES:
            raise ValueError("model classes do not match core/classes.py")
        self.lut256 = None
        if self.lut is not None:
            self.lut256 = np.full(256, NAMES.index("obstacle"), np.uint8)
            self.lut256[: len(self.lut)] = self.lut
        if path.suffix == ".onnx":
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1  # test path only: do not starve the other nodes
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self._s = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            name = self._s.get_inputs()[0].name
            self._run = lambda x: self._s.run(None, {name: x})[0]
        elif path.suffix == ".engine":
            from polygraphy.backend.trt import TrtRunner, engine_from_bytes
            self._s = TrtRunner(engine_from_bytes(engine_payload(path.read_bytes())))
            self._s.activate()
            name = list(self._s.get_input_metadata().keys())[0]
            self._run = lambda x: list(self._s.infer({name: x}).values())[0]
        else:
            raise ValueError("model must be .engine or .onnx")
        out = self.raw(np.zeros((1, 3, *self.size), np.float32))  # warm-up, and an early format check
        if out.shape != self.size:
            raise ValueError(f"expected a class map {self.size}, got {out.shape}")

    def raw(self, x):
        out = np.asarray(self._run(x))
        return out[0].astype(np.uint8, copy=False)

    def __call__(self, rgb):
        """RGB image -> uint8 class map without the grey bars. It may be smaller than the image."""
        x, (top, left, h, w) = letterbox(rgb, self.size)
        m = self.raw(x)[top:top + h, left:left + w]
        return self.lut256[m] if self.lut256 is not None else m

    def close(self):
        if hasattr(self._s, "deactivate"):
            self._s.deactivate()
