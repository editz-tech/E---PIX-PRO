"""Offline Real-ESRGAN x4 super-resolution for E-PIX PRO."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


class RealESRGANUpscaler:
    """Tiled ONNX Runtime wrapper for the BSD-3-Clause Real-ESRGAN x4plus model."""

    SCALE = 4
    TILE_SIZE = 192
    OVERLAP = 16

    def __init__(self, model_path: str | Path):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Real-ESRGAN model not found: {model_path}. Reinstall E-PIX PRO."
            )
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = max(1, min(4, __import__("os").cpu_count() or 2))
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if not inputs or not outputs:
            raise RuntimeError("The Real-ESRGAN ONNX model has no input or output.")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name

    @staticmethod
    def _starts(length: int, tile_size: int, overlap: int) -> list[int]:
        if length <= tile_size:
            return [0]
        # Fixed stride preserves the intended overlap; the final tile may be
        # shorter instead of being shifted backwards and heavily overlapping.
        step = tile_size - overlap
        return list(range(0, length, step))

    @staticmethod
    def _axis_weight(length: int, feather: int, fade_start: bool, fade_end: bool) -> np.ndarray:
        weight = np.ones(length, dtype=np.float32)
        feather = min(feather, length // 2)
        if feather <= 0:
            return weight
        if fade_start:
            weight[:feather] = np.linspace(0.0, 1.0, feather, endpoint=False, dtype=np.float32)
        if fade_end:
            weight[-feather:] = np.minimum(
                weight[-feather:],
                np.linspace(1.0, 0.0, feather, endpoint=False, dtype=np.float32),
            )
        return weight

    def upscale(self, image: Image.Image, progress_callback=None) -> Image.Image:
        """Enhance an RGB photo in overlapping tiles and report live tile progress."""
        source = np.asarray(image.convert("RGB"), dtype=np.uint8)
        height, width = source.shape[:2]
        scale = self.SCALE
        tile_size = self.TILE_SIZE
        overlap = self.OVERLAP
        feather = overlap * scale

        out_h, out_w = height * scale, width * scale
        accumulated = np.zeros((out_h, out_w, 3), dtype=np.float32)
        weights = np.zeros((out_h, out_w), dtype=np.float32)

        y_starts = self._starts(height, tile_size, overlap)
        x_starts = self._starts(width, tile_size, overlap)
        total_tiles = len(y_starts) * len(x_starts)
        completed_tiles = 0
        for y0 in y_starts:
            y1 = min(height, y0 + tile_size)
            for x0 in x_starts:
                x1 = min(width, x0 + tile_size)
                tile = source[y0:y1, x0:x1]
                tensor = np.ascontiguousarray(
                    tile.astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0
                )
                prediction = self.session.run(
                    [self.output_name], {self.input_name: tensor}
                )[0]
                if prediction.ndim != 4 or prediction.shape[0] != 1 or prediction.shape[1] != 3:
                    raise RuntimeError("Real-ESRGAN returned an unexpected tensor shape.")
                predicted = np.clip(prediction[0].transpose(1, 2, 0), 0.0, 1.0)
                expected = ((y1 - y0) * scale, (x1 - x0) * scale)
                if predicted.shape[:2] != expected:
                    raise RuntimeError(
                        f"Real-ESRGAN output size mismatch: expected {expected}, got {predicted.shape[:2]}."
                    )

                wy = self._axis_weight(
                    predicted.shape[0], feather, y0 > 0, y1 < height
                )
                wx = self._axis_weight(
                    predicted.shape[1], feather, x0 > 0, x1 < width
                )
                blend = wy[:, None] * wx[None, :]
                oy0, ox0 = y0 * scale, x0 * scale
                oy1, ox1 = y1 * scale, x1 * scale
                accumulated[oy0:oy1, ox0:ox1] += predicted * blend[:, :, None]
                weights[oy0:oy1, ox0:ox1] += blend
                completed_tiles += 1
                if progress_callback is not None:
                    progress_callback(completed_tiles, total_tiles)

        if np.any(weights <= 0):
            raise RuntimeError("Real-ESRGAN tiling left unprocessed image pixels.")
        result = np.rint(np.clip(
            accumulated / weights[:, :, None] * 255.0, 0, 255
        )).astype(np.uint8)
        return Image.fromarray(result, mode="RGB")
