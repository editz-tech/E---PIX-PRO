from __future__ import annotations
import os, sys, traceback, time, base64, json
from io import BytesIO
from pathlib import Path
import cv2
from portrait_alignment import straighten_portrait
from shadow_matte import build_subject_alpha
from online_hd_upscale import upscale_online
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, ImageFilter, ImageChops, ImageEnhance
from PySide6.QtCore import QObject, Signal, QThread, QTimer, Qt, QUrl, QSettings, QPoint
from PySide6.QtGui import QPixmap, QDesktopServices, QIcon
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, QLabel, QFileDialog, QLineEdit, QProgressBar, QCheckBox, QTextEdit, QGroupBox, QMessageBox, QFrame, QSizePolicy, QDialog, QSlider, QScrollArea, QToolButton, QMenu, QInputDialog)

APP_NAME = "E-PIX PRO"
RATIO = 35 / 45
# Match the supplied demo image's pixel dimensions and preserve 35 × 45 mm print sizing.
OUTPUT_SIZE = (1103, 1426)
DPI = (800, 805)

def resource_path(name):
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)) / name

class U2NetSession:
    """Direct full U2Net inference without rembg, pymatting or numba."""
    def __init__(self, model_path):
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Avoid CPU oversubscription on common Windows desktops while keeping
        # ONNX inference parallel. One inter-op worker is enough for this graph.
        options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def remove_background(self, image):
        rgb = image.convert("RGB")
        resized = rgb.resize((320, 320), Image.Resampling.BILINEAR)
        pixels = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = ((pixels - mean) / std).transpose(2, 0, 1)[None, ...].astype(np.float32)
        prediction = self.session.run(None, {self.input_name: tensor})[0][0, 0]
        low, high = float(prediction.min()), float(prediction.max())
        if high - low < 1e-8:
            raise RuntimeError("AI model returned an invalid foreground mask.")
        mask_image = build_subject_alpha(prediction, rgb)

        # Preserve transparent pixels introduced by expand=True rotation.
        # The RGB inference input cannot represent transparency, so explicitly
        # intersect the AI mask with the rotated source-image validity alpha.
        source_alpha = image.convert("RGBA").getchannel("A")
        mask_image = ImageChops.multiply(mask_image, source_alpha)

        rgba = rgb.convert("RGBA")
        rgba.putalpha(mask_image)
        return rgba


def output_path_for(source, output_dir):
    # Keep the exact original filename. Never silently append suffixes or overwrite.
    target = output_dir / source.name
    if target.resolve() == source.resolve():
        raise FileExistsError("Output folder is the same as the source location; choose a separate output folder.")
    if target.exists():
        raise FileExistsError(f"An output file named '{source.name}' already exists. Move it or choose another output folder.")
    return target

class FaceAnalyzer:
    """Face framing plus shoulder-line detection for level ID portraits."""
    def __init__(self):
        import mediapipe as mp
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.60
        )
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=True, model_complexity=1,
            enable_segmentation=False, min_detection_confidence=0.55
        )

    def analyze_face(self, image):
        """Run only FaceMesh when face landmarks are needed."""
        rgb = np.asarray(image.convert("RGB"))
        height, width = rgb.shape[:2]
        face_box, face_roll = None, 0.0
        face_result = self._mesh.process(rgb)
        if face_result.multi_face_landmarks:
            points = face_result.multi_face_landmarks[0].landmark
            xs = np.array([p.x * width for p in points], dtype=np.float32)
            ys = np.array([p.y * height for p in points], dtype=np.float32)
            x0, x1 = int(max(0, np.floor(xs.min()))), int(min(width, np.ceil(xs.max())))
            y0, y1 = int(max(0, np.floor(ys.min()))), int(min(height, np.ceil(ys.max())))
            # Estimate head roll from both eye centres, not just the outer corners.
            right_eye = ((points[33].x + points[133].x) / 2.0,
                         (points[33].y + points[133].y) / 2.0)
            left_eye = ((points[362].x + points[263].x) / 2.0,
                        (points[362].y + points[263].y) / 2.0)
            dx = (left_eye[0] - right_eye[0]) * width
            dy = (left_eye[1] - right_eye[1]) * height
            face_roll = float(np.degrees(np.arctan2(dy, dx)))
            if x1 > x0 and y1 > y0:
                face_box = (x0, y0, x1 - x0, y1 - y0)
        return face_box, face_roll

    def analyze_pose(self, image):
        """Run only Pose when shoulder landmarks are needed."""
        rgb = np.asarray(image.convert("RGB"))
        height, width = rgb.shape[:2]
        shoulder_roll = None
        pose_result = self._pose.process(rgb)
        if pose_result.pose_landmarks:
            lm = pose_result.pose_landmarks.landmark
            left_shoulder, right_shoulder = lm[11], lm[12]
            if min(left_shoulder.visibility, right_shoulder.visibility) >= 0.45:
                dx = (right_shoulder.x - left_shoulder.x) * width
                dy = (right_shoulder.y - left_shoulder.y) * height
                angle = float(np.degrees(np.arctan2(dy, dx)))
                shoulder_roll = ((angle + 90.0) % 180.0) - 90.0
        return shoulder_roll

    def analyze(self, image):
        """Compatibility wrapper returning face and shoulder measurements."""
        face_box, face_roll = self.analyze_face(image)
        shoulder_roll = self.analyze_pose(image)
        return face_box, face_roll, shoulder_roll

    def close(self):
        self._mesh.close()
        self._pose.close()


def straighten_roll(image, analyzer):
    """Straighten the face first, then level only the lower shoulder/body region.

    The face is never locally warped. Expanded rotation uses replicated edge
    pixels instead of transparent fill, preventing white/transparent wedges
    from appearing in the shirt after background removal.
    """
    face_box, face_roll, shoulder_roll = analyzer.analyze(image)

    # The eye line is the authority for head alignment.
    if face_box is not None:
        roll = face_roll
    elif shoulder_roll is not None:
        roll = shoulder_roll
    else:
        roll = 0.0

    applied = max(-8.0, min(8.0, roll)) if abs(roll) >= 0.5 else 0.0

    if applied:
        # Expand the canvas while replicating boundary pixels. This is
        # important at the lower corners: shirt pixels are continued instead
        # of introducing transparent triangles that become white in the JPEG.
        arr = np.asarray(image.convert("RGBA"))
        h, w = arr.shape[:2]
        center = (w / 2.0, h / 2.0)
        matrix = cv2.getRotationMatrix2D(center, applied, 1.0)
        cos_a = abs(matrix[0, 0])
        sin_a = abs(matrix[0, 1])
        new_w = int(round((h * sin_a) + (w * cos_a)))
        new_h = int(round((h * cos_a) + (w * sin_a)))
        matrix[0, 2] += (new_w / 2.0) - center[0]
        matrix[1, 2] += (new_h / 2.0) - center[1]
        rotated = cv2.warpAffine(
            arr, matrix, (new_w, new_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )
        image = Image.fromarray(rotated, mode="RGBA")
        face_box, _, shoulder_roll = analyzer.analyze(image)

    # Level the shoulder line with a gradual vertical shear confined to the
    # neck/body and shirt below the detected face. The face and hair region
    # remain untouched; no face pixels are reconstructed or reshaped.
    pose_result = analyzer._pose.process(np.asarray(image.convert("RGB")))
    if pose_result.pose_landmarks and face_box is not None:
        lm = pose_result.pose_landmarks.landmark
        ls, rs = lm[11], lm[12]
        if min(ls.visibility, rs.visibility) >= 0.55:
            h, w = image.height, image.width
            x1, y1 = ls.x * w, ls.y * h
            x2, y2 = rs.x * w, rs.y * h
            dx, dy = x2 - x1, y2 - y1
            if abs(dx) > 1.0:
                shoulder_angle = float(np.degrees(np.arctan2(dy, dx)))
                # Do not apply extreme corrections to naturally sloped poses.
                limited_angle = max(-5.0, min(5.0, shoulder_angle))
                slope = float(np.tan(np.radians(limited_angle)))
                if abs(limited_angle) >= 0.8:
                    center_x = (x1 + x2) / 2.0
                    shoulder_y = (y1 + y2) / 2.0
                    face_bottom = float(face_box[1] + face_box[3])
                    start_y = min(float(h - 2), max(face_bottom + 2.0, 0.0))
                    end_y = max(start_y + 1.0, min(float(h - 1), shoulder_y))
                    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                    blend = np.clip((yy - start_y) / (end_y - start_y), 0.0, 1.0)
                    map_x = xx
                    map_y = yy + (slope * (xx - center_x) * blend).astype(np.float32)
                    src = np.asarray(image.convert("RGBA"))
                    leveled = cv2.remap(
                        src, map_x, map_y, interpolation=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REPLICATE
                    )
                    image = Image.fromarray(leveled, mode="RGBA")

    # Refresh face bounds after the lower-body warp for accurate crop placement.
    face_box, _, _ = analyzer.analyze(image)
    return image, face_box, applied


def passport_crop(subject_rgba, face_box=None):
    """Build a face-scaled 35:45 ID portrait with safe, level edges.

    A fixed full-frame resize makes faces too small when the camera framing
    differs. When landmarks are available, derive the crop from face height,
    leave room above the forehead for hair and below the chin for shoulders,
    and centre horizontally on the face. Out-of-frame crop areas stay
    transparent and are composited as pure white, never as rotated wedges.
    """
    rgba = subject_rgba.convert("RGBA")
    src_w, src_h = rgba.size
    target_ratio = RATIO

    if face_box:
        fx, fy, fw, fh = face_box
        fh = max(1.0, float(fh))
        face_cx = float(fx) + float(fw) / 2.0

        # Match the approved reference framing consistently across batch jobs:
        # a larger, clearly readable head; visible hairline/headroom; balanced
        # side space around the head; and shoulders/upper chest retained below.
        # The prior 0.34 value made faces noticeably too small in the final frame.
        FACE_HEIGHT_TARGET = 0.45
        TOP_WHITE_MARGIN = 0.025
        crop_h = fh / FACE_HEIGHT_TARGET
        crop_w = crop_h * target_ratio
        left = face_cx - crop_w / 2.0

        # Detect thin flyaway hair as well as the dense hair mass. The old
        # row threshold ignored sparse crown strands and clipped the top margin.
        alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
        foreground_rows = np.count_nonzero(alpha > 48, axis=1)
        min_row_pixels = max(4, int(round(src_w * 0.0045)))
        visible_rows = np.flatnonzero(foreground_rows >= min_row_pixels)
        if visible_rows.size:
            hair_top = float(visible_rows[0])
            top = hair_top - (TOP_WHITE_MARGIN * crop_h)
        else:
            # Conservative fallback if the foreground mask is empty.
            top = float(fy) - (0.45 * fh)
        # Use the last substantial foreground row as the lower boundary.
        # This removes both out-of-bounds transparent padding and an existing
        # blank white strip at the bottom of the source cutout.
        content_bottom = float(visible_rows[-1] + 1) if visible_rows.size else float(src_h)
        top = min(top, content_bottom - crop_h)
        crop_box = (
            int(round(left)), int(round(top)),
            int(round(left + crop_w)), int(round(top + crop_h))
        )
        rgba = rgba.crop(crop_box)
    else:
        # Landmark fallback: use the AI foreground mask to remove excess
        # blank space above the hair before making the 35:45 crop. The old
        # centre-crop fallback preserved the camera's original head position;
        # this left some batch outputs with 15–25% empty space above the head.
        alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
        foreground_rows = np.count_nonzero(alpha > 48, axis=1)
        min_row_pixels = max(4, int(round(src_w * 0.0045)))
        visible_rows = np.flatnonzero(foreground_rows >= min_row_pixels)
        if visible_rows.size:
            hair_top = int(visible_rows[0])
            top = max(0, int(round(hair_top - (0.025 * src_h))))
            crop_h = max(1, src_h - top)
            crop_w = max(1, int(round(crop_h * target_ratio)))
            if crop_w <= src_w:
                # Keep the face centred and preserve a balanced amount of
                # space on both sides; the lower shoulders may naturally
                # reach the frame edges, as in the supplied reference.
                left = (src_w - crop_w) // 2
                rgba = rgba.crop((left, top, left + crop_w, src_h))
            else:
                crop_h = max(1, int(round(src_w / target_ratio)))
                crop_top = max(0, src_h - crop_h)
                rgba = rgba.crop((0, crop_top, src_w, crop_top + crop_h))
        else:
            # Empty/invalid mask: retain a safe centred ratio crop.
            source_ratio = src_w / max(1, src_h)
            if source_ratio > target_ratio:
                crop_w = max(1, int(round(src_h * target_ratio)))
                left = (src_w - crop_w) // 2
                rgba = rgba.crop((left, 0, left + crop_w, src_h))
            elif source_ratio < target_ratio:
                crop_h = max(1, int(round(src_w / target_ratio)))
                top = max(0, (src_h - crop_h) // 2)
                rgba = rgba.crop((0, top, src_w, top + crop_h))

    rgba = rgba.resize(OUTPUT_SIZE, Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", OUTPUT_SIZE, (255, 255, 255, 255))
    canvas.alpha_composite(rgba, (0, 0))
    return canvas.convert("RGB")


def apply_photo_adjustments(image, adjustments):
    """Apply the user's shared light/color settings to every finished ID photo."""
    values = {key: int(adjustments.get(key, 0)) for key in (
        "brightness", "exposure", "contrast", "highlights",
        "shadows", "vignette", "saturation", "warmth"
    )}
    if not any(values.values()):
        return image
    result = image.convert("RGB")
    if values["exposure"]:
        result = ImageEnhance.Brightness(result).enhance(2.0 ** (values["exposure"] / 100.0))
    if values["brightness"]:
        result = ImageEnhance.Brightness(result).enhance(max(0.0, 1.0 + values["brightness"] / 100.0))
    if values["contrast"]:
        result = ImageEnhance.Contrast(result).enhance(max(0.0, 1.0 + values["contrast"] / 100.0))
    if values["saturation"]:
        result = ImageEnhance.Color(result).enhance(max(0.0, 1.0 + values["saturation"] / 100.0))

    if values["highlights"] or values["shadows"] or values["warmth"] or values["vignette"]:
        pixels = np.asarray(result, dtype=np.float32).copy()
        luminance = (0.2126 * pixels[:, :, 0] + 0.7152 * pixels[:, :, 1] +
                     0.0722 * pixels[:, :, 2]) / 255.0
        amount = values["highlights"] / 100.0
        if amount:
            mask = np.clip((luminance - 0.35) / 0.65, 0.0, 1.0) ** 1.5
            if amount > 0:
                pixels += (255.0 - pixels) * (mask[:, :, None] * amount * 0.55)
            else:
                pixels *= (1.0 - mask[:, :, None] * abs(amount) * 0.65)
        amount = values["shadows"] / 100.0
        if amount:
            mask = np.clip((0.65 - luminance) / 0.65, 0.0, 1.0) ** 1.5
            if amount > 0:
                pixels += (255.0 - pixels) * (mask[:, :, None] * amount * 0.55)
            else:
                pixels *= (1.0 - mask[:, :, None] * abs(amount) * 0.65)
        warmth = values["warmth"] / 100.0 * 0.22
        if warmth:
            pixels[:, :, 0] *= (1.0 + warmth)
            pixels[:, :, 2] *= (1.0 - warmth)
        vignette = values["vignette"] / 100.0 * 0.65
        if vignette:
            height, width = pixels.shape[:2]
            yy, xx = np.ogrid[-1.0:1.0:complex(height), -1.0:1.0:complex(width)]
            radius = np.sqrt(xx * xx + yy * yy) / np.sqrt(2.0)
            falloff = np.clip(radius, 0.0, 1.0) ** 1.7
            pixels *= (1.0 - vignette * falloff)[:, :, None]
        result = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), "RGB")
    return result



def process_photo(source, destination, session, face_analyzer, adjustments=None,
                  hd_enabled=False, hd_api_key=None, progress_callback=None):
    with Image.open(source) as opened:
        original = ImageOps.exif_transpose(opened).convert("RGBA")

    original, face_box, roll, shoulder_angle = straighten_portrait(original, face_analyzer)
    cutout = session.remove_background(original)
    # Skip optional per-photo lighting/tone normalization for a faster, neutral pipeline.
    # Use the post-straightening face position to centre the final portrait.
    result = passport_crop(cutout, face_box)
    if hd_enabled:
        result = upscale_online(result, hd_api_key, progress_callback=progress_callback)
        # Online Topaz precision upscales 2x; matching DPI keeps 35 × 45 mm print size.
        output_dpi = (DPI[0] * 2, DPI[1] * 2)
        result = apply_photo_adjustments(result, adjustments or {})
    else:
        result = apply_photo_adjustments(result, adjustments or {})
        result = result.filter(ImageFilter.UnsharpMask(radius=0.9, percent=105, threshold=3))
        output_dpi = DPI
    destination.parent.mkdir(parents=True, exist_ok=True)
    suffix = destination.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        result.save(destination, "JPEG", quality=96, dpi=output_dpi, optimize=False)
    elif suffix == ".png":
        result.save(destination, "PNG", dpi=output_dpi, optimize=False, compress_level=3)
    elif suffix in (".tif", ".tiff"):
        result.save(destination, "TIFF", dpi=output_dpi, compression="tiff_lzw")
    elif suffix == ".bmp":
        result.save(destination, "BMP", dpi=output_dpi)
    elif suffix == ".webp":
        result.save(destination, "WEBP", quality=96, method=4)
    else:
        raise ValueError(f"Unsupported output format: {suffix}")
    if face_box is None:
        return "face not detected — centered fallback; retake/review recommended"
    shoulder_status = "not detected — manual review required" if shoulder_angle is None else f"residual {shoulder_angle:.1f}°"
    review = " • REVIEW: shoulder line may still be uneven" if shoulder_angle is None or abs(shoulder_angle) > 2.0 else ""
    return f"face roll corrected {roll:.1f}°; shoulder line {shoulder_status}{review}"

class Worker(QObject):
    progress = Signal(int, int, str)
    done = Signal(int, int)
    failed = Signal(str)
    def __init__(self, files, output, adjustments=None, hd_enabled=False, hd_api_key=None):
        super().__init__()
        self.files, self.output = files, output
        self.adjustments = dict(adjustments or {})
        self.hd_enabled = bool(hd_enabled)
        self.hd_api_key = hd_api_key
    def run(self):
        try:
            model_dir = resource_path("models")
            os.environ["U2NET_HOME"] = str(model_dir)
            model = model_dir / "u2net.onnx"
            if not model.exists():
                raise RuntimeError("Offline AI model missing. Reinstall the application.")
            self.progress.emit(0, 100, "Loading offline portrait AI models…")
            session = U2NetSession(model)
            face_analyzer = FaceAnalyzer()
            ok = errors = 0
            total_photos = max(1, len(self.files))
            for i, src in enumerate(self.files, 1):
                try:
                    base_percent = int(((i - 1) / total_photos) * 100)
                    self.progress.emit(
                        base_percent, 100,
                        f"Preparing photo {i} of {len(self.files)}: {src.name}"
                    )
                    target = output_path_for(src, self.output)

                    def report_hd_progress(step_percent, message, photo_index=i, photo_name=src.name):
                        percent = int(((photo_index - 1 + (step_percent / 100.0)) / total_photos) * 100)
                        self.progress.emit(
                            percent, 100,
                            f"Online HD {photo_index}/{len(self.files)} • {message} • {photo_name}"
                        )

                    framing = process_photo(
                        src, target, session, face_analyzer,
                        self.adjustments, self.hd_enabled, self.hd_api_key,
                        report_hd_progress if self.hd_enabled else None
                    )
                    ok += 1
                    self.progress.emit(
                        int((i / total_photos) * 100), 100,
                        f"Saved ({framing}): {src.name} → {target.name}"
                    )
                except Exception as exc:
                    errors += 1
                    self.progress.emit(
                        int((i / total_photos) * 100), 100,
                        f"FAILED: {src.name}: {exc}"
                    )
            self.done.emit(ok, errors)
        except Exception:
            self.failed.emit(traceback.format_exc())


class OnlineHDPreviewWorker(QObject):
    progress = Signal(int, str)
    done = Signal(object, str)
    failed = Signal(str, str)

    def __init__(self, image, api_key, source_path):
        super().__init__()
        self.image = image.copy()
        self.api_key = api_key
        self.source_path = str(source_path)

    def run(self):
        try:
            enhanced = upscale_online(
                self.image, self.api_key,
                progress_callback=lambda percent, message: self.progress.emit(percent, message)
            )
            self.done.emit(enhanced, self.source_path)
        except Exception as exc:
            self.failed.emit(str(exc), self.source_path)


class AdjustmentDialog(QDialog):
    """Windows-style smooth photo controls with four persistent adjustment presets."""
    adjustmentsChanged = Signal()
    CONTROL_SPECS = (
        ("brightness", "☼", "Brightness"), ("exposure", "◉", "Exposure"),
        ("contrast", "◐", "Contrast"), ("highlights", "◌", "Highlights"),
        ("shadows", "◍", "Shadows"), ("vignette", "●", "Vignette"),
        ("saturation", "✎", "Saturation"), ("warmth", "♨", "Warmth"),
    )

    def __init__(self, parent=None, settings=None):
        super().__init__(parent)
        self.setWindowTitle("Photo Adjustments")
        self.setModal(False)
        self.setMinimumSize(430, 700)
        self.resize(455, 780)
        self.settings = settings
        self.controls = {}
        self.value_labels = {}
        self.preset_buttons = []
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 14, 18, 16)
        outer.setSpacing(10)

        preset_title = QLabel("MY PRESETS")
        preset_title.setObjectName("adjustSection")
        outer.addWidget(preset_title)
        preset_grid = QGridLayout()
        preset_grid.setContentsMargins(0, 0, 0, 8)
        preset_grid.setHorizontalSpacing(8)
        preset_grid.setVerticalSpacing(8)
        for slot in range(4):
            preset = QToolButton()
            preset.setText(f"Preset {slot + 1}")
            preset.setObjectName("adjustPreset")
            preset.setToolButtonStyle(Qt.ToolButtonTextOnly)
            preset.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
            preset.setMinimumHeight(42)
            preset.setCursor(Qt.PointingHandCursor)
            preset.setToolTip("Click to apply. Use the arrow to save or clear this preset.")
            menu = QMenu(preset)
            save_action = menu.addAction("Save current adjustments")
            save_action.triggered.connect(lambda _checked=False, index=slot: self.save_preset(index))
            clear_action = menu.addAction("Clear preset")
            clear_action.triggered.connect(lambda _checked=False, index=slot: self.clear_preset(index))
            preset.setMenu(menu)
            preset.clicked.connect(lambda _checked=False, index=slot: self.apply_preset(index))
            self.preset_buttons.append(preset)
            preset_grid.addWidget(preset, slot // 2, slot % 2)
        outer.addLayout(preset_grid)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(13)
        title = QLabel("ADJUSTMENTS")
        title.setObjectName("adjustSection")
        layout.addWidget(title)
        for key, glyph, caption in self.CONTROL_SPECS:
            row = QHBoxLayout()
            name = QLabel(f"{glyph}  {caption}")
            name.setObjectName("adjustName")
            value = QLabel("0")
            value.setObjectName("adjustValue")
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            value.setMinimumWidth(36)
            row.addWidget(name, 1)
            row.addWidget(value)
            layout.addLayout(row)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(-100, 100)
            slider.setValue(0)
            slider.setTracking(True)
            slider.setSingleStep(1)
            slider.setPageStep(5)
            slider.setObjectName("photoAdjustmentSlider")
            slider.valueChanged.connect(lambda v, label=value: label.setText(str(v)))
            slider.valueChanged.connect(lambda _value: self.adjustmentsChanged.emit())
            self.controls[key] = slider
            self.value_labels[key] = value
            layout.addWidget(slider)
            layout.addSpacing(3)
        layout.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        buttons = QHBoxLayout()
        reset = QPushButton("Reset")
        reset.clicked.connect(self.reset_values)
        done = QPushButton("Done")
        done.setObjectName("adjustDone")
        done.clicked.connect(self.reject)
        buttons.addWidget(reset)
        buttons.addStretch(1)
        buttons.addWidget(done)
        outer.addLayout(buttons)
        self.setStyleSheet("""
            QDialog { background:#242424; color:#f1f1f1; font-family:"Segoe UI"; }
            QLabel { color:#f1f1f1; font-size:11pt; }
            QLabel#adjustSection { font-size:11pt; font-weight:800; padding:5px 0; letter-spacing:0.6px; }
            QLabel#adjustName, QLabel#adjustValue { font-size:10pt; }
            QSlider#photoAdjustmentSlider { min-height:28px; }
            QSlider#photoAdjustmentSlider::groove:horizontal { height:5px; background:#555555; border-radius:2px; }
            QSlider#photoAdjustmentSlider::sub-page:horizontal { background:#42aee8; border-radius:2px; }
            QSlider#photoAdjustmentSlider::add-page:horizontal { background:#555555; border-radius:2px; }
            QSlider#photoAdjustmentSlider::handle:horizontal {
                background:#f5f5f5; border:2px solid #42aee8;
                width:16px; height:16px; margin:-7px 0; border-radius:9px;
            }
            QSlider#photoAdjustmentSlider::handle:horizontal:hover { background:#ffffff; border:3px solid #42c5ff; }
            QToolButton#adjustPreset {
                background:#343434; color:#f5f5f5; border:1px solid #666666;
                border-radius:8px; padding:8px 10px; font-size:10pt; font-weight:700;
            }
            QToolButton#adjustPreset:hover { background:#414141; border-color:#42aee8; }
            QToolButton#adjustPreset::menu-button { border-left:1px solid #666666; width:24px; }
            QMenu { background:#303030; color:#f5f5f5; border:1px solid #666666; }
            QMenu::item { padding:7px 22px; }
            QMenu::item:selected { background:#42657a; }
            QPushButton {
                background:#303030; color:#f5f5f5; border:1px solid #555555;
                border-radius:9px; padding:9px 18px; min-width:75px;
            }
            QPushButton:hover { background:#3a3a3a; border-color:#777777; }
            QPushButton#adjustDone { background:#343434; border-color:#777777; font-weight:700; }
        """)
        self.refresh_preset_labels()

    def values(self):
        return {key: slider.value() for key, slider in self.controls.items()}

    def set_values(self, values):
        for key, slider in self.controls.items():
            slider.blockSignals(True)
            slider.setValue(int(values.get(key, 0)))
            slider.blockSignals(False)
            self.value_labels[key].setText(str(slider.value()))
        self.adjustmentsChanged.emit()

    def _preset_key(self, slot):
        return f"photo_adjustment_presets/slot_{slot + 1}"

    def _read_preset(self, slot):
        if self.settings is None:
            return None
        raw = self.settings.value(self._preset_key(slot), "")
        if not raw:
            return None
        try:
            values = json.loads(str(raw))
            if not isinstance(values, dict):
                return None
            return {key: int(values.get(key, 0)) for key, _glyph, _caption in self.CONTROL_SPECS}
        except (TypeError, ValueError, json.JSONDecodeError):
            return None

    def refresh_preset_labels(self):
        for slot, button in enumerate(self.preset_buttons):
            saved = self._read_preset(slot)
            button.setText(f"Preset {slot + 1}" + ("  ✓" if saved is not None else ""))
            button.setToolTip("Click to apply saved settings. Open the arrow menu to save or clear this slot.")

    def save_preset(self, slot):
        if self.settings is not None:
            self.settings.setValue(self._preset_key(slot), json.dumps(self.values()))
            self.settings.sync()
            self.refresh_preset_labels()

    def clear_preset(self, slot):
        if self.settings is not None:
            self.settings.remove(self._preset_key(slot))
            self.settings.sync()
            self.refresh_preset_labels()

    def apply_preset(self, slot):
        values = self._read_preset(slot)
        if values is None:
            QMessageBox.information(self, "Empty preset",
                "Adjust the photo, then use this preset's arrow menu to save the settings.")
            return
        self.set_values(values)

    def reset_values(self):
        self.set_values({key: 0 for key, _glyph, _caption in self.CONTROL_SPECS})


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        icon_path = resource_path("assets/epix_icon.png.b64")
        if icon_path.exists():
            try:
                icon_bytes = base64.b64decode(icon_path.read_text(encoding="ascii"))
                icon_pixmap = QPixmap()
                if icon_pixmap.loadFromData(icon_bytes, "PNG"):
                    self.setWindowIcon(QIcon(icon_pixmap))
            except Exception as icon_error:
                print(f"Warning: E-PIX application icon could not be loaded: {icon_error}")
        self.resize(1600, 900)
        self.setMinimumSize(1180, 720)
        self.files = []
        self.settings = QSettings("EPIX", "E-PIX PRO")
        self.processing_started = None
        self.thread = None
        self.worker = None

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        page = QVBoxLayout(root)
        page.setContentsMargins(16, 10, 16, 12)
        page.setSpacing(10)

        # Brand header: match the supplied reference header proportions and spacing.
        header = QHBoxLayout()
        header.setSpacing(18)
        header.addSpacing(34)
        self.logo_label = QLabel()
        self.logo_label.setFixedSize(560, 170)
        self.logo_label.setStyleSheet("background:transparent;border:0;")
        logo_path = resource_path("assets/epix_logo.png.b64")
        logo_loaded = False
        if logo_path.exists():
            try:
                logo_bytes = base64.b64decode(logo_path.read_text(encoding="ascii"))
                pix = QPixmap()
                if not pix.loadFromData(logo_bytes, "PNG"):
                    raise ValueError("The packaged E-PIX logo PNG is invalid")
                pix = pix.scaled(560, 170, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.logo_label.setPixmap(pix.scaled(self.logo_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
                self.logo_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                logo_loaded = True
            except Exception as logo_error:
                print(f"Warning: E-PIX logo could not be loaded: {logo_error}")
        if not logo_loaded:
            self.logo_label.setText("E-PIX <span style='color:#1685ff'>PRO</span>")
            self.logo_label.setTextFormat(Qt.RichText)
            self.logo_label.setStyleSheet(
                "background:transparent;border:0;font-size:27px;font-weight:800;"
                "letter-spacing:2px;color:#ffffff;"
            )
            self.logo_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        header.addWidget(self.logo_label)
        header.addStretch(1)

        # Single sun/moon control opens the photo-wide light and color tools.
        self.adjust_button = QPushButton("☼     ☾")
        self.adjust_button.setCheckable(True)
        self.adjust_button.setFixedSize(164, 58)
        self.adjust_button.setCursor(Qt.PointingHandCursor)
        self.adjust_button.setToolTip("Open photo light and color adjustments")
        self.adjust_button.setStyleSheet("""
            QPushButton {
                background:#eeeeee; color:#171717; border:1px solid #aaaaaa;
                border-radius:29px; padding:8px 18px; font-size:20px; font-weight:700;
            }
            QPushButton:hover { border-color:#ffffff; background:#ffffff; }
            QPushButton:checked { background:#343434; color:#ffffff; border-color:#777777; }
        """)
        self.adjustments_dialog = AdjustmentDialog(self, self.settings)
        self.preview_source_image = None
        self.preview_source_path = None
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(False)
        self.preview_timer.setInterval(30)
        self.preview_dirty = False
        self.preview_timer.timeout.connect(self.render_pending_preview)
        self.adjustments_dialog.adjustmentsChanged.connect(self.schedule_preview_update)
        self.adjust_button.toggled.connect(self.toggle_adjustments)
        self.adjustments_dialog.finished.connect(lambda _result: self.adjust_button.setChecked(False))
        header.addWidget(self.adjust_button)

        # Separate HD toggle: preview the enhancement and apply it to every output photo.
        self.hd_button = QPushButton("HD OFF")
        self.hd_button.setCheckable(True)
        self.hd_button.setFixedSize(88, 58)
        self.hd_button.setCursor(Qt.PointingHandCursor)
        self.hd_button.setToolTip("Enable online Topaz AI precision upscaling (2x) for preview and every output photo")
        self.hd_button.setStyleSheet("""
            QPushButton {
                background:#555555; color:#ffffff; border:1px solid #888888;
                border-radius:29px; padding:8px 14px; font-size:16px; font-weight:800;
            }
            QPushButton:hover { border-color:#ffffff; background:#666666; }
            QPushButton:checked { background:#176b42; color:#ffffff; border:2px solid #49d18b; }
        """)
        self.hd_button.toggled.connect(self.on_hd_toggled)
        header.addWidget(self.hd_button)
        self.hd_status_label = QLabel("HD OFF")
        self.hd_status_label.setAlignment(Qt.AlignCenter)
        self.hd_status_label.setMinimumWidth(150)
        self.hd_status_label.setStyleSheet("color:#aaaaaa;font-size:9pt;font-weight:800;padding:5px 9px;border:1px solid #555;border-radius:8px;")
        self.preview_hd_image = None
        self.preview_hd_path = None
        self.hd_api_key = None
        self.hd_preview_thread = None
        self.hd_preview_worker = None
        self.hd_preview_failed_path = None
        page.addLayout(header)

        hero = QHBoxLayout()
        hero.addStretch(1)
        self.selection_summary = QLabel("0 PHOTOS SELECTED")
        self.selection_summary.setStyleSheet("color:#f2f2f2;font-size:9pt;font-weight:700;letter-spacing:1px;")
        hero.addWidget(self.selection_summary)
        page.addLayout(hero)

        content = QHBoxLayout()
        content.setSpacing(16)

        # Left card: live source-photo preview.
        preview_card = QFrame()
        preview_card.setObjectName("panel")
        preview_layout = QVBoxLayout(preview_card)
        preview_layout.setContentsMargins(16, 16, 16, 16)
        preview_layout.setSpacing(12)
        preview_heading = QHBoxLayout()
        preview_head = QLabel("PHOTO PREVIEW")
        preview_head.setObjectName("panelTitle")
        preview_heading.addWidget(preview_head)
        preview_heading.addStretch(1)
        preview_heading.addWidget(self.hd_status_label)
        preview_layout.addLayout(preview_heading)
        self.preview = QLabel("Choose photos to preview\n\n35 × 45 mm ID format")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(220, 250)
        self.preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.preview.setObjectName("photoPreview")
        preview_layout.addWidget(self.preview, 1)
        content.addWidget(preview_card, 5)

        # Centre card: quick actions and output destination.
        actions_card = QFrame()
        actions_card.setObjectName("panel")
        actions_layout = QVBoxLayout(actions_card)
        actions_layout.setContentsMargins(16, 16, 16, 16)
        actions_layout.setSpacing(14)
        actions_title = QLabel("QUICK ACTIONS")
        actions_title.setObjectName("panelTitle")
        actions_layout.addWidget(actions_title)
        actions_grid = QGridLayout()
        actions_grid.setSpacing(10)

        add_tile = QPushButton("▧  Add Photos")
        add_tile.clicked.connect(self.choose_multiple)
        folder_tile = QPushButton("▣  Choose Folder")
        folder_tile.clicked.connect(self.choose_folder)
        output_tile = QPushButton("▤  Output Folder")
        output_tile.clicked.connect(self.choose_output)
        results_tile = QPushButton("◉  View Result")
        results_tile.clicked.connect(self.open_output_folder)
        for tile in (add_tile, folder_tile, output_tile, results_tile):
            tile.setMinimumHeight(76)
            tile.setCursor(Qt.PointingHandCursor)
            tile.setStyleSheet(tile.styleSheet() + "QPushButton {font-size:11pt;font-weight:700;padding:8px;}")
        add_tile.setObjectName("primary")
        actions_grid.addWidget(add_tile, 0, 0)
        actions_grid.addWidget(folder_tile, 0, 1)
        actions_grid.addWidget(output_tile, 1, 0)
        actions_grid.addWidget(results_tile, 1, 1)
        actions_layout.addLayout(actions_grid)

        # Keep the selected destination internally. A folder becomes the
        # permanent launch default only when the user enables the checkbox.
        fallback_output = str(Path.home() / "Pictures" / "E-Pix Output")
        saved_output = str(self.settings.value("default_output", fallback_output))
        # Migrate older installs: previously selected folders were always saved.
        saved_default_enabled = self.settings.value(
            "default_output_enabled", self.settings.contains("default_output"),
            type=bool
        )
        self.output = QLineEdit(saved_output if saved_default_enabled else fallback_output)
        self.output.hide()
        self.default_output_checkbox = QCheckBox("Set as default")
        self.default_output_checkbox.setChecked(saved_default_enabled)
        self.default_output_checkbox.setToolTip(
            "Remember this output folder and automatically use it whenever E-PIX PRO opens."
        )
        self.default_output_checkbox.toggled.connect(self.set_default_output_enabled)
        actions_grid.addWidget(self.default_output_checkbox, 2, 0, alignment=Qt.AlignLeft)

        self.preserve = QCheckBox("Preserve original filenames")
        self.preserve.setChecked(True)
        self.preserve.setEnabled(False)
        actions_grid.addWidget(self.preserve, 2, 1, alignment=Qt.AlignLeft)
        clear_button = QPushButton("Clear Selection")
        clear_button.clicked.connect(self.clear_selection)
        clear_button.setMinimumHeight(52)
        actions_layout.addWidget(clear_button)
        content.addWidget(actions_card, 5)

        # Right card: batch progress and elapsed timer.
        progress_card = QFrame()
        progress_card.setObjectName("panel")
        progress_layout = QVBoxLayout(progress_card)
        progress_layout.setContentsMargins(16, 16, 16, 16)
        progress_layout.setSpacing(13)
        progress_title = QLabel("PROCESSING")
        progress_title.setObjectName("panelTitle")
        progress_layout.addWidget(progress_title)
        self.progress_percent = QLabel("0%")
        self.progress_percent.setAlignment(Qt.AlignCenter)
        self.progress_percent.setStyleSheet("font-size:32px;font-weight:800;color:#ffffff;")
        progress_layout.addWidget(self.progress_percent)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(13)
        progress_layout.addWidget(self.progress)
        self.status = QLabel("Ready to process")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color:#a8bad0;font-weight:600;")
        progress_layout.addWidget(self.status)
        progress_layout.addSpacing(12)
        timer_caption = QLabel("ELAPSED TIME")
        timer_caption.setObjectName("panelTitle")
        progress_layout.addWidget(timer_caption)
        self.elapsed_label = QLabel("00:00:00")
        self.elapsed_label.setStyleSheet("font-size:25px;font-weight:800;color:#ffffff;")
        progress_layout.addWidget(self.elapsed_label)
        self.elapsed_timer = QTimer(self)
        self.elapsed_timer.setInterval(250)
        self.elapsed_timer.timeout.connect(self.update_elapsed_time)
        self.batch_label = QLabel("Total: 0 photos")
        self.batch_label.setStyleSheet("color:#8ea6c2;")
        progress_layout.addWidget(self.batch_label)
        progress_layout.addStretch(1)
        self.start = QPushButton("▶  START PROCESSING")
        self.start.setObjectName("primary")
        self.start.setMinimumHeight(52)
        self.start.clicked.connect(self.start_processing)
        progress_layout.addWidget(self.start)
        content.addWidget(progress_card, 3)
        page.addLayout(content, 1)

        # Activity log remains available below the dashboard.
        log_group = QGroupBox("▂▅▇  ACTIVITY / RESULTS")
        log_layout = QVBoxLayout(log_group)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(84)
        self.log.setPlaceholderText("Processing messages and saved-photo results will appear here.")
        log_layout.addWidget(self.log)
        page.addWidget(log_group)


        self.setStyleSheet("""
            QMainWindow, QWidget#root { background:#000000; color:#f5f5f5; font-family:"Segoe UI"; }
            QWidget { color:#f5f5f5; font-family:"Segoe UI"; font-size:10pt; }
            QFrame#panel {
                background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #101010,stop:0.45 #050505,stop:1 #0b0b0b);
                border:1px solid #555555; border-radius:18px;
            }
            QLabel#panelTitle { color:#f4f4f4; font-size:10pt; font-weight:800; letter-spacing:0.5px; }
            QLabel#photoPreview { background:#020202; border:1px dashed #b7b7b7; border-radius:12px; color:#eeeeee; font-size:12pt; }
            QPushButton {
                background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #242424,stop:0.5 #080808,stop:1 #171717);
                color:#f7f7f7; border:1px solid #777777; border-radius:13px;
                padding:10px 12px; min-height:20px; font-weight:650;
            }
            QPushButton:hover { background:#292929; border-color:#c8c8c8; }
            QPushButton:pressed { background:#050505; }
            QPushButton:disabled { color:#777777; background:#101010; border-color:#333333; }
            QPushButton#primary, QPushButton#navActive {
                background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #292929,stop:0.5 #080808,stop:1 #191919);
                border:1px solid #a0a0a0; color:#ffffff; font-weight:800;
            }
            QPushButton#primary:hover, QPushButton#navActive:hover { background:#303030; }
            QLineEdit, QTextEdit {
                background:#050505; color:#f5f5f5; border:1px solid #777777;
                border-radius:10px; padding:9px; selection-background-color:#555555;
            }
            QLineEdit:focus, QTextEdit:focus { border:1px solid #bdbdbd; }
            QProgressBar { background:#383838; border:0; border-radius:7px; }
            QProgressBar::chunk { background:#d8d8d8; border-radius:7px; }
            QCheckBox { spacing:7px; color:#f0f0f0; font-size:9pt; }
            QCheckBox::indicator { width:15px; height:15px; border:1px solid #b5b5b5; border-radius:3px; background:#080808; }
            QCheckBox::indicator:checked { background:#eeeeee; border:1px solid #ffffff; }
            QGroupBox {
                background:#080808; border:1px solid #555555; border-radius:15px;
                margin-top:12px; padding:12px; color:#f2f2f2; font-weight:800;
            }
            QGroupBox::title { subcontrol-origin:margin; left:14px; padding:0 6px; }
        """)

    def toggle_adjustments(self, checked):
        if checked:
            # Anchor the adjustment panel to the dashboard's right edge instead
            # of allowing Qt to centre it over the main window.
            panel_height = min(780, max(520, self.height() - 150))
            self.adjustments_dialog.resize(455, panel_height)
            top_right = self.mapToGlobal(QPoint(self.width(), 0))
            x = top_right.x() - self.adjustments_dialog.width() - 22
            y = top_right.y() + 150
            screen = self.screen()
            if screen is not None:
                available = screen.availableGeometry()
                x = max(available.left() + 10,
                        min(x, available.right() - self.adjustments_dialog.width() - 10))
                y = max(available.top() + 10,
                        min(y, available.bottom() - self.adjustments_dialog.height() - 10))
            self.adjustments_dialog.move(x, y)
            self.adjustments_dialog.show()
            self.adjustments_dialog.raise_()
            self.adjustments_dialog.activateWindow()
        else:
            self.adjustments_dialog.hide()

    def set_files(self, files):
        self.preview_timer.stop()
        self.preview_dirty = False
        self.files = list(dict.fromkeys(
            Path(f) for f in files
            if Path(f).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
        ))
        self.preview_source_image = None
        self.preview_source_path = None
        self.preview_hd_image = None
        self.preview_hd_path = None
        self.hd_preview_failed_path = None
        count = len(self.files)
        self.selection_summary.setText(f"{count} PHOTOS SELECTED")
        self.batch_label.setText(f"Total: {count} photos")
        if self.files:
            self.update_preview()
        else:
            self.preview.setPixmap(QPixmap())
            self.preview.setText("Choose photos to preview\n\n35 × 45 mm ID format")

    def get_online_hd_api_key(self):
        """Read the fal.ai key from the process environment or Windows Credential Manager."""
        environment_key = os.environ.get("FAL_KEY", "").strip()
        if environment_key:
            return environment_key
        try:
            import keyring
            return (keyring.get_password("E-PIX PRO", "fal.ai") or "").strip()
        except Exception:
            return ""

    def confirm_online_hd_cloud_consent(self):
        """Ask before any selected photo is uploaded to the cloud."""
        if self.settings.value("online_hd_cloud_consent", False, type=bool):
            return True
        answer = QMessageBox.question(
            self, "Online HD photo privacy",
            "Online HD sends the selected photo to fal.ai cloud storage and Topaz Labs "
            "for processing. The provider may charge for each preview and output image. "
            "Do not upload a photo unless you have permission. Continue?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if answer != QMessageBox.Yes:
            return False
        self.settings.setValue("online_hd_cloud_consent", True)
        self.settings.sync()
        return True

    def configure_online_hd(self):
        """Securely store the user's own fal.ai API key."""
        key, accepted = QInputDialog.getText(
            self, "Configure Online HD",
            "Enter your fal.ai API key. It will be stored in Windows Credential Manager.",
            QLineEdit.Password
        )
        if not accepted or not key.strip():
            return ""
        try:
            import keyring
            keyring.set_password("E-PIX PRO", "fal.ai", key.strip())
        except Exception as exc:
            QMessageBox.warning(
                self, "Secure key storage unavailable",
                "The API key could not be saved securely. Set the FAL_KEY environment "
                "variable in Windows and restart E-PIX PRO.\n\n" + str(exc)
            )
            return ""
        return key.strip()

    def on_hd_toggled(self, enabled):
        if enabled:
            self.hd_preview_failed_path = None
            if not self.confirm_online_hd_cloud_consent():
                api_key = ""
            else:
                api_key = self.get_online_hd_api_key()
                if not api_key:
                    api_key = self.configure_online_hd()
            if not api_key:
                self.hd_button.blockSignals(True)
                self.hd_button.setChecked(False)
                self.hd_button.blockSignals(False)
                enabled = False
            else:
                self.hd_api_key = api_key

        self.hd_button.setText("HD ON" if enabled else "HD OFF")
        if enabled:
            self.hd_status_label.setText("HD ON • ONLINE READY")
            self.hd_status_label.setStyleSheet(
                "color:#49d18b;font-size:9pt;font-weight:800;padding:5px 9px;"
                "border:1px solid #268653;border-radius:8px;"
            )
            self.hd_button.setToolTip(
                "HD ON: Online Topaz Low Resolution V2 precision upscaling, 2x output. "
                "Face enhancement is disabled."
            )
        else:
            self.hd_status_label.setText("HD OFF")
            self.hd_status_label.setStyleSheet(
                "color:#aaaaaa;font-size:9pt;font-weight:800;padding:5px 9px;"
                "border:1px solid #555;border-radius:8px;"
            )
            self.hd_button.setToolTip("HD OFF: standard output processing.")
        self.schedule_preview_update()

    def start_online_hd_preview(self, source_path):
        """Run cloud preview off the GUI thread; never freeze the dashboard."""
        if self.hd_preview_thread is not None and self.hd_preview_thread.isRunning():
            return
        if self.preview_source_image is None or not self.hd_api_key:
            return
        preview_source = self.preview_source_image.copy()
        preview_source.thumbnail((800, 800), Image.Resampling.LANCZOS)
        self.hd_preview_thread = QThread(self)
        self.hd_preview_worker = OnlineHDPreviewWorker(
            preview_source, self.hd_api_key, source_path
        )
        self.hd_preview_worker.moveToThread(self.hd_preview_thread)
        self.hd_preview_thread.started.connect(self.hd_preview_worker.run)
        self.hd_preview_worker.progress.connect(self.on_hd_preview_progress)
        self.hd_preview_worker.done.connect(self.on_hd_preview_done)
        self.hd_preview_worker.failed.connect(self.on_hd_preview_failed)
        self.hd_preview_worker.done.connect(self.hd_preview_thread.quit)
        self.hd_preview_worker.failed.connect(self.hd_preview_thread.quit)
        self.hd_preview_thread.finished.connect(self.on_hd_preview_thread_finished)
        self.hd_preview_thread.finished.connect(self.hd_preview_worker.deleteLater)
        self.hd_preview_thread.finished.connect(self.hd_preview_thread.deleteLater)
        self.hd_preview_thread.start()

    def on_hd_preview_progress(self, percent, message):
        if self.hd_button.isChecked():
            self.hd_status_label.setText(f"HD ON • CLOUD {percent}%")
            self.status.setText(message)

    def on_hd_preview_done(self, image, source_path):
        self.preview_hd_image = image
        self.preview_hd_path = Path(source_path)
        if self.hd_button.isChecked():
            self.hd_status_label.setText("HD ON • ONLINE READY")
            self.hd_status_label.setStyleSheet(
                "color:#49d18b;font-size:9pt;font-weight:800;padding:5px 9px;"
                "border:1px solid #268653;border-radius:8px;"
            )
            if self.files and self.files[0] == self.preview_hd_path:
                self.update_preview()

    def on_hd_preview_failed(self, message, source_path):
        self.hd_preview_failed_path = Path(source_path)
        self.hd_status_label.setText("HD ON • ONLINE ERROR")
        self.hd_status_label.setStyleSheet(
            "color:#ff7777;font-size:9pt;font-weight:800;padding:5px 9px;"
            "border:1px solid #aa4444;border-radius:8px;"
        )
        self.log.append("Online HD preview failed: " + message)

    def on_hd_preview_thread_finished(self):
        """If selection changed during a cloud request, start preview for the new photo."""
        if not self.hd_button.isChecked() or not self.files:
            return
        current_path = self.files[0]
        if self.preview_hd_path != current_path and self.hd_preview_failed_path != current_path:
            self.update_preview()

    def schedule_preview_update(self):
        """Throttle preview rendering while keeping slider tracking responsive."""
        if self.files:
            self.preview_dirty = True
            if not self.preview_timer.isActive():
                self.preview_timer.start()

    def render_pending_preview(self):
        if self.preview_dirty:
            self.preview_dirty = False
            self.update_preview()
        else:
            self.preview_timer.stop()

    def update_preview(self):
        """Render a cached, downscaled preview of the first photo in the selected batch."""
        if not self.files:
            self.preview.setPixmap(QPixmap())
            self.preview.setText("Choose photos to preview\n\n35 × 45 mm ID format")
            return
        try:
            current_path = self.files[0]
            if self.preview_source_path != current_path or self.preview_source_image is None:
                with Image.open(current_path) as opened:
                    source = ImageOps.exif_transpose(opened).convert("RGB")
                # Interactive preview uses a cached 1000px copy; batch output
                # continues to use the original full-resolution photo.
                source.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
                self.preview_source_image = source.copy()
                self.preview_source_path = current_path

            if self.hd_button.isChecked():
                if self.preview_hd_path != current_path or self.preview_hd_image is None:
                    if self.hd_preview_failed_path == current_path:
                        self.hd_status_label.setText("HD ON • ONLINE ERROR")
                    else:
                        self.hd_status_label.setText("HD ON • CLOUD WAITING")
                        self.start_online_hd_preview(current_path)
                    image = self.preview_source_image.copy()
                else:
                    image = self.preview_hd_image.copy()
                image = apply_photo_adjustments(image, self.adjustments_dialog.values())
            else:
                image = apply_photo_adjustments(
                    self.preview_source_image.copy(), self.adjustments_dialog.values()
                )
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=88)
            pix = QPixmap()
            pix.loadFromData(buffer.getvalue(), "JPEG")
            if not pix.isNull():
                self.preview.setPixmap(pix.scaled(
                    self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
                ))
                self.preview.setText("")
            else:
                self.preview.setPixmap(QPixmap())
                self.preview.setText("Preview unavailable")
        except Exception as exc:
            if self.hd_button.isChecked():
                self.hd_status_label.setText("HD ON • ONLINE ERROR")
                self.hd_status_label.setStyleSheet(
                    "color:#ff7777;font-size:9pt;font-weight:800;padding:5px 9px;"
                    "border:1px solid #aa4444;border-radius:8px;"
                )
            self.preview.setPixmap(QPixmap(str(self.files[0])).scaled(
                self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            ))
            self.preview.setText("")
            self.log.append(f"Adjustment preview unavailable: {exc}")

    def clear_selection(self):
        if self.start.isEnabled():
            self.set_files([])
            self.log.clear()
            self.progress.setValue(0)
            self.progress_percent.setText("0%")
            self.status.setText("Ready to process")
            self.elapsed_label.setText("00:00:00")

    def choose_single(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "Choose photo", "",
            "Images (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)"
        )
        if f:
            self.set_files([f])

    def choose_multiple(self):
        fs, _ = QFileDialog.getOpenFileNames(
            self, "Choose multiple photos", "",
            "Images (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)"
        )
        if fs:
            self.set_files(fs)

    def choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Choose photo folder")
        if d:
            self.set_files([p for p in Path(d).iterdir() if p.is_file()])

    def choose_output(self):
        d = QFileDialog.getExistingDirectory(self, "Choose output folder", self.output.text())
        if d:
            self.output.setText(d)
            if self.default_output_checkbox.isChecked():
                self.settings.setValue("default_output", d)
                self.settings.setValue("default_output_enabled", True)

    def set_default_output_enabled(self, enabled):
        """Persist the chosen destination when the default checkbox is enabled."""
        self.settings.setValue("default_output_enabled", bool(enabled))
        if enabled:
            self.settings.setValue("default_output", self.output.text().strip())
        self.settings.sync()

    def open_output_folder(self):
        folder = Path(self.output.text()).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def show_about(self):
        QMessageBox.about(
            self, "About E-PIX PRO",
            "E-PIX PRO\nPassport and ID photo studio with optional online Topaz HD upscaling.\n35 × 45 mm output."
        )

    def start_processing(self):
        if not self.files:
            QMessageBox.warning(self, "No photos", "Choose one or more photos first.")
            return
        self.start.setEnabled(False)
        self.progress.setMaximum(100)
        self.progress.setValue(0)
        self.progress_percent.setText("0%")
        self.log.clear()
        self.processing_started = time.perf_counter()
        self.elapsed_label.setText("00:00:00")
        self.elapsed_timer.start()
        hd_enabled = self.hd_button.isChecked()
        self.status.setText(
            "Starting online Topaz HD processing…" if hd_enabled else "Starting portrait processing…"
        )
        self.hd_button.setEnabled(False)
        self.thread = QThread()
        self.worker = Worker(
            self.files, Path(self.output.text()).expanduser(),
            self.adjustments_dialog.values(), hd_enabled, self.hd_api_key
        )
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.on_progress)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.done.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def update_elapsed_time(self):
        if self.processing_started is None:
            return
        seconds = int(time.perf_counter() - self.processing_started)
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        self.elapsed_label.setText(f"{hours:02d}:{minutes:02d}:{seconds:02d}")

    def on_progress(self, current, total, message):
        percent = int((current / max(1, total)) * 100)
        self.progress.setMaximum(100)
        self.progress.setValue(max(0, min(100, percent)))
        self.progress_percent.setText(f"{percent}%")
        self.status.setText(message)
        # Keep the activity panel readable: log milestones, not every AI tile.
        if message.startswith(("Saved ", "FAILED:", "Loading offline")):
            self.log.append(message)

    def on_done(self, ok, errors):
        self.elapsed_timer.stop()
        self.update_elapsed_time()
        self.start.setEnabled(True)
        self.hd_button.setEnabled(True)
        self.status.setText(f"Finished • {ok} successful • {errors} failed")
        self.log.append(f"Finished: {ok} successful, {errors} failed.")
        self.batch_label.setText(f"Completed: {ok} photos • Failed: {errors}")

    def on_failed(self, message):
        self.elapsed_timer.stop()
        self.update_elapsed_time()
        self.start.setEnabled(True)
        self.hd_button.setEnabled(True)
        self.status.setText("Processing could not start.")
        self.log.append(message)
        QMessageBox.critical(
            self, "Processing error",
            "Photo processing could not start. Check the activity log and your internet/API settings."
        )

if __name__ == "__main__":
    app = QApplication(sys.argv); window = MainWindow(); window.show(); sys.exit(app.exec())
