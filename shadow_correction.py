"""Conservative offline shadow correction for portrait ID photographs.

Only skin-coloured pixels around the ears and neck are eligible. The central
face polygon and clothing are excluded; correction is applied to LAB lightness
only so hue and saturation are retained.
"""
import cv2
import numpy as np
from PIL import Image


def remove_portrait_shadows(image, face_analyzer):
    """Lift localized ear/neck cast shadows without globally changing the photo.

    The face mesh is used to protect the facial area. A narrow region around
    the sides of the lower face and immediately below the jaw is examined for
    skin-coloured pixels. Darker pixels are lifted gently toward the brighter
    local skin-tone range. No generative reconstruction is performed.
    """
    rgba = image.convert("RGBA")
    rgb = np.asarray(rgba.convert("RGB"), dtype=np.uint8)
    height, width = rgb.shape[:2]
    try:
        result = face_analyzer._mesh.process(rgb)
    except Exception:
        return rgba
    if not result.multi_face_landmarks:
        return rgba

    landmarks = result.multi_face_landmarks[0].landmark
    points = np.array(
        [[int(np.clip(p.x * width, 0, width - 1)),
          int(np.clip(p.y * height, 0, height - 1))] for p in landmarks],
        dtype=np.int32
    )
    if len(points) < 20:
        return rgba

    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    face_w = max(1, int(x1 - x0))
    face_h = max(1, int(y1 - y0))
    face_protect = np.zeros((height, width), dtype=np.uint8)
    hull = cv2.convexHull(points)
    cv2.fillConvexPoly(face_protect, hull, 255)
    protect_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    face_protect = cv2.dilate(face_protect, protect_kernel)

    # Restrict processing to the ear margins and the neck immediately below
    # the jaw. The central face is protected even if skin detection matches it.
    region = np.zeros((height, width), dtype=np.uint8)
    rx0 = max(0, int(x0 - 0.28 * face_w))
    rx1 = min(width, int(x1 + 0.28 * face_w))
    ry0 = max(0, int(y0 + 0.22 * face_h))
    ry1 = min(height, int(y1 + 0.72 * face_h))
    cv2.rectangle(region, (rx0, ry0), (rx1, ry1), 255, -1)

    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    y_channel = ycrcb[:, :, 0].astype(np.float32)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0]
    # Broad, conservative skin gate; the face hull and limited region provide
    # the main protection against changing hair, shirt or background pixels.
    skin = (
        (cr >= 125) & (cr <= 190) &
        (cb >= 65) & (cb <= 145) &
        ((hue <= 25) | (hue >= 170)) &
        (hsv[:, :, 1] >= 18)
    )
    eligible = (
        (region > 0) & (face_protect == 0) & skin &
        (y_channel >= 24) & (y_channel <= 205)
    )
    if int(np.count_nonzero(eligible)) < 24:
        return rgba

    # Use the brighter part of the detected ear/neck skin as a restrained
    # reference. Limit the lift to avoid flattening natural skin shading.
    reference = float(np.percentile(y_channel[eligible], 78))
    deficit = np.maximum(reference - y_channel - 4.0, 0.0)
    lift = np.minimum(deficit * 0.48, 22.0)
    lift *= eligible.astype(np.float32)

    # Feather the correction boundary while keeping it confined to the
    # skin mask. Apply only to L in LAB to preserve skin hue and shirt colour.
    soft = cv2.GaussianBlur(lift, (0, 0), sigmaX=2.2, sigmaY=2.2)
    soft = np.minimum(soft, 22.0)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 0] = np.clip(lab[:, :, 0] + soft, 0, 255)
    corrected = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    output = Image.fromarray(corrected, mode="RGB").convert("RGBA")
    output.putalpha(rgba.getchannel("A"))
    return output
