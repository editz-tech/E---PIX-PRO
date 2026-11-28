"""Offline portrait cast-shadow cleanup for E-PIX PRO.

Removes smooth, neutral-grey background shadows immediately outside the
head/ear/jaw silhouette. It does not brighten or recolour the face, hair or
clothing. The same function is used by live preview and batch processing.
"""
import cv2
import numpy as np
from PIL import Image


def _background_reference(rgb):
    """Estimate the plain background colour from the four image corners."""
    h, w = rgb.shape[:2]
    patch = max(4, min(h, w) // 35)
    samples = np.concatenate((
        rgb[:patch, :patch].reshape(-1, 3),
        rgb[:patch, -patch:].reshape(-1, 3),
        rgb[-patch:, :patch].reshape(-1, 3),
        rgb[-patch:, -patch:].reshape(-1, 3),
    ), axis=0)
    return np.median(samples, axis=0).astype(np.float32)


def remove_portrait_shadows(image, face_analyzer):
    """Remove neutral-grey cast shadows around ears and jaw without retouching face.

    FaceMesh defines a protected face silhouette. Only low-saturation, smooth
    pixels outside that silhouette and within a narrow head/neck perimeter are
    replaced with the sampled plain background colour. Skin, hair and shirt
    pixels are excluded by colour, texture, position and distance constraints.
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

    # Fill the facial mesh hull, then create a small protected buffer around it.
    face_hull = cv2.convexHull(points)
    face_core = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(face_core, face_hull, 255)
    protect_radius = max(3, int(round(face_w * 0.012)))
    protect_size = protect_radius * 2 + 1
    protect_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (protect_size, protect_size)
    )
    protected = cv2.dilate(face_core, protect_kernel)

    # Build a perimeter band around the ears, jaw and upper neck. The top
    # boundary intentionally excludes the crown and most side hair; the lower
    # boundary stops before the shirt and collar.
    outer_radius = max(8, int(round(face_w * 0.16)))
    outer_size = outer_radius * 2 + 1
    outer_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (outer_size, outer_size)
    )
    expanded = cv2.dilate(face_core, outer_kernel)
    perimeter = (expanded > 0) & (protected == 0)

    roi = np.zeros((height, width), dtype=bool)
    roi_y0 = max(0, int(y0 + 0.38 * face_h))
    roi_y1 = min(height, int(y1 + 0.24 * face_h))
    roi_x0 = max(0, int(x0 - 0.20 * face_w))
    roi_x1 = min(width, int(x1 + 0.20 * face_w))
    roi[roi_y0:roi_y1, roi_x0:roi_x1] = True

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    # Smooth, low-chroma midtones are characteristic of the grey cast-shadow
    # fringe in the supplied passport photos. Reject dark hair, bright white
    # background and textured fabric. Skin has stronger red/yellow chroma.
    mean = cv2.boxFilter(gray, cv2.CV_32F, (9, 9), normalize=True)
    mean_sq = cv2.boxFilter(gray * gray, cv2.CV_32F, (9, 9), normalize=True)
    local_std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    channel_spread = (
        np.maximum.reduce(rgb.astype(np.int16), axis=2) -
        np.minimum.reduce(rgb.astype(np.int16), axis=2)
    )
    neutral_smooth = (
        (saturation <= 58) &
        (value >= 78) & (value <= 232) &
        (channel_spread <= 58) &
        (local_std <= 30.0)
    )

    remove_mask = perimeter & roi & neutral_smooth
    if not np.any(remove_mask):
        return rgba

    background = _background_reference(rgb)
    # Feather by less than one pixel to avoid a hard retouch boundary while
    # fully neutralising the centre of each detected shadow patch.
    alpha = cv2.GaussianBlur(
        remove_mask.astype(np.float32), (0, 0), sigmaX=0.65, sigmaY=0.65
    )
    output = rgb.astype(np.float32)
    output = output * (1.0 - alpha[:, :, None]) + background[None, None, :] * alpha[:, :, None]
    corrected = Image.fromarray(
        np.clip(output, 0, 255).astype(np.uint8), "RGB"
    ).convert("RGBA")
    corrected.putalpha(rgba.getchannel("A"))
    return corrected
