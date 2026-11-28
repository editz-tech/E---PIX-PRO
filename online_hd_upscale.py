"""Online Topaz precision upscaling through fal.ai.

This module intentionally uses a non-generative precision model and disables
face enhancement. Passport/ID photos should not have facial details invented.
"""
from __future__ import annotations

import os
import time
from io import BytesIO
from urllib.request import Request, urlopen

from PIL import Image


APPLICATION = "topaz/upscale/image/precision"
MODEL = "Low Resolution V2"
UPSCALE_FACTOR = 2.0
MAX_WAIT_SECONDS = 600


def upscale_online(image: Image.Image, api_key: str, progress_callback=None) -> Image.Image:
    """Upload one image to fal.ai, run Topaz precision upscale, and return RGB output."""
    if not api_key or not api_key.strip():
        raise RuntimeError("Online HD needs a fal.ai API key. Configure the HD service first.")

    try:
        import fal_client
    except ImportError as exc:
        raise RuntimeError(
            "The online HD service is not installed. Reinstall E-PIX PRO with its latest build."
        ) from exc

    os.environ["FAL_KEY"] = api_key.strip()

    def report(percent: int, message: str) -> None:
        if progress_callback is not None:
            progress_callback(max(0, min(100, int(percent))), message)

    report(5, "Uploading photo to secure cloud processing…")
    source = image.convert("RGB")
    image_url = fal_client.upload_image(source, format="png")
    if not isinstance(image_url, str) or not image_url.startswith(("https://", "http://")):
        raise RuntimeError("The online HD provider did not return a valid upload URL.")

    report(15, "Photo uploaded • submitting to Topaz AI…")

    def on_queue_update(update) -> None:
        state = getattr(update, "status", None)
        if state is None:
            state = type(update).__name__
        state = str(state).upper()
        if "QUEUE" in state:
            position = getattr(update, "position", None)
            suffix = f" • queue position {position}" if position is not None else ""
            report(25, "Waiting for cloud AI" + suffix)
        elif "PROGRESS" in state or "INPROGRESS" in state:
            report(60, "Topaz AI enhancing photo online…")
        elif "COMPLET" in state:
            report(90, "Topaz AI finished • downloading result…")
        else:
            report(35, "Cloud AI request accepted…")

    try:
        result = fal_client.subscribe(
            APPLICATION,
            arguments={
                "image_url": image_url,
                "model": MODEL,
                "upscale_factor": UPSCALE_FACTOR,
                "output_format": "png",
                "subject_detection": "All",
                "face_enhancement": False,
            },
            with_logs=True,
            interval=1.5,
            on_queue_update=on_queue_update,
            client_timeout=MAX_WAIT_SECONDS,
        )
    except Exception as exc:
        message = str(exc).strip() or type(exc).__name__
        raise RuntimeError(f"Online Topaz HD request failed: {message}") from exc

    output = result.get("image") if isinstance(result, dict) else None
    output_url = output.get("url") if isinstance(output, dict) else None
    if not isinstance(output_url, str) or not output_url.startswith("https://"):
        raise RuntimeError("Topaz AI completed without returning a valid enhanced image.")

    report(94, "Downloading enhanced photo…")
    request = Request(output_url, headers={"User-Agent": "E-PIX-PRO/Online-HD"})
    with urlopen(request, timeout=120) as response:
        data = response.read()

    if not data:
        raise RuntimeError("The online HD provider returned an empty image.")

    try:
        with Image.open(BytesIO(data)) as opened:
            opened.verify()
        with Image.open(BytesIO(data)) as opened:
            enhanced = opened.convert("RGB")
    except Exception as exc:
        raise RuntimeError("The online HD provider returned an invalid image file.") from exc

    if enhanced.width < source.width or enhanced.height < source.height:
        raise RuntimeError(
            "The online HD result is smaller than the source image; original photo was not replaced."
        )

    report(100, f"Online HD complete • {enhanced.width} × {enhanced.height}")
    return enhanced
