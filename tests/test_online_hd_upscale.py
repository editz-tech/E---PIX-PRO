import io
import sys
import types
import unittest
from unittest.mock import patch

from PIL import Image

from online_hd_upscale import MODEL, UPSCALE_FACTOR, upscale_online


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class OnlineHDTests(unittest.TestCase):
    def test_uses_topaz_precision_and_disables_face_enhancement(self):
        source = Image.new("RGB", (20, 30), (40, 90, 130))
        output_bytes = png_bytes(Image.new("RGB", (40, 60), (40, 90, 130)))
        fake = types.SimpleNamespace(
            upload_image=lambda image, format: "https://fal.media/uploaded.png",
            subscribe=lambda application, **kwargs: {
                "image": {"url": "https://fal.media/result.png"}
            },
        )
        captured = {}

        def fake_subscribe(application, **kwargs):
            captured["application"] = application
            captured["arguments"] = kwargs["arguments"]
            return {"image": {"url": "https://fal.media/result.png"}}

        fake.subscribe = fake_subscribe
        with patch.dict(sys.modules, {"fal_client": fake}), patch(
            "online_hd_upscale.urlopen", return_value=FakeResponse(output_bytes)
        ):
            result = upscale_online(source, "test-secret")

        self.assertEqual(result.size, (40, 60))
        self.assertEqual(captured["application"], "topaz/upscale/image/precision")
        self.assertEqual(captured["arguments"]["model"], MODEL)
        self.assertEqual(captured["arguments"]["upscale_factor"], UPSCALE_FACTOR)
        self.assertIs(captured["arguments"]["face_enhancement"], False)
        self.assertEqual(captured["arguments"]["output_format"], "png")

    def test_rejects_missing_api_key(self):
        with self.assertRaisesRegex(RuntimeError, "fal.ai API key"):
            upscale_online(Image.new("RGB", (10, 10)), "")

    def test_rejects_result_smaller_than_source(self):
        source = Image.new("RGB", (40, 60), "white")
        output_bytes = png_bytes(Image.new("RGB", (20, 30), "white"))
        fake = types.SimpleNamespace(
            upload_image=lambda image, format: "https://fal.media/uploaded.png",
            subscribe=lambda application, **kwargs: {
                "image": {"url": "https://fal.media/result.png"}
            },
        )
        with patch.dict(sys.modules, {"fal_client": fake}), patch(
            "online_hd_upscale.urlopen", return_value=FakeResponse(output_bytes)
        ):
            with self.assertRaisesRegex(RuntimeError, "smaller than the source"):
                upscale_online(source, "test-secret")


if __name__ == "__main__":
    unittest.main()
