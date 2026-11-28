import unittest

import numpy as np
from PIL import Image

from hd_super_resolution import RealESRGANUpscaler


class FakeSession:
    def get_inputs(self):
        return [type("TensorInfo", (), {"name": "input"})()]

    def get_outputs(self):
        return [type("TensorInfo", (), {"name": "output"})()]

    def run(self, output_names, inputs):
        source = inputs["input"][0].transpose(1, 2, 0)
        enlarged = np.repeat(np.repeat(source, 4, axis=0), 4, axis=1)
        return [enlarged.transpose(2, 0, 1)[None, ...]]


class RealESRGANTilingTests(unittest.TestCase):
    def test_overlapping_tiles_cover_entire_image_and_return_four_x(self):
        engine = RealESRGANUpscaler.__new__(RealESRGANUpscaler)
        engine.session = FakeSession()
        engine.input_name = "input"
        engine.output_name = "output"
        image = Image.fromarray(
            np.full((245, 301, 3), (30, 120, 210), dtype=np.uint8), "RGB"
        )
        result = engine.upscale(image)
        self.assertEqual(result.size, (301 * 4, 245 * 4))
        pixels = np.asarray(result)
        self.assertTrue(np.all(pixels[:, :, 0] == 30))
        self.assertTrue(np.all(pixels[:, :, 1] == 120))
        self.assertTrue(np.all(pixels[:, :, 2] == 210))

    def test_small_image_uses_single_tile(self):
        engine = RealESRGANUpscaler.__new__(RealESRGANUpscaler)
        engine.session = FakeSession()
        engine.input_name = "input"
        engine.output_name = "output"
        result = engine.upscale(Image.new("RGB", (32, 48), "white"))
        self.assertEqual(result.size, (128, 192))


if __name__ == "__main__":
    unittest.main()
