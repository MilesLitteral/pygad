import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from dag_run import build_image_dag


class ImagePipelineTests(unittest.TestCase):
    def test_fft_cached_and_prediction_varies(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "target.png"
            Image.fromarray(np.arange(64, dtype=np.uint8).reshape(8, 8)).save(path)
            g = build_image_dag(path)
            a = g.evaluate("render", inputs={"prediction": 0.25})
            b = g.evaluate("render", inputs={"prediction": 0.75})
            self.assertFalse(np.array_equal(a, b))
            self.assertEqual(g.stats()["spectrum"]["executions"], 1)
            self.assertEqual(g.stats()["render"]["executions"], 2)

    def test_constant_image_safe(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "target.png"
            Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(path)
            g = build_image_dag(path)
            result = g.evaluate("render", inputs={"prediction": 1})
            self.assertTrue(np.isfinite(result).all())


if __name__ == "__main__":
    unittest.main()
