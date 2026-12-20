import tempfile
import unittest
from pathlib import Path
from PIL import Image
import numpy as np
from defectvision.model import train, Detector
from defectvision.features import classical, GRID

class DetectorTests(unittest.TestCase):
    def test_features(self):
        image = Image.new("RGB", (320, 200), (100, 120, 140))
        f = classical(image)
        self.assertEqual(f.shape[:2], (GRID, GRID))
        self.assertTrue(np.isfinite(f).all())

    def test_train_save_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            normals = root / "normal"
            normals.mkdir()
            rng = np.random.default_rng(4)
            for i in range(6):
                a = np.uint8(np.clip(rng.normal(120, 4, (256,256,3)), 0, 255))
                Image.fromarray(a).save(normals / f"{i}.png")
            path = root / "model.npz"
            train(normals, path, bank_size=512)
            detector = Detector.load(path)
            result = detector.predict(Image.open(normals / "0.png"))
            self.assertEqual(result["heatmap"].shape, (GRID, GRID))
            self.assertGreater(detector.threshold, 0)
            self.assertTrue(np.isfinite(result["score"]))

if __name__ == "__main__":
    unittest.main()

