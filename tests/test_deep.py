import importlib.util
import unittest
from pathlib import Path
from PIL import Image

@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"), "PyTorch optional")
class DeepModelTests(unittest.TestCase):
    def test_bundled_model_loads_without_download(self):
        from defectvision.model import Detector
        model = Detector.load(Path(__file__).resolve().parents[1] / "artifacts/model.npz")
        self.assertEqual(model.backend, "resnet18")
        self.assertIsInstance(model.predict(Image.new("RGB", (256,256)))["defect"], bool)
