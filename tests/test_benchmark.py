import unittest
import numpy as np
from PIL import Image
from defectvision.benchmark import pixel_histogram, curves

class BenchmarkTests(unittest.TestCase):
    def test_perfect_separation(self):
        heat = np.zeros((32,32), dtype=np.float32)
        heat[8:16,8:16] = 10
        mask = np.zeros((256,256), dtype=np.uint8)
        mask[64:128,64:128] = 255
        p,n,r,c = pixel_histogram(heat, Image.fromarray(mask), 1)
        pixel, pro = curves(p,n,r,c)
        self.assertGreater(pixel, .99)
        self.assertGreater(pro, .99)

    def test_empty_mask_rejected(self):
        p,n,r,c = pixel_histogram(np.zeros((32,32)), Image.new("L",(256,256)), 1)
        with self.assertRaises(ValueError):
            curves(p,n,r,c)

