from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

def generate(root, count=80, seed=42):
    root = Path(root)
    rng = np.random.default_rng(seed)
    for split, total, defective in [("train/normal", count, False), ("test/normal", 20, False), ("test/defect", 20, True)]:
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(total):
            y, x = np.mgrid[:256,:256]
            texture = 125 + 11*np.sin(x*.35) + 5*np.sin(y*.15 + x*.08)
            texture += rng.normal(0, 3, (256,256)) + rng.normal(0, 2)
            rgb = np.stack([texture*.91, texture*.99, texture*1.06], axis=-1)
            image = Image.fromarray(np.uint8(np.clip(rgb,0,255)))
            mask = Image.new("L", image.size)
            if defective:
                draw, m = ImageDraw.Draw(image), ImageDraw.Draw(mask)
                a,b = int(rng.integers(35,170)), int(rng.integers(35,170))
                if i % 2:
                    box = (a,b,a+int(rng.integers(18,45)),b+int(rng.integers(18,45)))
                    draw.ellipse(box, fill=(45,38,32))
                    m.ellipse(box, fill=255)
                else:
                    points = [(a,b),(a+15,b+8),(a+32,b+4),(a+55,b+19)]
                    draw.line(points, fill=(220,220,210), width=5)
                    m.line(points, fill=255, width=5)
                masks = root / "masks"
                masks.mkdir(exist_ok=True)
                mask.save(masks / f"{i:04}.png")
            image.save(folder / f"{i:04}.png")

