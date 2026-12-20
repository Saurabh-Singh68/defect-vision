from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, label, find_objects
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from .features import Extractor, GRID

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

def images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in EXTENSIONS)

class Detector:
    def __init__(self, backend, mean, scale, components, variance, bank, threshold, state=None):
        self.backend = backend
        self.mean, self.scale = mean, scale
        self.components, self.variance = components, variance
        self.bank, self.threshold = bank, float(threshold)
        self.extractor = Extractor(backend, state)
        self.tree = cKDTree(bank)

    def project(self, features):
        x = (features.reshape(-1, features.shape[-1]) - self.mean) / self.scale
        return ((x @ self.components.T) / self.variance).astype(np.float32)

    def predict(self, image):
        features = self.extractor(image)
        projected = self.project(features)
        distances, _ = self.tree.query(projected, k=1, workers=1)
        heat = gaussian_filter(distances.reshape(GRID, GRID), 0.8)
        # Top 1% mean is more stable than a single extreme patch.
        score = float(np.sort(heat.ravel())[-11:].mean())
        mask = heat > self.threshold
        labels, count = label(mask)
        regions = []
        for sl in find_objects(labels):
            if sl is None: continue
            y, x = sl
            regions.append([x.start/GRID, y.start/GRID, x.stop/GRID, y.stop/GRID])
        return {"score": score, "threshold": self.threshold, "defect": score > self.threshold,
                "regions": regions, "heatmap": heat}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, backend=self.backend, mean=self.mean, scale=self.scale,
                            components=self.components, variance=self.variance,
                            bank=self.bank, threshold=self.threshold, **self.extractor.state())

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            state = {k.removeprefix("backbone."): f[k] for k in f.files if k.startswith("backbone.")}
            return cls(str(f["backend"]), f["mean"], f["scale"], f["components"],
                       f["variance"], f["bank"], float(f["threshold"]), state or None)

def train(folder, output, backend="classical", bank_size=4096, seed=42):
    paths = images(folder)
    if len(paths) < 4:
        raise ValueError("At least four normal images are required.")
    rng = np.random.default_rng(seed)
    rng.shuffle(paths)
    nval = max(1, len(paths)//5)
    extractor = Extractor(backend)
    def extract(path):
        with Image.open(path) as image:
            return extractor(image).reshape(GRID*GRID, -1)
    # Cap training descriptors for bounded memory.
    # Keep a uniform random sample of patches without retaining the full dataset.
    features = None
    priorities = None
    for path in paths[nval:]:
        patches = extract(path)
        keys = rng.random(len(patches))
        features = patches if features is None else np.concatenate((features, patches))
        priorities = keys if priorities is None else np.concatenate((priorities, keys))
        if len(features) > 50000:
            keep = np.argpartition(priorities, 49999)[:50000]
            features, priorities = features[keep], priorities[keep]
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-4)
    normalized = (features-mean)/scale
    pca = PCA(n_components=min(16, normalized.shape[1], len(normalized)), random_state=seed)
    pca.fit(normalized)
    # Centering from PCA is numerically near zero; fold it into the saved mean.
    mean = mean + pca.mean_ * scale
    variance = np.sqrt(np.maximum(pca.explained_variance_, 0.05))
    projected = (((features-mean)/scale) @ pca.components_.T / variance).astype(np.float32)
    bank = projected[rng.choice(len(projected), min(bank_size, len(projected)), replace=False)]
    model = Detector(backend, mean, scale, pca.components_, variance, bank, 0)
    scores = []
    for p in paths[:nval]:
        with Image.open(p) as image:
            scores.append(model.predict(image)["score"])
    model.threshold = max(float(np.quantile(scores, .95) * 1.10), 1e-6)
    model.save(output)
    return {"training_images": len(paths)-nval, "calibration_images": nval,
            "threshold": model.threshold, "bank_size": len(bank)}

