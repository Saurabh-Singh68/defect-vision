"""Evaluate one MVTec AD category with bounded-memory pixel histograms."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, auc
from .model import Detector, images

BINS = 4096
RESOLUTION = 256

def pixel_histogram(heat, mask, threshold):
    heat = np.asarray(Image.fromarray(heat.astype(np.float32)).resize(
        (RESOLUTION, RESOLUTION), Image.Resampling.BILINEAR))
    mask = np.asarray(mask.convert("L").resize((RESOLUTION, RESOLUTION), Image.Resampling.NEAREST)) > 0
    # Monotonic transform permits fixed bins for scores of arbitrary magnitude.
    values = np.clip(heat / (heat + max(threshold, 1e-8)), 0, 1)
    index = np.minimum((values * BINS).astype(np.int32), BINS-1)
    positive = np.bincount(index[mask], minlength=BINS).astype(float)
    negative = np.bincount(index[~mask], minlength=BINS).astype(float)
    components, n = label(mask)
    region = np.zeros(BINS)
    if n:
        sizes = np.bincount(components.ravel())
        weights = np.zeros_like(components, dtype=float)
        weights[mask] = 1.0 / sizes[components[mask]]
        region = np.bincount(index[mask], weights=weights[mask], minlength=BINS)
    return positive, negative, region, n

def curves(pos, neg, region, count):
    if pos.sum() == 0 or neg.sum() == 0 or count == 0:
        raise ValueError("Pixel metrics require both defect and background pixels")
    fpr = np.r_[0., np.cumsum(neg[::-1])/neg.sum()]
    tpr = np.r_[0., np.cumsum(pos[::-1])/pos.sum()]
    pro = np.r_[0., np.cumsum(region[::-1])/count]
    limit = .30
    keep = fpr < limit
    x = np.r_[fpr[keep], limit]
    y = np.r_[pro[keep], np.interp(limit, fpr, pro)]
    return float(auc(fpr, tpr)), float(auc(x,y)/limit)

def evaluate(model_path, root, warmup=3):
    root = Path(root)
    model = Detector.load(model_path)
    entries = []
    for folder in sorted((root/"test").iterdir()):
        if folder.is_dir():
            entries.extend((p, folder.name) for p in images(folder))
    if not entries or len({kind == "good" for _,kind in entries}) != 2:
        raise ValueError("Expected test/good and at least one defect directory")
    for _ in range(warmup):
        with Image.open(entries[0][0]) as im:
            model.predict(im)
    pos, neg, region = (np.zeros(BINS) for _ in range(3))
    regions = 0
    y, scores, latency, records = [], [], [], []
    for path, kind in entries:
        with Image.open(path) as im:
            start = time.perf_counter()
            result = model.predict(im)
            latency.append((time.perf_counter()-start)*1000)
            if kind == "good":
                mask = Image.new("L", im.size, 0)
            else:
                mask_path = root/"ground_truth"/kind/(path.stem + "_mask.png")
                if not mask_path.exists():
                    raise FileNotFoundError(mask_path)
                with Image.open(mask_path) as m:
                    mask = m.convert("L")
        a,b,c,n = pixel_histogram(result["heatmap"], mask, model.threshold)
        pos += a
        neg += b
        region += c
        regions += n
        y.append(int(kind != "good"))
        scores.append(result["score"])
        records.append({"path": str(path.relative_to(root)), "label": kind,
                        "score": result["score"], "latency_ms": latency[-1]})
    pixel_auc, pro_auc = curves(pos, neg, region, regions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, np.asarray(scores)>model.threshold, average="binary", zero_division=0)
    return {
        "category": root.name, "backend": model.backend, "images": len(y),
        "image_auroc": float(roc_auc_score(y, scores)),
        "pixel_auroc_binned": pixel_auc, "aupro_0_30_binned": pro_auc,
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "threshold": model.threshold,
        "latency_ms_p50": float(np.percentile(latency,50)),
        "latency_ms_p95": float(np.percentile(latency,95)),
        "pixel_resolution": RESOLUTION, "histogram_bins": BINS,
        "warmup": warmup, "platform": platform.platform(),
        "python": platform.python_version(), "processor": platform.processor(),
        "numpy": np.__version__, "device": getattr(model.extractor, "device", "cpu"),
        "torch_threads": model.extractor.torch.get_num_threads() if model.backend == "resnet18" else None,
        "model_sha256": hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
        "records": records
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="Extracted MVTec category directory")
    p.add_argument("--model", required=True)
    p.add_argument("--report", default="artifacts/benchmark.json")
    p.add_argument("--warmup", type=int, default=3)
    a = p.parse_args()
    if a.warmup < 0:
        p.error("warmup must be nonnegative")
    report = evaluate(a.model, a.root, a.warmup)
    path = Path(a.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "records"}, indent=2))

if __name__ == "__main__":
    main()

