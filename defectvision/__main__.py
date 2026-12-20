import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
from .model import Detector, train, images
from .synthetic import generate

def main():
    p = argparse.ArgumentParser(description="Industrial visual anomaly inspection")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("generate")
    s.add_argument("--data", default="data/synthetic")
    s = sub.add_parser("train")
    s.add_argument("--normal", required=True)
    s.add_argument("--model", default="artifacts/model.npz")
    s.add_argument("--backend", choices=["classical","resnet18"], default="resnet18")
    s.add_argument("--bank-size", type=int, default=4096)
    s = sub.add_parser("serve")
    s.add_argument("--model", default="artifacts/model.npz")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--samples", help="Directory of example images for the console")
    s = sub.add_parser("evaluate")
    s.add_argument("--model", default="artifacts/model.npz")
    s.add_argument("--test", required=True)
    s = sub.add_parser("inspect")
    s.add_argument("--model", default="artifacts/model.npz")
    s.add_argument("--image", required=True)
    a = p.parse_args()
    if a.command == "generate":
        generate(a.data)
        print("Generated dataset:", a.data)
    elif a.command == "train":
        if a.bank_size < 1: p.error("--bank-size must be positive")
        print(json.dumps(train(a.normal, a.model, a.backend, a.bank_size), indent=2))
    else:
        model = Detector.load(a.model)
        if a.command == "serve":
            from .server import serve
            serve(model, a.host, a.port, a.samples)
        elif a.command == "inspect":
            with Image.open(a.image) as im: r = model.predict(im)
            del r["heatmap"]
            print(json.dumps(r, indent=2))
        elif a.command == "evaluate":
            y, scores = [], []
            for name, label in [("normal", 0), ("defect", 1)]:
                paths = images(Path(a.test)/name)
                if not paths: p.error(f"No images in {name}")
                for path in paths:
                    with Image.open(path) as im: r = model.predict(im)
                    y.append(label)
                    scores.append(r["score"])
            predicted = np.asarray(scores) > model.threshold
            precision, recall, f1, _ = precision_recall_fscore_support(y, predicted, average="binary", zero_division=0)
            print(json.dumps(dict(images=len(y), image_auroc=roc_auc_score(y,scores),
                                  precision=precision, recall=recall, f1=f1,
                                  threshold=model.threshold), indent=2))

if __name__ == "__main__":
    main()

