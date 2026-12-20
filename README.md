# Defect Vision 2.0

Industrial visual anomaly detection with a pretrained ResNet-18, a normal-patch memory bank, a live inspection console and reproducible MVTec AD evaluation.

## Start

Python 3.10–3.13 recommended. From the extracted project directory in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m defectvision serve
```

Open http://127.0.0.1:8000. Choose an example, upload an image or start the camera. Camera access requires localhost or HTTPS and browser permission. The bundled default model is trained on synthetic textures and contains its neural weights for offline inference.

For a lightweight installation, install only `requirements.txt` and run `python -m defectvision serve --model artifacts/classical-demo.npz`.

## Real industrial example

The included bottle model and example images use MVTec AD material for **noncommercial use**. See the attribution and license below.

```powershell
.\.venv\Scripts\python -m defectvision serve --model artifacts/mvtec-bottle-resnet18.npz --samples examples/mvtec-bottle
```

The console supports image uploads, example selection, camera frames, heatmaps, region outlines and per-frame processing times. The local server receives camera frames for inference.

## Measured results

MVTec AD bottle, 209 normal training images and 83 test images. Training reserves 41 normal images for threshold calibration. The test split is used only for evaluation.

| Metric | ResNet-18 | Classical baseline |
|---|---:|---:|
| Image AUROC | 100.0% | 84.0% |
| Pixel AUROC, binned | 98.1% | 81.5% |
| AUPRO at FPR ≤ 0.30, binned | 95.2% | 58.1% |
| F1 at calibrated threshold | 99.2% | 61.5% |

The neural model measured approximately 38 ms median and 44 ms p95 per image on the tested Windows CPU with four PyTorch threads. Timings cover model prediction, excluding browser transport and rendering. Results cover one category and one machine. Reports with per-image scores, model hashes and runtime information are in `artifacts/mvtec-bottle-*.json`.

## Architecture

1. Resize input to 256 × 256 and normalize using ImageNet statistics.
2. Extract frozen ResNet-18 layer 1 and layer 2 features and pool them onto a 32 × 32 grid.
3. Standardize normal patches, fit a whitened PCA projection and sample a 4,096-patch memory bank.
4. Query nearest normal patches with a KD-tree and smooth the distances.
5. Average the highest 1% of patch scores. Calibrate the threshold using the 95th percentile of held-out normal scores multiplied by 1.10.

The classical backend uses multiscale texture and gradient descriptors. This project uses a patch-memory approach inspired by PatchCore. It does not implement the full published PatchCore algorithm.

## Train on your images

Place normal images in a folder. Use consistent camera positioning and lighting. At least four images are required, with more representative samples recommended.

```powershell
.\.venv\Scripts\python -m defectvision train --normal my-data/train/normal --model artifacts/product.npz --backend resnet18
.\.venv\Scripts\python -m defectvision serve --model artifacts/product.npz
.\.venv\Scripts\python -m defectvision inspect --model artifacts/product.npz --image path/to/image.png
```

Training downloads official torchvision ResNet-18 weights on first use. The saved model embeds the feature extractor weights. CUDA is selected when available. Install a compatible PyTorch CUDA build for GPU use. Set `DEFECTVISION_THREADS` to control CPU threads.

For a synthetic smoke test, generate data with `python -m defectvision generate`. Evaluate folders containing `normal` and `defect` subdirectories using `python -m defectvision evaluate --model artifacts/product.npz --test my-data/test`.

## Reproduce the MVTec benchmark

Obtain MVTec AD from the [official dataset page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad). Extract the bottle category so it contains `train/good`, `test/good`, defect test folders and `ground_truth`.

```powershell
.\.venv\Scripts\python -m defectvision train --normal path/to/bottle/train/good --model artifacts/bottle.npz --backend resnet18
.\.venv\Scripts\python -m defectvision.benchmark --root path/to/bottle --model artifacts/bottle.npz --report artifacts/bottle-report.json
```

Pixel metrics use masks resized to 256 × 256, 4,096 score bins and connected regions weighted equally for PRO. These are approximate metrics. Use the official MVTec evaluation code for formal comparisons. The benchmark evaluates each category separately.

## Docker

```powershell
docker build -t defect-vision .
docker run --rm -p 127.0.0.1:8000:8000 defect-vision
```

The default image installs CPU PyTorch. For the lightweight baseline, use `docker build -f Dockerfile.light -t defect-vision-light .`. Docker builds were not verified in the development environment.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The neural model test runs when PyTorch and torchvision are installed. CI runs the lightweight tests on every push and pull request.

## Limitations and deployment

The model is sensitive to alignment, illumination and changes in product appearance. Small defects may disappear during resizing. Validate thresholds and false alarms on independent production data. Camera throughput depends on hardware, network and browser. The built-in HTTP server has no authentication and is intended for local development. Add authentication, TLS, request limits and operational monitoring before exposing a service to a network.

## Attribution and licenses

MVTec AD is provided by MVTec Software GmbH under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The bottle example images were resized from the test split. The bottle model was fitted using the training split. These materials are supplied for noncommercial research and portfolio use. Review the [MVTec terms](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) before use or redistribution.

The pretrained ResNet-18 weights are from [torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html). Review upstream weight and dataset terms for your intended use.

