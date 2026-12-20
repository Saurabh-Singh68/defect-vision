import os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel

SIZE = 256
GRID = 32

def prepare(image):
    return np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.float32) / 255.

def classical(image):
    """Multiscale color, gradient and local texture descriptors on a fixed grid."""
    rgb = prepare(image)
    gray = rgb @ np.array([.299, .587, .114], dtype=np.float32)
    channels = [rgb]
    for sigma in (1., 3., 7.):
        smooth = gaussian_filter(gray, sigma)
        dx = sobel(smooth, axis=1) / 8
        dy = sobel(smooth, axis=0) / 8
        variance = np.maximum(gaussian_filter(gray * gray, sigma) - smooth * smooth, 0)
        channels.append(np.stack([smooth, dx, dy, np.hypot(dx, dy), np.sqrt(variance)], axis=-1))
    features = np.concatenate(channels, axis=-1)
    return features.reshape(GRID, SIZE//GRID, GRID, SIZE//GRID, -1).mean(axis=(1,3)).astype(np.float32)

class Extractor:
    def __init__(self, backend="classical", state=None):
        self.backend = backend
        if backend == "resnet18":
            import torch
            from torchvision.models import resnet18, ResNet18_Weights
            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            torch.set_num_threads(int(os.environ.get("DEFECTVISION_THREADS", min(4, os.cpu_count() or 1))))
            net = resnet18(weights=None if state is not None else ResNet18_Weights.DEFAULT)
            self.net = torch.nn.Sequential(*list(net.children())[:6])
            if state is not None:
                self.net.load_state_dict({k: torch.from_numpy(v.copy()) for k,v in state.items()})
            self.net = self.net.eval().to(self.device)
        elif backend != "classical":
            raise ValueError("Unknown backend")

    def __call__(self, image):
        if self.backend == "classical":
            return classical(image)
        torch = self.torch
        import torch.nn.functional as F
        x = torch.from_numpy(prepare(image).transpose(2,0,1).copy()).unsqueeze(0).to(self.device)
        mean = torch.tensor([.485,.456,.406], device=self.device)[None,:,None,None]
        std = torch.tensor([.229,.224,.225], device=self.device)[None,:,None,None]
        x = (x-mean)/std
        with torch.inference_mode():
            maps = []
            for i, layer in enumerate(self.net):
                x = layer(x)
                if i in (4, 5):
                    pooled = F.avg_pool2d(x, 3, stride=1, padding=1)
                    maps.append(F.interpolate(pooled, size=(GRID,GRID), mode="bilinear", align_corners=False))
            x = torch.cat(maps, dim=1)
        return x[0].permute(1,2,0).cpu().numpy().astype(np.float32)


    def state(self):
        if self.backend != "resnet18":
            return {}
        return {"backbone." + k: v.detach().cpu().numpy() for k,v in self.net.state_dict().items()}
