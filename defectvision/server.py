import base64
import io
import json
import mimetypes
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
from PIL import Image

def overlay_png(heat, threshold):
    strength = np.clip(heat / max(threshold * 1.5, 1e-6), 0, 1)
    rgba = np.zeros((*heat.shape, 4), dtype=np.uint8)
    rgba[...,0] = 255
    rgba[...,1] = (255 * (1-strength)).astype(np.uint8)
    rgba[...,3] = (200 * strength**2).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def serve(model, host="127.0.0.1", port=8000, samples=None):
    page = (Path(__file__).parent / "index.html").read_bytes()
    sample_dir = Path(samples) if samples else Path(__file__).parent / "samples"
    if not sample_dir.is_dir():
        raise ValueError("Sample directory does not exist")
    sample_files = sorted(p for p in sample_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
    lock = threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, content, mime):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path == "/":
                self.send(200, page, "text/html; charset=utf-8")
            elif self.path == "/health":
                self.send(200, json.dumps({"status":"ready", "backend":model.backend, "threshold":model.threshold}).encode(), "application/json")
            elif self.path == "/samples":
                self.send(200, json.dumps([p.stem for p in sample_files]).encode(), "application/json")
            elif self.path.startswith("/sample/"):
                try:
                    index = int(self.path.removeprefix("/sample/"))
                    if not 0 <= index < len(sample_files): raise ValueError()
                    path = sample_files[index]
                    self.send(200, path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream")
                except (ValueError, OSError):
                    self.send(404, b"Not found", "text/plain")
            else:
                self.send(404, b"Not found", "text/plain")

        def do_POST(self):
            if self.path != "/predict":
                self.send(404, b"Not found", "text/plain")
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 8_000_000:
                    raise ValueError("Image must be under 8 MB")
                raw = self.rfile.read(size)
                with Image.open(io.BytesIO(raw)) as image:
                    if image.width * image.height > 20_000_000:
                        raise ValueError("Image dimensions too large")
                    image.load()
                    import time
                    start = time.perf_counter()
                    with lock:
                        result = model.predict(image)
                result["heatmap"] = overlay_png(result["heatmap"], model.threshold)
                result["latency_ms"] = round((time.perf_counter()-start)*1000, 1)
                self.send(200, json.dumps(result).encode(), "application/json")
            except Exception as exc:
                self.send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Inspection console: http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()

