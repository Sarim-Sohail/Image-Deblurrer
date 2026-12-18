"""Lightweight local web viewer & live MIMO-UNet deblurring demo (Material 3 Dark UI).

Works out of the box to inspect bundled sample before/after pairs with an interactive
wipe slider, and runs live MIMO-UNet inference on uploaded photos when PyTorch is installed.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from PIL import Image

from metrics import sharpness_report

SAMPLE_DIR = Path(__file__).resolve().parent / "sample"

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Image Deblurrer | MIMO-UNet</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Roboto+Mono:wght@400;500;600&family=Roboto:wght@400;500;700&display=swap" rel="stylesheet" />
  <style>
    :root {
      --bg: #131314;
      --surface: #1e1f20;
      --surface-2: #282a2c;
      --outline: #3c4043;
      --text: #e3e3e3;
      --muted: #c4c7c5;
      --dim: #8e918f;
      --primary: #8ab4f8;
      --primary-container: #0842a0;
      --on-primary-container: #d3e3fd;
      --success: #81c995;
      --success-container: #0f5223;
      --error: #f28b82;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: var(--bg);
      color: var(--text);
      font-family: 'Roboto', -apple-system, BlinkMacSystemFont, sans-serif;
      font-size: 13.5px;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
    }
    header {
      height: 56px;
      padding: 0 20px;
      background: var(--surface);
      border-bottom: 1px solid var(--outline);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .brand { display: flex; align-items: center; gap: 10px; font-weight: 500; font-size: 15px; }
    .badge {
      font-family: 'Roboto Mono', monospace;
      font-size: 11px;
      padding: 3px 8px;
      border-radius: 6px;
      background: var(--primary-container);
      color: var(--on-primary-container);
    }
    .status-pill {
      font-family: 'Roboto Mono', monospace;
      font-size: 11.5px;
      padding: 4px 10px;
      border-radius: 999px;
      background: var(--surface-2);
      border: 1px solid var(--outline);
      color: var(--muted);
    }
    main {
      flex: 1;
      display: grid;
      grid-template-columns: 1fr 330px;
      min-height: 0;
    }
    .viewer-col {
      padding: 20px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 14px;
    }
    .compare-stage {
      position: relative;
      width: 100%;
      max-width: 980px;
      aspect-ratio: 16 / 9;
      background: #0b0c0d;
      border: 1px solid var(--outline);
      border-radius: 12px;
      overflow: hidden;
      user-select: none;
      cursor: ew-resize;
    }
    .compare-stage img {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      object-fit: contain;
      pointer-events: none;
    }
    #img-after-wrap {
      position: absolute;
      inset: 0;
      clip-path: inset(0 0 0 50%);
    }
    .divider {
      position: absolute;
      top: 0;
      bottom: 0;
      left: 50%;
      width: 2px;
      background: var(--primary);
      pointer-events: none;
    }
    .handle {
      position: absolute;
      top: 50%;
      left: 50%;
      transform: translate(-50%, -50%);
      width: 34px;
      height: 34px;
      border-radius: 999px;
      background: var(--primary);
      color: #062e6f;
      display: grid;
      place-items: center;
      font-weight: 700;
      font-size: 13px;
      box-shadow: 0 2px 10px rgba(0, 0, 0, 0.45);
      pointer-events: none;
    }
    .corner-tag {
      position: absolute;
      top: 12px;
      padding: 4px 10px;
      border-radius: 6px;
      background: rgba(19, 19, 20, 0.85);
      border: 1px solid var(--outline);
      font-size: 11.5px;
      font-weight: 500;
      pointer-events: none;
    }
    .corner-tag.left { left: 12px; color: var(--error); }
    .corner-tag.right { right: 12px; color: var(--success); }
    .slider-row {
      width: 100%;
      max-width: 980px;
      display: flex;
      align-items: center;
      gap: 12px;
      color: var(--muted);
      font-size: 12px;
    }
    .slider-row input { flex: 1; accent-color: var(--primary); }
    aside {
      background: var(--surface);
      border-left: 1px solid var(--outline);
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 16px;
      overflow-y: auto;
    }
    .section-title {
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      margin-bottom: 8px;
    }
    .card {
      background: var(--surface-2);
      border: 1px solid var(--outline);
      border-radius: 10px;
      padding: 12px;
    }
    .metrics { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .metric {
      background: var(--bg);
      border: 1px solid var(--outline);
      border-radius: 8px;
      padding: 9px 10px;
    }
    .metric-label { font-size: 11px; color: var(--dim); display: block; margin-bottom: 3px; }
    .metric-val { font-family: 'Roboto Mono', monospace; font-size: 15px; font-weight: 600; }
    .metric-val.good { color: var(--success); }
    .sample-list { display: flex; flex-direction: column; gap: 6px; }
    .sample-btn {
      text-align: left;
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--outline);
      border-radius: 8px;
      padding: 8px 10px;
      cursor: pointer;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-family: 'Roboto Mono', monospace;
      font-size: 11.5px;
    }
    .sample-btn:hover { background: var(--surface-2); }
    .sample-btn.active {
      background: var(--primary-container);
      border-color: var(--primary);
      color: var(--on-primary-container);
    }
    .upload-box {
      border: 1px dashed var(--outline);
      border-radius: 10px;
      padding: 14px;
      text-align: center;
      display: flex;
      flex-direction: column;
      gap: 8px;
      background: var(--bg);
    }
    .btn {
      height: 36px;
      border-radius: 8px;
      border: none;
      background: var(--primary);
      color: #062e6f;
      font-family: 'Roboto', sans-serif;
      font-weight: 500;
      font-size: 13px;
      cursor: pointer;
    }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .hint { font-size: 11.5px; color: var(--dim); line-height: 1.45; }
    @media (max-width: 900px) {
      main { grid-template-columns: 1fr; }
      aside { border-left: none; border-top: 1px solid var(--outline); }
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span>Image Deblurrer</span>
      <span class="badge">MIMO-UNet</span>
    </div>
    <div id="engine-status" class="status-pill">Loading...</div>
  </header>

  <main>
    <section class="viewer-col">
      <div id="stage" class="compare-stage">
        <img id="img-before" alt="Blurry input" />
        <div id="img-after-wrap">
          <img id="img-after" alt="Deblurred output" />
        </div>
        <div id="divider" class="divider"></div>
        <div id="handle" class="handle">&harr;</div>
        <span class="corner-tag left">Input (Blurry)</span>
        <span class="corner-tag right">MIMO-UNet Output</span>
      </div>
      <div class="slider-row">
        <span>Before</span>
        <input id="wipe" type="range" min="0" max="100" value="50" />
        <span>After</span>
      </div>
    </section>

    <aside>
      <div>
        <div class="section-title">Sharpness Metrics</div>
        <div class="metrics">
          <div class="metric">
            <span class="metric-label">Laplacian Gain</span>
            <span id="m-lap" class="metric-val good">-</span>
          </div>
          <div class="metric">
            <span class="metric-label">Tenengrad Gain</span>
            <span id="m-ten" class="metric-val good">-</span>
          </div>
          <div class="metric">
            <span class="metric-label">Input Variance</span>
            <span id="m-blur" class="metric-val">-</span>
          </div>
          <div class="metric">
            <span class="metric-label">Output Variance</span>
            <span id="m-sharp" class="metric-val">-</span>
          </div>
        </div>
      </div>

      <div>
        <div class="section-title">Live Inference</div>
        <div class="upload-box">
          <input id="file-input" type="file" accept="image/*" hidden />
          <button id="upload-btn" class="btn">Upload &amp; Deblur Image</button>
          <p id="upload-hint" class="hint">Uses MIMO-UNet.pkl with automatic padding and tiled blending.</p>
        </div>
      </div>

      <div>
        <div class="section-title">Bundled GoPro Samples</div>
        <div id="sample-list" class="sample-list"></div>
      </div>
    </aside>
  </main>

  <script>
    const stage = document.getElementById('stage');
    const wipe = document.getElementById('wipe');
    const afterWrap = document.getElementById('img-after-wrap');
    const divider = document.getElementById('divider');
    const handle = document.getElementById('handle');
    const imgBefore = document.getElementById('img-before');
    const imgAfter = document.getElementById('img-after');
    const sampleList = document.getElementById('sample-list');
    const statusPill = document.getElementById('engine-status');
    const uploadBtn = document.getElementById('upload-btn');
    const fileInput = document.getElementById('file-input');
    const uploadHint = document.getElementById('upload-hint');

    function setSplit(pct) {
      const clamped = Math.max(0, Math.min(100, pct));
      wipe.value = clamped;
      afterWrap.style.clipPath = `inset(0 0 0 ${clamped}%)`;
      divider.style.left = `${clamped}%`;
      handle.style.left = `${clamped}%`;
    }

    wipe.addEventListener('input', () => setSplit(Number(wipe.value)));

    let dragging = false;
    function updateFromClientX(cx) {
      const rect = stage.getBoundingClientRect();
      setSplit(((cx - rect.left) / rect.width) * 100);
    }
    stage.addEventListener('pointerdown', (e) => { dragging = true; updateFromClientX(e.clientX); });
    window.addEventListener('pointermove', (e) => { if (dragging) updateFromClientX(e.clientX); });
    window.addEventListener('pointerup', () => { dragging = false; });

    function showMetrics(m) {
      document.getElementById('m-lap').textContent = `${m.laplacian_gain.toFixed(2)}x`;
      document.getElementById('m-ten').textContent = `${m.tenengrad_gain.toFixed(2)}x`;
      document.getElementById('m-blur').textContent = m.blur_laplacian.toFixed(1);
      document.getElementById('m-sharp').textContent = m.restored_laplacian.toFixed(1);
    }

    function selectSample(s, btn) {
      imgBefore.src = `/sample/${encodeURIComponent(s.blur_file)}`;
      imgAfter.src = `/sample/${encodeURIComponent(s.sharp_file)}`;
      showMetrics(s.metrics);
      document.querySelectorAll('.sample-btn').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      setSplit(50);
    }

    async function init() {
      const resp = await fetch('/api/info');
      const data = await resp.json();
      statusPill.textContent = data.inference_ready
        ? `PyTorch ready (${data.device})`
        : 'Sample viewer (install PyTorch for live upload)';
      uploadBtn.disabled = !data.inference_ready;
      if (!data.inference_ready) {
        uploadHint.textContent = 'Install requirements.txt to run live inference on custom photos.';
      }

      sampleList.innerHTML = '';
      data.samples.forEach((s, idx) => {
        const btn = document.createElement('button');
        btn.className = 'sample-btn';
        btn.innerHTML = `<span>${s.label}</span><span style="color:var(--success)">${s.metrics.laplacian_gain.toFixed(2)}x</span>`;
        btn.addEventListener('click', () => selectSample(s, btn));
        sampleList.appendChild(btn);
        if (idx === 0) selectSample(s, btn);
      });
    }

    uploadBtn.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', async () => {
      const file = fileInput.files?.[0];
      if (!file) return;
      uploadBtn.disabled = true;
      uploadBtn.textContent = 'Deblurring...';
      try {
        const buf = await file.arrayBuffer();
        const resp = await fetch('/api/deblur', {
          method: 'POST',
          headers: { 'Content-Type': 'application/octet-stream' },
          body: buf,
        });
        const res = await resp.json();
        if (!resp.ok) throw new Error(res.error || 'Inference failed');
        imgBefore.src = URL.createObjectURL(file);
        imgAfter.src = `data:image/png;base64,${res.image_b64}`;
        showMetrics(res.metrics);
        uploadHint.textContent = `Deblurred in ${res.elapsed_seconds.toFixed(2)}s on ${res.device}${res.tiled ? ' (tiled)' : ''}.`;
        setSplit(50);
      } catch (err) {
        uploadHint.textContent = `Error: ${err.message}`;
      } finally {
        uploadBtn.disabled = false;
        uploadBtn.textContent = 'Upload & Deblur Image';
        fileInput.value = '';
      }
    });

    init();
  </script>
</body>
</html>
"""


def discover_sample_pairs() -> List[Dict[str, Any]]:
    pairs: List[Dict[str, Any]] = []
    if not SAMPLE_DIR.is_dir():
        return pairs
    for p in sorted(SAMPLE_DIR.glob("*.png")):
        if p.stem.endswith("deblurred"):
            continue
        candidate = SAMPLE_DIR / f"{p.stem}deblurred.png"
        if not candidate.exists():
            candidate = SAMPLE_DIR / f"{p.stem}_deblurred.png"
        if not candidate.exists():
            continue
        with Image.open(p) as b_img, Image.open(candidate) as r_img:
            rep = sharpness_report(b_img, r_img)
        pairs.append(
            {
                "label": p.stem,
                "blur_file": p.name,
                "sharp_file": candidate.name,
                "metrics": {
                    "blur_laplacian": rep.blur_laplacian,
                    "restored_laplacian": rep.restored_laplacian,
                    "laplacian_gain": rep.laplacian_gain,
                    "tenengrad_gain": rep.tenengrad_gain,
                },
            }
        )
    pairs.sort(key=lambda item: item["metrics"]["laplacian_gain"], reverse=True)
    return pairs


def build_handler(
    samples: List[Dict[str, Any]],
    engine: Optional[Any],
    tile_size: int,
):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/info":
                self._send_json(
                    {
                        "inference_ready": engine is not None,
                        "device": engine.device_str if engine is not None else "unavailable",
                        "samples": samples,
                    }
                )
                return

            if parsed.path.startswith("/sample/"):
                filename = Path(parsed.path.removeprefix("/sample/")).name
                target = (SAMPLE_DIR / filename).resolve()
                if target.parent == SAMPLE_DIR.resolve() and target.is_file():
                    data = target.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/api/deblur":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            if engine is None:
                self._send_json({"error": "PyTorch engine is not loaded."}, status=503)
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 25 * 1024 * 1024:
                self._send_json({"error": "Upload must be between 1 byte and 25 MB."}, status=400)
                return
            raw = self.rfile.read(length)
            try:
                img = Image.open(io.BytesIO(raw))
                res = engine.deblur(img, tile_size=tile_size)
                buf = io.BytesIO()
                res.image.save(buf, format="PNG")
                self._send_json(
                    {
                        "image_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                        "elapsed_seconds": res.elapsed_seconds,
                        "device": res.device,
                        "tiled": res.tiled,
                        "metrics": {
                            "blur_laplacian": res.report.blur_laplacian,
                            "restored_laplacian": res.report.restored_laplacian,
                            "laplacian_gain": res.report.laplacian_gain,
                            "tenengrad_gain": res.report.tenengrad_gain,
                        },
                    }
                )
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Start interactive local MIMO-UNet web viewer.")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--weights", type=str, default="MIMO-UNet.pkl")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--tile", type=int, default=512)
    parser.add_argument("--samples-only", action="store_true")
    args = parser.parse_args()

    engine = None
    if not args.samples_only:
        try:
            from inference import DeblurEngine

            engine = DeblurEngine(weights_path=args.weights, device=args.device)
            print(f"Loaded MIMO-UNet on {engine.device_str}")
        except Exception as exc:
            print(f"Running in sample-viewer mode ({exc})")

    samples = discover_sample_pairs()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), build_handler(samples, engine, args.tile))
    print(f"Image Deblurrer viewer running at http://127.0.0.1:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
