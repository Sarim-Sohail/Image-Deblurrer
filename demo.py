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
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>
    :root {
      --bg: #141416;
      --chrome: #1b1b1e;
      --hover: #242429;
      --line: #2a2a30;
      --ink: #ececef;
      --ink-2: #9b9ba6;
      --ink-3: #686873;
      --accent: #e8833a;
      --accent-soft: rgba(232, 131, 58, 0.14);
      --ok: #52c49b;
      --danger: #e06c75;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: var(--bg);
      color: var(--ink);
      font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      font-size: 13px;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
    }
    header {
      height: 46px;
      padding: 0 18px;
      background: var(--chrome);
      border-bottom: 1px solid var(--line);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .brand { display: flex; align-items: center; gap: 9px; font-weight: 600; font-size: 13.5px; }
    .brand-mark { width: 8px; height: 8px; border-radius: 2px; background: var(--accent); }
    .badge {
      font-family: 'IBM Plex Mono', monospace;
      font-size: 11px;
      color: var(--ink-2);
    }
    .status-pill {
      font-family: 'IBM Plex Mono', monospace;
      font-size: 11px;
      color: var(--ink-2);
    }
    main {
      flex: 1;
      display: grid;
      grid-template-columns: 1fr 312px;
      min-height: 0;
    }
    .viewer-col {
      padding: 20px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 12px;
    }
    .compare-stage {
      position: relative;
      width: 100%;
      max-width: 980px;
      aspect-ratio: 16 / 9;
      background: #0c0c0e;
      border: 1px solid var(--line);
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
      width: 1.5px;
      background: var(--accent);
      pointer-events: none;
    }
    .handle {
      position: absolute;
      top: 50%;
      left: 50%;
      transform: translate(-50%, -50%);
      width: 30px;
      height: 30px;
      border-radius: 4px;
      background: var(--accent);
      color: #141416;
      display: grid;
      place-items: center;
      font-weight: 600;
      font-size: 13px;
      pointer-events: none;
    }
    .corner-tag {
      position: absolute;
      bottom: 10px;
      padding: 3px 8px;
      background: rgba(20, 20, 22, 0.82);
      font-family: 'IBM Plex Mono', monospace;
      font-size: 11px;
      pointer-events: none;
    }
    .corner-tag.left { left: 10px; color: var(--danger); }
    .corner-tag.right { right: 10px; color: var(--ok); }
    .slider-row {
      width: 100%;
      max-width: 980px;
      display: flex;
      align-items: center;
      gap: 12px;
      color: var(--ink-3);
      font-family: 'IBM Plex Mono', monospace;
      font-size: 11px;
    }
    .slider-row input { flex: 1; accent-color: var(--accent); height: 3px; }
    aside {
      background: var(--chrome);
      border-left: 1px solid var(--line);
      display: flex;
      flex-direction: column;
      overflow-y: auto;
    }
    .block {
      padding: 14px 16px;
      border-bottom: 1px solid var(--line);
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .block:last-child { border-bottom: none; }
    .section-title {
      font-size: 10.5px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--ink-3);
    }
    .metrics { display: grid; grid-template-columns: 1fr 1fr; gap: 12px 16px; }
    .metric-label { font-size: 10.5px; color: var(--ink-3); text-transform: uppercase; letter-spacing: 0.05em; display: block; margin-bottom: 2px; }
    .metric-val { font-family: 'IBM Plex Mono', monospace; font-size: 17px; font-weight: 500; }
    .metric-val.good { color: var(--ok); }
    .sample-list { display: flex; flex-direction: column; }
    .sample-btn {
      text-align: left;
      background: transparent;
      color: var(--ink-2);
      border: none;
      border-bottom: 1px solid var(--line);
      padding: 7px 4px;
      cursor: pointer;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-family: 'IBM Plex Mono', monospace;
      font-size: 11.5px;
    }
    .sample-btn:last-child { border-bottom: none; }
    .sample-btn:hover { color: var(--ink); background: var(--hover); }
    .sample-btn.active {
      color: var(--ink);
      padding-left: 8px;
      border-left: 2px solid var(--accent);
      background: var(--accent-soft);
    }
    .btn {
      height: 32px;
      border-radius: 4px;
      border: none;
      background: var(--accent);
      color: #141416;
      font-family: 'IBM Plex Sans', sans-serif;
      font-weight: 600;
      font-size: 12.5px;
      cursor: pointer;
    }
    .btn:disabled { opacity: 0.45; cursor: not-allowed; }
    .hint { font-size: 11.5px; color: var(--ink-3); line-height: 1.48; }
    @media (max-width: 900px) {
      main { grid-template-columns: 1fr; }
      aside { border-left: none; border-top: 1px solid var(--line); }
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span class="brand-mark"></span>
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
        <span>BEFORE</span>
        <input id="wipe" type="range" min="0" max="100" value="50" />
        <span>AFTER</span>
      </div>
    </section>

    <aside>
      <div class="block">
        <div class="section-title">Sharpness Metrics</div>
        <div class="metrics">
          <div>
            <span class="metric-label">Laplacian Gain</span>
            <span id="m-lap" class="metric-val good">-</span>
          </div>
          <div>
            <span class="metric-label">Tenengrad Gain</span>
            <span id="m-ten" class="metric-val good">-</span>
          </div>
          <div>
            <span class="metric-label">Input Variance</span>
            <span id="m-blur" class="metric-val">-</span>
          </div>
          <div>
            <span class="metric-label">Output Variance</span>
            <span id="m-sharp" class="metric-val">-</span>
          </div>
        </div>
      </div>

      <div class="block">
        <div class="section-title">Live Inference</div>
        <input id="file-input" type="file" accept="image/*" hidden />
        <button id="upload-btn" class="btn">Upload &amp; Deblur Image</button>
        <p id="upload-hint" class="hint">Uses MIMO-UNet.pkl with automatic reflect-padding and tiled blending.</p>
      </div>

      <div class="block">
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
        btn.innerHTML = `<span>${s.label}</span><span style="color:var(--ok)">${s.metrics.laplacian_gain.toFixed(2)}x</span>`;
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
