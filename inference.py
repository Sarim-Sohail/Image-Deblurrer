"""Reusable PyTorch inference wrapper for MIMO-UNet with auto-padding and tiled blending."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image, ImageOps

from metrics import SharpnessReport, compute_padding, run_tiled_numpy, sharpness_report


@dataclass
class DeblurResult:
    image: Image.Image
    elapsed_seconds: float
    device: str
    tiled: bool
    report: SharpnessReport


def resolve_device(requested: str = "auto") -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class DeblurEngine:
    """Loads MIMO-UNet weights once and deblurs arbitrary-sized PIL images cleanly."""

    def __init__(
        self,
        weights_path: str = "MIMO-UNet.pkl",
        model_name: str = "MIMO-UNet",
        device: str = "auto",
        use_fp16: bool = False,
    ) -> None:
        import torch
        from models.MIMOUNet import build_net

        if not os.path.isfile(weights_path):
            raise FileNotFoundError(f"Checkpoint not found: {weights_path}")

        self.device_str = resolve_device(device)
        self.device = torch.device(self.device_str)
        self.use_fp16 = bool(use_fp16 and self.device_str == "cuda")
        self.model_name = model_name

        self.model = build_net(model_name)
        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=False)
        state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    def _infer_chw(self, arr_chw: np.ndarray) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        _, h, w = arr_chw.shape
        pad_h, pad_w = compute_padding(h, w, factor=8)

        tensor = torch.from_numpy(arr_chw).unsqueeze(0).to(self.device)
        if pad_h > 0 or pad_w > 0:
            mode = "reflect" if (h > pad_h and w > pad_w) else "replicate"
            tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode=mode)

        with torch.no_grad():
            if self.use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = self.model(tensor)[2]
            else:
                out = self.model(tensor)[2]

        out = torch.clamp(out, 0.0, 1.0)
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h, :w]
        return out.squeeze(0).float().cpu().numpy()

    def deblur(
        self,
        image: Image.Image,
        tile_size: int = 0,
        overlap: int = 32,
    ) -> DeblurResult:
        """
        Deblur a PIL image of any resolution.
        Set `tile_size` (e.g. 512) to process high-res images with overlap blending.
        """
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))

        t0 = time.perf_counter()
        use_tiles = tile_size > 0 and (chw.shape[1] > tile_size or chw.shape[2] > tile_size)
        if use_tiles:
            out_chw = run_tiled_numpy(chw, self._infer_chw, tile_size=tile_size, overlap=overlap)
        else:
            out_chw = self._infer_chw(chw)
        elapsed = time.perf_counter() - t0

        out_hwc = np.transpose(np.clip(out_chw, 0.0, 1.0), (1, 2, 0))
        out_uint8 = np.clip(np.round(out_hwc * 255.0), 0, 255).astype(np.uint8)
        restored = Image.fromarray(out_uint8, mode="RGB")

        return DeblurResult(
            image=restored,
            elapsed_seconds=elapsed,
            device=self.device_str,
            tiled=use_tiles,
            report=sharpness_report(rgb, restored),
        )
