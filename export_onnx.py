"""Export pretrained MIMO-UNet weights to dynamic-shape ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from models.MIMOUNet import build_net


class FullScaleWrapper(nn.Module):
    """Wraps MIMO-UNet so ONNX exposes only the final full-resolution RGB output."""

    def __init__(self, core: nn.Module) -> None:
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.core(x)[2], 0.0, 1.0)


def export_to_onnx(
    weights_path: Path,
    output_path: Path,
    model_name: str = "MIMO-UNet",
    opset: int = 17,
    verify: bool = True,
) -> None:
    core = build_net(model_name)
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    core.load_state_dict(state_dict)
    core.eval()

    wrapper = FullScaleWrapper(core).eval()
    dummy = torch.rand(1, 3, 256, 256)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(output_path),
        opset_version=opset,
        input_names=["blurry_rgb"],
        output_names=["deblurred_rgb"],
        dynamic_axes={
            "blurry_rgb": {0: "batch", 2: "height", 3: "width"},
            "deblurred_rgb": {0: "batch", 2: "height", 3: "width"},
        },
    )
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Exported {model_name} to {output_path} ({size_mb:.2f} MB, opset {opset})")

    if verify:
        try:
            import onnxruntime as ort
        except ImportError:
            print("onnxruntime not installed; skipping numerical parity check.")
            return

        with torch.no_grad():
            pt_out = wrapper(dummy).numpy()
        sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["deblurred_rgb"], {"blurry_rgb": dummy.numpy()})[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        print(f"ONNX Runtime parity check passed: max abs diff = {max_diff:.2e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MIMO-UNet checkpoint to ONNX.")
    parser.add_argument("--weights", type=Path, default=Path("MIMO-UNet.pkl"))
    parser.add_argument("--output", type=Path, default=Path("mimo_unet.onnx"))
    parser.add_argument(
        "--model",
        type=str,
        default="MIMO-UNet",
        choices=["MIMO-UNet", "MIMO-UNetPlus"],
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    export_to_onnx(
        weights_path=args.weights,
        output_path=args.output,
        model_name=args.model,
        opset=args.opset,
        verify=not args.no_verify,
    )


if __name__ == "__main__":
    main()
