"""Modern CLI for deblurring single images or folders using MIMO-UNet."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List

from PIL import Image

from inference import DeblurEngine
from metrics import create_comparison_image

VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def collect_inputs(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(
            p
            for p in path.iterdir()
            if p.is_file()
            and p.suffix.lower() in VALID_EXTS
            and not p.stem.endswith("_deblurred")
            and not p.stem.endswith("deblurred")
        )
    raise FileNotFoundError(f"Input path does not exist: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deblur motion-blurred photos using PyTorch MIMO-UNet."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to a single image or a folder of images.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output"),
        help="Output directory (or output file path when input is a single file).",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="MIMO-UNet.pkl",
        help="Path to pretrained MIMO-UNet checkpoint.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="MIMO-UNet",
        choices=["MIMO-UNet", "MIMO-UNetPlus"],
        help="Model architecture variant.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Compute device (default: auto).",
    )
    parser.add_argument(
        "--tile",
        type=int,
        default=0,
        help="Optional tile size (e.g. 512) for overlap-blended high-res inference.",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=32,
        help="Tile overlap in pixels when --tile is set.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Use FP16 autocast on CUDA GPUs.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also save side-by-side Before/After comparison PNGs.",
    )
    args = parser.parse_args()

    inputs = collect_inputs(args.input)
    if not inputs:
        raise SystemExit(f"No supported images found in {args.input}")

    engine = DeblurEngine(
        weights_path=args.weights,
        model_name=args.model,
        device=args.device,
        use_fp16=args.fp16,
    )
    print(f"Loaded {args.model} on {engine.device_str} ({len(inputs)} image(s))")

    single_file_output = len(inputs) == 1 and args.output.suffix.lower() in VALID_EXTS
    if single_file_output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    else:
        args.output.mkdir(parents=True, exist_ok=True)

    for idx, src in enumerate(inputs, start=1):
        with Image.open(src) as img:
            res = engine.deblur(img, tile_size=args.tile, overlap=args.overlap)
            if single_file_output:
                dst = args.output
            else:
                dst = args.output / f"{src.stem}_deblurred.png"
            res.image.save(dst)

            if args.compare:
                comp = create_comparison_image(img, res.image, title=src.name)
                comp_path = dst.with_name(f"{src.stem}_compare.png")
                comp.save(comp_path)

        print(
            f"[{idx}/{len(inputs)}] {src.name} -> {os.fspath(dst)} "
            f"| {res.elapsed_seconds:.2f}s "
            f"| sharpness {res.report.laplacian_gain:.2f}x"
            f"{' (tiled)' if res.tiled else ''}"
        )


if __name__ == "__main__":
    main()
