"""Unit tests for padding, tiled overlap blending, image quality metrics, and module syntax."""

from __future__ import annotations

import py_compile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from metrics import (
    compute_padding,
    compute_psnr,
    compute_ssim,
    compute_tile_starts,
    create_comparison_image,
    laplacian_variance,
    make_blend_window,
    run_tiled_numpy,
    sharpness_report,
    tenengrad_energy,
)

ROOT = Path(__file__).resolve().parent.parent


class TestTilingAndPadding(unittest.TestCase):
    def test_padding_produces_multiples_of_eight(self) -> None:
        for h, w in [(1, 1), (137, 211), (720, 1280), (1080, 1920), (513, 255)]:
            ph, pw = compute_padding(h, w, factor=8)
            self.assertEqual((h + ph) % 8, 0)
            self.assertEqual((w + pw) % 8, 0)
            self.assertLess(ph, 8)
            self.assertLess(pw, 8)

    def test_tile_starts_cover_full_extent(self) -> None:
        starts = compute_tile_starts(length=1280, tile_size=512, overlap=32)
        self.assertEqual(starts[0], 0)
        self.assertEqual(starts[-1] + 512, 1280)
        for a, b in zip(starts, starts[1:]):
            self.assertLessEqual(b - a, 512 - 32)

    def test_tiled_identity_has_zero_seam_error(self) -> None:
        rng = np.random.default_rng(42)
        img = rng.random((3, 600, 750), dtype=np.float32)
        out = run_tiled_numpy(img, lambda tile: tile, tile_size=256, overlap=32)
        self.assertEqual(out.shape, img.shape)
        self.assertLess(float(np.max(np.abs(out - img))), 1e-5)

    def test_blend_window_is_strictly_positive(self) -> None:
        win = make_blend_window(128, 128, overlap=16)
        self.assertEqual(win.shape, (128, 128))
        self.assertGreater(float(win.min()), 0.0)
        self.assertAlmostEqual(float(win.max()), 1.0, places=5)


class TestMetrics(unittest.TestCase):
    def test_psnr_and_ssim_on_identical_vs_blurred(self) -> None:
        yy, xx = np.mgrid[0:128, 0:128]
        # High-frequency crisp checkerboard + stripes so blur visibly degrades SSIM/PSNR
        checker = ((xx // 4 + yy // 4) % 2).astype(np.float32)
        stripes = ((xx // 3) % 2).astype(np.float32)
        pattern = np.stack([checker * 0.9, stripes * 0.85, (1.0 - checker) * 0.8], axis=-1)
        sharp = Image.fromarray(np.clip(pattern * 255, 0, 255).astype(np.uint8), mode="RGB")
        blurred = sharp.filter(ImageFilter.GaussianBlur(radius=2.5))

        self.assertEqual(compute_psnr(sharp, sharp), float("inf"))
        self.assertAlmostEqual(compute_ssim(sharp, sharp), 1.0, places=4)

        psnr_blur = compute_psnr(blurred, sharp)
        ssim_blur = compute_ssim(blurred, sharp)
        self.assertGreater(psnr_blur, 5.0)
        self.assertLess(psnr_blur, 35.0)
        self.assertLess(ssim_blur, 0.95)

        self.assertGreater(laplacian_variance(sharp), laplacian_variance(blurred))
        self.assertGreater(tenengrad_energy(sharp), tenengrad_energy(blurred))

    def test_sample_pairs_show_measurable_sharpness_gain(self) -> None:
        sample_dir = ROOT / "sample"
        blur_files = sorted(
            p for p in sample_dir.glob("*.png") if not p.stem.endswith("deblurred")
        )
        self.assertGreater(len(blur_files), 0)
        for blur_path in blur_files:
            deb_path = sample_dir / f"{blur_path.stem}deblurred.png"
            if not deb_path.exists():
                continue
            with Image.open(blur_path) as b_img, Image.open(deb_path) as r_img:
                rep = sharpness_report(b_img, r_img)
            self.assertGreater(rep.laplacian_gain, 1.5, msg=f"Low gain on {blur_path.name}")
            self.assertGreater(rep.tenengrad_gain, 1.2, msg=f"Low gradient gain on {blur_path.name}")

    def test_comparison_figure_generation(self) -> None:
        a = Image.new("RGB", (320, 180), (40, 50, 60))
        b = Image.new("RGB", (320, 180), (60, 70, 80))
        comp = create_comparison_image(a, b, title="Test", zoom_box=(0.1, 0.1, 0.5, 0.5))
        self.assertGreater(comp.width, 1200)
        self.assertGreater(comp.height, 450)


class TestModuleSyntax(unittest.TestCase):
    def test_all_python_modules_compile(self) -> None:
        modules = [
            "main.py",
            "eval.py",
            "train.py",
            "valid.py",
            "utils.py",
            "metrics.py",
            "inference.py",
            "deblur.py",
            "export_onnx.py",
            "demo.py",
            "models/layers.py",
            "models/MIMOUNet.py",
            "data/data_load.py",
            "data/data_augment.py",
        ]
        for rel in modules:
            py_compile.compile(str(ROOT / rel), doraise=True)


if __name__ == "__main__":
    unittest.main()
