"""Pure-NumPy image sharpness, restoration metrics, tiling helpers, and comparison figure utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class SharpnessReport:
    blur_laplacian: float
    restored_laplacian: float
    laplacian_gain: float
    blur_tenengrad: float
    restored_tenengrad: float
    tenengrad_gain: float


def to_rgb_float(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert a PIL image or HxWxC array into float32 RGB in [0.0, 1.0]."""
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(image, dtype=np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    return np.clip(arr[..., :3], 0.0, 1.0)


def _to_luma(arr: np.ndarray) -> np.ndarray:
    """BT.601 luminance in [0, 255] scale for standard sharpness metrics."""
    rgb = to_rgb_float(arr) * 255.0
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def laplacian_variance(image: Image.Image | np.ndarray) -> float:
    """Estimate image focus/sharpness via variance of the 4-neighbor discrete Laplacian."""
    gray = _to_luma(image)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(lap.var())


def tenengrad_energy(image: Image.Image | np.ndarray) -> float:
    """Estimate edge sharpness via mean squared Sobel gradient magnitude (Tenengrad)."""
    gray = _to_luma(image)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    gx = (
        -gray[:-2, :-2]
        + gray[:-2, 2:]
        - 2.0 * gray[1:-1, :-2]
        + 2.0 * gray[1:-1, 2:]
        - gray[2:, :-2]
        + gray[2:, 2:]
    )
    gy = (
        -gray[:-2, :-2]
        - 2.0 * gray[:-2, 1:-1]
        - gray[:-2, 2:]
        + gray[2:, :-2]
        + 2.0 * gray[2:, 1:-1]
        + gray[2:, 2:]
    )
    return float(np.mean(gx * gx + gy * gy))


def sharpness_report(
    blurry: Image.Image | np.ndarray, restored: Image.Image | np.ndarray
) -> SharpnessReport:
    b_lap = laplacian_variance(blurry)
    r_lap = laplacian_variance(restored)
    b_ten = tenengrad_energy(blurry)
    r_ten = tenengrad_energy(restored)
    return SharpnessReport(
        blur_laplacian=b_lap,
        restored_laplacian=r_lap,
        laplacian_gain=r_lap / max(b_lap, 1e-6),
        blur_tenengrad=b_ten,
        restored_tenengrad=r_ten,
        tenengrad_gain=r_ten / max(b_ten, 1e-6),
    )


def compute_psnr(
    pred: Image.Image | np.ndarray, target: Image.Image | np.ndarray
) -> float:
    """Peak Signal-to-Noise Ratio (dB) on [0, 1] RGB images."""
    a = to_rgb_float(pred)
    b = to_rgb_float(target)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for PSNR: {a.shape} vs {b.shape}")
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10(1.0 / mse))


def _box_filter_2d(img: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable uniform box filter via cumulative sums."""
    win = 2 * radius + 1
    padded = np.pad(img, ((radius, radius), (radius, radius)), mode="reflect")
    cs = np.cumsum(np.pad(padded, ((1, 0), (0, 0)), mode="constant"), axis=0)
    vert = (cs[win:, :] - cs[:-win, :]) / win
    cs2 = np.cumsum(np.pad(vert, ((0, 0), (1, 0)), mode="constant"), axis=1)
    return (cs2[:, win:] - cs2[:, :-win]) / win


def compute_ssim(
    pred: Image.Image | np.ndarray,
    target: Image.Image | np.ndarray,
    window_radius: int = 5,
) -> float:
    """Mean Structural Similarity Index (SSIM) across RGB channels in [0, 1]."""
    a = to_rgb_float(pred)
    b = to_rgb_float(target)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for SSIM: {a.shape} vs {b.shape}")
    c1 = 0.01**2
    c2 = 0.03**2
    channel_scores: List[float] = []
    for ch in range(3):
        x = a[..., ch]
        y = b[..., ch]
        mu_x = _box_filter_2d(x, window_radius)
        mu_y = _box_filter_2d(y, window_radius)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sigma_x2 = np.maximum(0.0, _box_filter_2d(x * x, window_radius) - mu_x2)
        sigma_y2 = np.maximum(0.0, _box_filter_2d(y * y, window_radius) - mu_y2)
        sigma_xy = _box_filter_2d(x * y, window_radius) - mu_xy
        num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        channel_scores.append(float(np.mean(num / den)))
    return float(np.mean(channel_scores))


def compute_padding(height: int, width: int, factor: int = 8) -> Tuple[int, int]:
    """Return bottom and right padding needed so H and W are divisible by `factor`."""
    pad_h = (factor - height % factor) % factor
    pad_w = (factor - width % factor) % factor
    return pad_h, pad_w


def compute_tile_starts(length: int, tile_size: int, overlap: int) -> List[int]:
    """Generate deterministic tile start coordinates covering [0, length)."""
    if tile_size <= 0 or length <= tile_size:
        return [0]
    stride = max(1, tile_size - overlap)
    starts = list(range(0, max(1, length - tile_size + 1), stride))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def make_blend_window(height: int, width: int, overlap: int) -> np.ndarray:
    """Create a 2D raised-cosine feathering mask for seamless tile blending."""
    if overlap <= 0:
        return np.ones((height, width), dtype=np.float32)

    def _ramp_1d(n: int, ov: int) -> np.ndarray:
        w = np.ones(n, dtype=np.float32)
        r = min(ov, n // 2)
        if r > 1:
            t = np.linspace(0.0, np.pi, r, dtype=np.float32)
            edge = 0.5 * (1.0 - np.cos(t))
            edge = np.maximum(edge, 1e-3)
            w[:r] = edge
            w[-r:] = edge[::-1]
        return w

    wy = _ramp_1d(height, overlap)
    wx = _ramp_1d(width, overlap)
    return np.outer(wy, wx)


def run_tiled_numpy(
    image_chw: np.ndarray,
    fn,
    tile_size: int = 512,
    overlap: int = 32,
) -> np.ndarray:
    """Apply a CHW->CHW image restoration callable across overlapping tiles with cosine blending."""
    c, h, w = image_chw.shape
    if tile_size <= 0 or (h <= tile_size and w <= tile_size):
        return fn(image_chw)

    ys = compute_tile_starts(h, tile_size, overlap)
    xs = compute_tile_starts(w, tile_size, overlap)
    acc = np.zeros((c, h, w), dtype=np.float32)
    weight_acc = np.zeros((1, h, w), dtype=np.float32)

    for y in ys:
        y2 = min(h, y + tile_size)
        for x in xs:
            x2 = min(w, x + tile_size)
            tile = image_chw[:, y:y2, x:x2]
            out_tile = fn(tile)
            win = make_blend_window(y2 - y, x2 - x, overlap)[None, :, :]
            acc[:, y:y2, x:x2] += out_tile * win
            weight_acc[:, y:y2, x:x2] += win

    return acc / np.maximum(weight_acc, 1e-6)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def create_comparison_image(
    blurry: Image.Image,
    restored: Image.Image,
    title: Optional[str] = None,
    zoom_box: Optional[Tuple[float, float, float, float]] = None,
) -> Image.Image:
    """
    Build a side-by-side Before / After comparison image with sharpness metrics
    and an optional zoomed detail inset (`zoom_box` in normalized [x0, y0, x1, y1]).
    """
    b = blurry.convert("RGB")
    r = restored.convert("RGB").resize(b.size, Image.Resampling.BICUBIC)
    report = sharpness_report(b, r)

    # Scale each panel to a crisp 640px width for readable side-by-side layout
    panel_w = 640
    panel_h = round(panel_w * b.height / max(1, b.width))
    b_disp = b.resize((panel_w, panel_h), Image.Resampling.LANCZOS)
    r_disp = r.resize((panel_w, panel_h), Image.Resampling.LANCZOS)

    pad = 16
    gap = 12
    header_h = 42 if title else 14
    inset_h = 156 if zoom_box else 0
    inset_gap = 10 if zoom_box else 0
    total_w = pad * 2 + panel_w * 2 + gap
    total_h = header_h + panel_h + inset_gap + inset_h + pad

    canvas = Image.new("RGB", (total_w, total_h), (24, 25, 27))
    draw = ImageDraw.Draw(canvas)
    font_title = _load_font(16)
    font_label = _load_font(13)

    if title:
        draw.text((pad, 12), title, fill=(232, 234, 237), font=font_title)
        metric_text = (
            f"Laplacian sharpness: {report.blur_laplacian:.1f} -> "
            f"{report.restored_laplacian:.1f} ({report.laplacian_gain:.2f}x)"
        )
        bbox = draw.textbbox((0, 0), metric_text, font=font_label)
        tw = bbox[2] - bbox[0]
        draw.text((total_w - pad - tw, 14), metric_text, fill=(129, 201, 149), font=font_label)

    left_x = pad
    right_x = pad + panel_w + gap
    top_y = header_h
    canvas.paste(b_disp, (left_x, top_y))
    canvas.paste(r_disp, (right_x, top_y))

    # Draw subtle panel labels in bottom-left so top-left subjects stay unobstructed
    for x0, text, color in [
        (left_x, "Input (Blurry)", (242, 139, 130)),
        (right_x, "MIMO-UNet Output", (129, 201, 149)),
    ]:
        tb = draw.textbbox((0, 0), text, font=font_label)
        pill_w = (tb[2] - tb[0]) + 18
        py0 = top_y + panel_h - 34
        draw.rounded_rectangle(
            [x0 + 10, py0, x0 + 10 + pill_w, py0 + 24],
            radius=6,
            fill=(19, 19, 20),
            outline=(60, 64, 67),
        )
        draw.text((x0 + 19, py0 + 4), text, fill=color, font=font_label)

    # Optional zoomed detail crops underneath each panel (aspect-ratio preserving)
    if zoom_box:
        zx0, zy0, zx1, zy1 = zoom_box
        cx = 0.5 * (zx0 + zx1) * b.width
        cy = 0.5 * (zy0 + zy1) * b.height
        crop_w = max(32.0, (zx1 - zx0) * b.width)
        crop_h = crop_w * (inset_h / panel_w)
        x_start = int(max(0, min(b.width - crop_w, cx - crop_w / 2)))
        y_start = int(max(0, min(b.height - crop_h, cy - crop_h / 2)))
        x_end = int(min(b.width, x_start + crop_w))
        y_end = int(min(b.height, y_start + crop_h))
        crop_coords = (x_start, y_start, x_end, y_end)

        b_crop = b.crop(crop_coords).resize((panel_w, inset_h), Image.Resampling.LANCZOS)
        r_crop = r.crop(crop_coords).resize((panel_w, inset_h), Image.Resampling.LANCZOS)

        # Draw exact ROI rectangle on main images
        sx = panel_w / b.width
        sy = panel_h / b.height
        for x0 in (left_x, right_x):
            draw.rectangle(
                [
                    x0 + int(x_start * sx),
                    top_y + int(y_start * sy),
                    x0 + int(x_end * sx),
                    top_y + int(y_end * sy),
                ],
                outline=(138, 180, 248),
                width=2,
            )

        iy = top_y + panel_h + inset_gap
        canvas.paste(b_crop, (left_x, iy))
        canvas.paste(r_crop, (right_x, iy))
        draw.rectangle([left_x, iy, left_x + panel_w - 1, iy + inset_h - 1], outline=(60, 64, 67), width=1)
        draw.rectangle([right_x, iy, right_x + panel_w - 1, iy + inset_h - 1], outline=(60, 64, 67), width=1)

        for x0, text, color in [
            (left_x, "Zoomed detail (Input)", (232, 234, 237)),
            (right_x, "Zoomed detail (Deblurred)", (129, 201, 149)),
        ]:
            tb = draw.textbbox((0, 0), text, font=font_label)
            pill_w = (tb[2] - tb[0]) + 16
            draw.rounded_rectangle(
                [x0 + 8, iy + 8, x0 + 8 + pill_w, iy + 30],
                radius=5,
                fill=(19, 19, 20),
                outline=(60, 64, 67),
            )
            draw.text((x0 + 16, iy + 11), text, fill=color, font=font_label)

    return canvas
