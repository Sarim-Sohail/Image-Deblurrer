# Image Deblurrer (MIMO-UNet)

Motion-blur removal built on top of the PyTorch [MIMO-UNet](https://arxiv.org/abs/2108.05054) architecture (Cho et al., ICCV 2021), updated for modern PyTorch 2.x with single-image and folder CLI inference, tiled processing for high-resolution photos, ONNX export, and a local before/after comparison viewer.

![Storefront sign deblurring comparison with zoomed detail](docs/compare-storefront.png)

## What this repo adds

The original MIMO-UNet repository was set up around GoPro dataset evaluation and older PyTorch 1.x APIs. This repo makes it practical to run on arbitrary photos locally:

- **Modern PyTorch 2.x compatibility**: removed the old Windows `caffe2_nvrtc.dll` hack, replaced deprecated `torch.rfft` in training with `torch.fft.fft2`, and added automatic `cuda` / `mps` / `cpu` device handling with safe checkpoint loading.
- **Arbitrary photo sizes & tiled inference** (`inference.py`, `deblur.py`): automatically reflect-pads inputs to multiples of 8 (and crops back) so non-720p photos don't crash on skip connections, handles EXIF orientation and RGBA inputs, and supports cosine-feathered tiled inference (`--tile 512`) so large images don't run out of memory.
- **Sharpness & quality metrics** (`metrics.py`): pure-NumPy PSNR, SSIM, Laplacian variance, and Tenengrad gradient energy reporting, plus side-by-side comparison figure generation (`--compare`).
- **Local interactive viewer** (`demo.py`): lightweight web UI with a draggable before/after wipe slider to inspect the bundled GoPro sample pairs or upload your own images for live deblurring.
- **ONNX export** (`export_onnx.py`): exports `MIMO-UNet.pkl` to a dynamic-shape ONNX graph (opset 17) with an optional ONNX Runtime numerical parity check.

![Street traffic and license plate deblurring comparison](docs/compare-street.png)

## Sample results (GoPro test frames)

Measured across the 15 bundled 1280x720 motion-blurred pairs in `sample/` using the included `MIMO-UNet.pkl` weights:

| Scene | Laplacian Variance (Blur -> Output) | Sharpness Gain | Gradient Energy Gain |
| :--- | :---: | :---: | :---: |
| Storefront Sign (`GOPR0881_11_00_000077`) | `13.2 -> 89.9` | **6.83x** | **9.15x** |
| Park Benches (`GOPR0868_11_01_000225`) | `44.9 -> 260.6` | **5.80x** | **4.74x** |
| City Square (`GOPR0384_11_00_000001`) | `16.6 -> 96.3` | **5.80x** | **4.96x** |
| Street Traffic (`GOPR0854_11_00_000025`) | `39.2 -> 213.3` | **5.43x** | **4.36x** |
| Park Foliage (`GOPR0868_11_00_000029`) | `28.2 -> 136.6` | **4.84x** | **5.26x** |

![Interactive before and after web viewer](docs/preview-viewer.png)

## Quick start

```bash
pip install -r requirements.txt
```

### Deblur a single photo or folder

```bash
# Single image
python deblur.py path/to/blurry.jpg -o restored.png --compare

# Entire folder with tiled inference and FP16 on CUDA
python deblur.py sample/ -o output/ --tile 512 --overlap 32 --fp16
```

The legacy folder runner also still works:

```bash
python main.py --model_name MIMO-UNet --mode oneimage --data_dir sample --test_model MIMO-UNet.pkl --save_image
```

### Launch the interactive before/after viewer

```bash
python demo.py
```

Open `http://127.0.0.1:7860/` to drag the comparison slider across bundled samples or upload your own image. (Pass `--samples-only` if you only want to browse the bundled comparisons without loading PyTorch.)

### Export to ONNX

```bash
python export_onnx.py --weights MIMO-UNet.pkl --output mimo_unet.onnx
```

### Run tests

```bash
python -m unittest discover -s tests -v
```

## Credits

- **MIMO-UNet architecture & pretrained GoPro weights**: Sung-Jin Cho, Seo-Won Ji, Jun-Pyo Hong, Seung-Won Jung, and Sung-Jea Ko, *"Rethinking Coarse-to-Fine Approach in Single Image Deblurring"* (ICCV 2021).
