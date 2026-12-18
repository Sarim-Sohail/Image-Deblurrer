import os
import time

import numpy as np
import torch
import torch.nn.functional as nnF
from torchvision.transforms import functional as F

from data import func_dataloader, test_dataloader
from metrics import compute_padding, compute_psnr, compute_ssim
from utils import Adder


def _load_weights(model, checkpoint_path, device):
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)
    weights = state_dict["model"] if isinstance(state_dict, dict) and "model" in state_dict else state_dict
    model.load_state_dict(weights)
    model.to(device)
    model.eval()


def _forward_padded(model, input_img):
    _, _, h, w = input_img.shape
    pad_h, pad_w = compute_padding(h, w, factor=8)
    if pad_h > 0 or pad_w > 0:
        mode = "reflect" if (h > pad_h and w > pad_w) else "replicate"
        padded = nnF.pad(input_img, (0, pad_w, 0, pad_h), mode=mode)
    else:
        padded = input_img
    pred = model(padded)[2]
    pred = torch.clamp(pred, 0.0, 1.0)
    if pad_h > 0 or pad_w > 0:
        pred = pred[:, :, :h, :w]
    return pred


def _eval(model, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _load_weights(model, args.test_model, device)
    dataloader = test_dataloader(args.data_dir, batch_size=1, num_workers=0)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    adder = Adder()
    psnr_adder = Adder()
    ssim_adder = Adder()

    with torch.no_grad():
        # Warm-up passes when running on GPU
        if device.type == "cuda":
            for iter_idx, data in enumerate(dataloader):
                input_img, _, _ = data
                _ = _forward_padded(model, input_img.to(device))
                if iter_idx >= 5:
                    break

        for iter_idx, data in enumerate(dataloader):
            input_img, label_img, name = data
            input_img = input_img.to(device)

            tm = time.perf_counter()
            pred_clip = _forward_padded(model, input_img)
            elapsed = time.perf_counter() - tm
            adder(elapsed)

            pred_hwc = np.transpose(pred_clip.squeeze(0).cpu().numpy(), (1, 2, 0))
            label_hwc = np.transpose(label_img.squeeze(0).cpu().numpy(), (1, 2, 0))

            if args.save_image:
                save_name = os.path.join(args.result_dir, name[0])
                out_img = F.to_pil_image(torch.clamp(pred_clip + 0.5 / 255.0, 0.0, 1.0).squeeze(0).cpu(), "RGB")
                out_img.save(save_name)

            psnr = compute_psnr(pred_hwc, label_hwc)
            ssim = compute_ssim(pred_hwc, label_hwc)
            psnr_adder(psnr)
            ssim_adder(ssim)
            print(f"{iter_idx + 1} iter | PSNR: {psnr:.2f} dB | SSIM: {ssim:.4f} | time: {elapsed:.3f}s")

    print("=" * 60)
    print(f"Average PSNR: {psnr_adder.average():.2f} dB")
    print(f"Average SSIM: {ssim_adder.average():.4f}")
    print(f"Average time: {adder.average():.3f}s")


def func(model, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _load_weights(model, args.test_model, device)
    dataloader = func_dataloader(args.data_dir, batch_size=1, num_workers=0)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    adder = Adder()
    with torch.no_grad():
        for iter_idx, data in enumerate(dataloader):
            input_img, name = data
            input_img = input_img.to(device)

            tm = time.perf_counter()
            pred_clip = _forward_padded(model, input_img)
            elapsed = time.perf_counter() - tm
            adder(elapsed)

            filename, ext = os.path.splitext(name[0])
            save_name = os.path.join(args.data_dir, f"{filename}_deblurred{ext}")
            out_img = F.to_pil_image(torch.clamp(pred_clip + 0.5 / 255.0, 0.0, 1.0).squeeze(0).cpu(), "RGB")
            out_img.save(save_name)
            print(f"{iter_idx + 1} iter | saved {save_name} | time: {elapsed:.3f}s")

    print("=" * 60)
    print(f"Average time: {adder.average():.3f}s")
