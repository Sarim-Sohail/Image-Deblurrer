import os

import numpy as np
import torch

from data import valid_dataloader
from metrics import compute_psnr
from utils import Adder


def _valid(model, args, ep):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gopro = valid_dataloader(args.data_dir, batch_size=1, num_workers=0)
    model.eval()
    psnr_adder = Adder()

    with torch.no_grad():
        print("Start GoPro Evaluation")
        ep_dir = os.path.join(args.result_dir, str(ep))
        os.makedirs(ep_dir, exist_ok=True)
        for idx, data in enumerate(gopro):
            input_img, label_img = data
            input_img = input_img.to(device)
            pred = model(input_img)
            pred_clip = torch.clamp(pred[2], 0.0, 1.0)

            p_hwc = np.transpose(pred_clip.squeeze(0).cpu().numpy(), (1, 2, 0))
            l_hwc = np.transpose(label_img.squeeze(0).cpu().numpy(), (1, 2, 0))
            psnr_adder(compute_psnr(p_hwc, l_hwc))
            print(f"\r{idx:03d}", end=" ")

    print("\n")
    model.train()
    return psnr_adder.average()
