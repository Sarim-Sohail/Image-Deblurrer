import os

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from data import train_dataloader
from utils import Adder, Timer, check_lr
from valid import _valid


def _fft_real_imag(tensor: torch.Tensor) -> torch.Tensor:
    """PyTorch 2.x replacement for deprecated torch.rfft(..., onesided=False)."""
    freq = torch.fft.fft2(tensor, dim=(-2, -1))
    return torch.stack((freq.real, freq.imag), dim=-1)


def _train(model, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = torch.nn.L1Loss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    dataloader = train_dataloader(args.data_dir, args.batch_size, args.num_worker)
    max_iter = len(dataloader)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, args.lr_steps, args.gamma)
    epoch = 1

    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        epoch = state["epoch"]
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        model.load_state_dict(state["model"])
        print(f"Resumed from epoch {epoch}")
        epoch += 1

    writer = SummaryWriter()
    epoch_pixel_adder = Adder()
    epoch_fft_adder = Adder()
    iter_pixel_adder = Adder()
    iter_fft_adder = Adder()
    epoch_timer = Timer("m")
    iter_timer = Timer("m")
    best_psnr = -1.0

    for epoch_idx in range(epoch, args.num_epoch + 1):
        epoch_timer.tic()
        iter_timer.tic()
        for iter_idx, batch_data in enumerate(dataloader):
            input_img, label_img = batch_data
            input_img = input_img.to(device)
            label_img = label_img.to(device)

            optimizer.zero_grad()
            pred_img = model(input_img)
            label_img2 = F.interpolate(label_img, scale_factor=0.5, mode="bilinear", align_corners=False)
            label_img4 = F.interpolate(label_img, scale_factor=0.25, mode="bilinear", align_corners=False)

            l1 = criterion(pred_img[0], label_img4)
            l2 = criterion(pred_img[1], label_img2)
            l3 = criterion(pred_img[2], label_img)
            loss_content = l1 + l2 + l3

            f1 = criterion(_fft_real_imag(pred_img[0]), _fft_real_imag(label_img4))
            f2 = criterion(_fft_real_imag(pred_img[1]), _fft_real_imag(label_img2))
            f3 = criterion(_fft_real_imag(pred_img[2]), _fft_real_imag(label_img))
            loss_fft = f1 + f2 + f3

            loss = loss_content + 0.1 * loss_fft
            loss.backward()
            optimizer.step()

            iter_pixel_adder(loss_content.item())
            iter_fft_adder(loss_fft.item())
            epoch_pixel_adder(loss_content.item())
            epoch_fft_adder(loss_fft.item())

            if (iter_idx + 1) % args.print_freq == 0:
                lr = check_lr(optimizer)
                step = iter_idx + (epoch_idx - 1) * max_iter
                print(
                    f"Time: {iter_timer.toc():7.4f} Epoch: {epoch_idx:03d} "
                    f"Iter: {iter_idx + 1:4d}/{max_iter:4d} LR: {lr:.10f} "
                    f"Loss content: {iter_pixel_adder.average():7.4f} "
                    f"Loss fft: {iter_fft_adder.average():7.4f}"
                )
                writer.add_scalar("Pixel Loss", iter_pixel_adder.average(), step)
                writer.add_scalar("FFT Loss", iter_fft_adder.average(), step)
                iter_timer.tic()
                iter_pixel_adder.reset()
                iter_fft_adder.reset()

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch_idx,
        }
        torch.save(ckpt, os.path.join(args.model_save_dir, "model.pkl"))
        if epoch_idx % args.save_freq == 0:
            torch.save(ckpt, os.path.join(args.model_save_dir, f"model_{epoch_idx}.pkl"))

        print(
            f"EPOCH: {epoch_idx:02d} | Elapsed: {epoch_timer.toc():4.2f}m | "
            f"Pixel Loss: {epoch_pixel_adder.average():7.4f} | "
            f"FFT Loss: {epoch_fft_adder.average():7.4f}"
        )
        epoch_fft_adder.reset()
        epoch_pixel_adder.reset()
        scheduler.step()

        if epoch_idx % args.valid_freq == 0:
            val_gopro = _valid(model, args, epoch_idx)
            print(f"{epoch_idx:03d} epoch | Average GoPro PSNR: {val_gopro:.2f} dB")
            writer.add_scalar("PSNR_GOPRO", val_gopro, epoch_idx)
            if val_gopro >= best_psnr:
                best_psnr = val_gopro
                torch.save({"model": model.state_dict()}, os.path.join(args.model_save_dir, "Best.pkl"))

    torch.save({"model": model.state_dict()}, os.path.join(args.model_save_dir, "Final.pkl"))
