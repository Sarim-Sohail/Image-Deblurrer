import argparse
import os

import torch
from torch.backends import cudnn

from eval import _eval, func
from models.MIMOUNet import build_net
from train import _train


def main(args):
    if torch.cuda.is_available():
        cudnn.benchmark = True

    os.makedirs(args.model_save_dir, exist_ok=True)
    os.makedirs(args.result_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_net(args.model_name).to(device)

    if args.mode == "train":
        _train(model, args)
    elif args.mode == "test":
        _eval(model, args)
    elif args.mode == "oneimage":
        func(model, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MIMO-UNet training, GoPro evaluation, and folder inference."
    )

    parser.add_argument(
        "--model_name",
        default="MIMO-UNet",
        choices=["MIMO-UNet", "MIMO-UNetPlus"],
        type=str,
    )
    parser.add_argument("--data_dir", type=str, default="dataset/GOPRO")
    parser.add_argument(
        "--mode", default="test", choices=["train", "test", "oneimage"], type=str
    )

    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--num_epoch", type=int, default=3000)
    parser.add_argument("--print_freq", type=int, default=100)
    parser.add_argument("--num_worker", type=int, default=4)
    parser.add_argument("--save_freq", type=int, default=100)
    parser.add_argument("--valid_freq", type=int, default=100)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument(
        "--lr_steps",
        type=int,
        nargs="+",
        default=[(x + 1) * 500 for x in range(3000 // 500)],
    )

    parser.add_argument("--test_model", type=str, default="MIMO-UNet.pkl")
    parser.add_argument("--save_image", action="store_true")

    args = parser.parse_args()
    args.model_save_dir = os.path.join("results", args.model_name, "weights")
    args.result_dir = os.path.join("results", args.model_name, "result_image")
    print(args)
    main(args)
