import os

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as F

from data import PairCompose, PairRandomCrop, PairRandomHorizontalFilp, PairToTensor

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _open_rgb(path: str) -> Image.Image:
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def train_dataloader(path, batch_size=64, num_workers=0, use_transform=True):
    image_dir = os.path.join(path, "train")
    transform = None
    if use_transform:
        transform = PairCompose(
            [
                PairRandomCrop(256),
                PairRandomHorizontalFilp(),
                PairToTensor(),
            ]
        )
    return DataLoader(
        DeblurDataset(image_dir, transform=transform),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def test_dataloader(path, batch_size=1, num_workers=0):
    image_dir = os.path.join(path, "test")
    return DataLoader(
        DeblurDataset(image_dir, is_test=True),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def func_dataloader(path, batch_size=1, num_workers=0):
    return DataLoader(
        DeblurDataset(path, is_oneimage=True),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def valid_dataloader(path, batch_size=1, num_workers=0):
    return DataLoader(
        DeblurDataset(os.path.join(path, "valid")),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )


class DeblurDataset(Dataset):
    def __init__(self, image_dir, transform=None, is_test=False, is_oneimage=False):
        self.image_dir = image_dir
        self.transform = transform
        self.is_test = is_test
        self.is_oneimage = is_oneimage

        target_dir = image_dir if is_oneimage else os.path.join(image_dir, "blur")
        self.image_list = sorted(
            f
            for f in os.listdir(target_dir)
            if os.path.splitext(f)[1].lower() in VALID_EXTENSIONS
            and not (is_oneimage and (f.endswith("_deblurred.png") or f.endswith("deblurred.png")))
        )

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        name = self.image_list[idx]
        if self.is_oneimage:
            image = _open_rgb(os.path.join(self.image_dir, name))
            return F.to_tensor(image), name

        image = _open_rgb(os.path.join(self.image_dir, "blur", name))
        label = _open_rgb(os.path.join(self.image_dir, "sharp", name))
        if self.transform:
            image, label = self.transform(image, label)
        else:
            image = F.to_tensor(image)
            label = F.to_tensor(label)

        if self.is_test:
            return image, label, name
        return image, label
