"""CIFAR-10 as float32 tensors in [0, 1], and the 24 Kodak photos."""
import glob

import numpy as np
import torch
import torchvision
from PIL import Image


def load_cifar10(root="data", train=True):
    ds = torchvision.datasets.CIFAR10(root, train=train, download=False)
    return torch.from_numpy(np.asarray(ds.data)).permute(0, 3, 1, 2).float().div_(255.0)


def batches(x, batch_size, shuffle=True, generator=None):
    n = x.size(0)
    idx = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for i in range(0, n, batch_size):
        yield x[idx[i:i + batch_size]]


def load_kodak(folder="data/kodak"):
    files = sorted(glob.glob(f"{folder}/*.png"))
    if len(files) != 24:
        raise FileNotFoundError(f"expected 24 PNG files in {folder}, found {len(files)}")
    return [torch.from_numpy(np.asarray(Image.open(f).convert("RGB"))).permute(2, 0, 1)[None].float() / 255.0
            for f in files]
