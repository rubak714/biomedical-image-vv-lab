"""A small U-Net that sorts every pixel into background, inside or border."""

# Code written by Claude (AI). Idea and direction: Rubaiya.

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from torch import nn

from vvlab.segment import drop_small

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
DEFAULT_MODEL = MODEL_DIR / "unet_robust.pt"


def _block(a: int, b: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
        nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
    )  # fmt: skip


class SmallUNet(nn.Module):
    """Three steps down, three steps up. Small enough to train on a CPU."""

    def __init__(self, width: int = 16):
        super().__init__()
        w = [width, width * 2, width * 4, width * 8]
        self.down = nn.ModuleList([_block(1, w[0]), _block(w[0], w[1]), _block(w[1], w[2])])
        self.bottom = _block(w[2], w[3])
        self.up = nn.ModuleList([_block(w[3] + w[2], w[2]), _block(w[2] + w[1], w[1]),
                                 _block(w[1] + w[0], w[0])])  # fmt: skip
        self.out = nn.Conv2d(w[0], 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kept = []
        for block in self.down:
            x = block(x)
            kept.append(x)
            x = nn.functional.max_pool2d(x, 2)
        x = self.bottom(x)
        for block in self.up:
            x = nn.functional.interpolate(x, scale_factor=2, mode="nearest")
            x = block(torch.cat([x, kept.pop()], 1))
        return self.out(x)


def normalise(image: np.ndarray) -> np.ndarray:
    """Bring dark and bright images to the same scale before the network sees them."""
    low, high = np.percentile(image, (1, 99.8))
    x = (image.astype(np.float32) - low) / max(high - low, 1.0)
    return np.clip(x, -0.5, 1.5).astype(np.float32)


@functools.lru_cache(maxsize=4)
def load_model(path: str) -> SmallUNet:
    model = SmallUNet()
    # weights_only: a model file must never be able to run code on the computer.
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return model.eval()


@functools.lru_cache(maxsize=4)
def model_hash(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def predict(image: np.ndarray, model: SmallUNet) -> np.ndarray:
    """Probabilities for background, inside and border, each the size of the image."""
    x = normalise(image)
    h, w = x.shape
    x = np.pad(x, ((0, -h % 8), (0, -w % 8)), mode="reflect")
    with torch.inference_mode():
        p = torch.softmax(model(torch.from_numpy(x)[None, None]), 1)[0].numpy()
    return p[:, :h, :w]


def to_labels(p: np.ndarray, seed_limit: float = 0.7, mask_limit: float = 0.5) -> np.ndarray:
    """Turn probabilities into numbered nuclei. The sure inside parts are the seeds."""
    mask = 1 - p[0] > mask_limit
    seeds = drop_small(ndi.label(p[1] > seed_limit)[0], 8)
    return drop_small(watershed(-p[1], seeds, mask=mask))


def unet(image: np.ndarray, path: str | Path = DEFAULT_MODEL) -> np.ndarray:
    return to_labels(predict(image, load_model(str(path))))
