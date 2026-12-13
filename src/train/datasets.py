r"""Datasets for training. Every loader goes through data/splits.load_split, so test / D0-M
can never be read for training (SplitLeakError).

    D0SegDataset: (photo, silhouette) pairs from the frozen D0 split
        photo (448×448 RGB) ──augment──► random crop c×c, hflip, scale jitter, colour jitter
        mask  (JPEG gray)   ──same geometric ops──► soft target gray / 255 (keeps the
                                                     anti-aliased edge, so the 0.5 level is sub-pixel)
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data.d0 import list_d0, load_image, load_mask_gray
from src.data.splits import load_split


class D0SegDataset(Dataset):
    def __init__(self, split: str, purpose: str, *, crop: int, augment: bool, d0_root: str):
        df = load_split(split, purpose=purpose)
        recs = {(r.src_split, r.name): r for r in list_d0(d0_root)}
        self.recs = [recs[(s, n)] for s, n in zip(df.src_split, df.name)]
        self.crop, self.augment = crop, augment

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.recs[i]
        img = load_image(rec)
        m = load_mask_gray(rec).astype(np.float32) / 255.0
        if self.augment:
            # torch's RNG is reseeded per worker and per epoch (and seeded by the training script)
            rng = np.random.default_rng(int(torch.randint(2**31, (1,)).item()))
            s = rng.uniform(0.8, 1.25)
            if abs(s - 1) > 0.02:
                n = int(round(img.shape[0] * s))
                img = np.asarray(Image.fromarray(img).resize((n, n), Image.BICUBIC))
                m = np.asarray(Image.fromarray(m).resize((n, n), Image.BILINEAR))
            c = min(self.crop, img.shape[0])
            y0, x0 = rng.integers(0, img.shape[0] - c + 1), rng.integers(0, img.shape[1] - c + 1)
            img, m = img[y0:y0 + c, x0:x0 + c], m[y0:y0 + c, x0:x0 + c]
            if rng.random() < 0.5:
                img, m = img[:, ::-1], m[:, ::-1]
            f = img.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25)  # brightness / contrast
            f = f[..., rng.permutation(3)] if rng.random() < 0.3 else f  # channel shuffle: colour invariance
            img = np.clip(f, 0, 255).astype(np.uint8)
            if c < self.crop:  # pad small (downscaled) images
                p = self.crop - c
                img = np.pad(img, ((0, p), (0, p), (0, 0)), mode="reflect")
                m = np.pad(m, ((0, p), (0, p)), mode="reflect")
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
        return x, torch.from_numpy(np.ascontiguousarray(m))[None]
