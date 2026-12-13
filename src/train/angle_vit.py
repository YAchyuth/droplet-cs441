r"""ViT contact-angle regressor: RGB drop crop → (θ_L, θ_R).

    image (448² real or 512² synthetic) + drop bbox (from the mask / analytic contour)
         ┌──────────────────────────┐
         │      ┌─────────┐         │   crop: square, side S = m·max(w, h), centred on the bbox,
         │      │  .-''-. │         │         m = 1.5 (train: m·U(0.85, 1.15), centre ± 6 % of S)
         │      │ ●──────●│ h       │   → 224 × 224, ImageNet-normalised
         │      └─────────┘         │
         │═══════════ w ════════════│   hflip (p = ½) mirrors the drop: θ_L ↔ θ_R swapped
         └──────────────────────────┘   no rotation (it would change θ relative to the substrate)

    crop ─► DINOv2-S/14 (+ 4 registers) ─► [CLS ‖ mean(patch tokens)] ─► LN ─► MLP ─► σ ─► (θ_L, θ_R)/180°
    loss = smooth-L1 on θ/180 (β = 0.02 ≈ 3.6°)

TTA at evaluation: average of the crop and its mirror (with the two outputs swapped back).
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def square_crop(img: np.ndarray, cx: float, cy: float, side: float, out: int) -> np.ndarray:
    """Square crop centred at (cx, cy) (image px), replicate-padded at the borders, resized to out²."""
    H, W = img.shape[:2]
    s = max(int(round(side)), 4)
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    pl, pt = max(0, -x0), max(0, -y0)
    pr, pb = max(0, x0 + s - W), max(0, y0 + s - H)
    if pl or pt or pr or pb:
        img = cv2.copyMakeBorder(img, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
        x0, y0 = x0 + pl, y0 + pt
    c = img[y0:y0 + s, x0:x0 + s]
    return cv2.resize(c, (out, out), interpolation=cv2.INTER_AREA if s > out else cv2.INTER_CUBIC)


class DropCrops(Dataset):
    """Rows need: image_path, theta_L, theta_R, cx, cy, bsize (bbox max side, px).

    Columns are read with r["..."]: a pandas row's ``.size`` attribute is its length, not a column.
    """

    def __init__(self, df: pd.DataFrame, *, train: bool, margin: float = 1.5, out: int = 224, aug: dict | None = None):
        self.df = df.reset_index(drop=True)
        self.train, self.margin, self.out = train, margin, out
        self.aug = aug or {}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        r = self.df.iloc[i]
        img = np.asarray(Image.open(r["image_path"]).convert("RGB"))
        tL, tR = float(r["theta_L"]), float(r["theta_R"])
        side = self.margin * float(r["bsize"])
        cx, cy = float(r["cx"]), float(r["cy"])
        if self.train:
            rng = np.random.default_rng(int(torch.randint(2**31, (1,)).item()))
            a = self.aug
            side *= rng.uniform(1 - a.get("scale", 0.15), 1 + a.get("scale", 0.15))
            cx += rng.uniform(-1, 1) * a.get("shift", 0.06) * side
            cy += rng.uniform(-1, 1) * a.get("shift", 0.06) * side
            x = square_crop(img, cx, cy, side, self.out).astype(np.float32) / 255.0
            if rng.random() < 0.5:
                x, tL, tR = x[:, ::-1], tR, tL
            x = photometric(x, rng, a)
        else:
            x = square_crop(img, cx, cy, side, self.out).astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        y = np.array([tL, tR], np.float32) / 180.0
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))), torch.from_numpy(y)


def photometric(x: np.ndarray, rng: np.random.Generator, a: dict) -> np.ndarray:
    """Colour jitter (brightness, contrast, saturation, hue via channel mixing), grayscale, blur, noise."""
    b = a.get("color", 0.3)
    x = x * rng.uniform(1 - b, 1 + b)                                   # brightness
    m = x.mean()
    x = (x - m) * rng.uniform(1 - b, 1 + b) + m                          # contrast
    g = x.mean(axis=2, keepdims=True)
    x = (x - g) * rng.uniform(1 - b, 1 + b) + g                          # saturation
    if rng.random() < a.get("hue_p", 0.3):                               # hue-ish: random channel mixing
        M = np.eye(3, dtype=np.float32) + rng.normal(0, a.get("hue_mix", 0.08), (3, 3)).astype(np.float32)
        x = x @ M.T
    if rng.random() < a.get("channel_shuffle_p", 0.2):
        x = x[..., rng.permutation(3)]
    if rng.random() < a.get("gray_p", 0.1):
        x = np.repeat(x.mean(axis=2, keepdims=True), 3, axis=2)
    if rng.random() < a.get("blur_p", 0.3):
        s = rng.uniform(0.1, a.get("blur_max", 1.5))
        x = cv2.GaussianBlur(x, (0, 0), s)
    if rng.random() < a.get("noise_p", 0.2):
        x = x + rng.normal(0, rng.uniform(0.005, 0.03), x.shape).astype(np.float32)
    return np.clip(x, 0, 1).astype(np.float32)


class AngleViT(nn.Module):
    def __init__(self, backbone: str = "facebook/dinov2-with-registers-small"):
        super().__init__()
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(backbone)
        d = self.backbone.config.hidden_size
        self.n_reg = int(getattr(self.backbone.config, "num_register_tokens", 0) or 0)
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(pixel_values=x).last_hidden_state
        z = torch.cat([h[:, 0], h[:, 1 + self.n_reg:].mean(1)], dim=-1)
        return torch.sigmoid(self.head(z))


@torch.no_grad()
def predict(model: nn.Module, dl, device, tta: bool = True) -> np.ndarray:
    """(N, 2) predicted angles in degrees; TTA = mean of crop and mirrored crop (outputs swapped back)."""
    model.eval()
    out = []
    for x, _ in dl:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(x).float()
            if tta:
                q = model(x.flip(-1)).float()[:, [1, 0]]
                p = (p + q) / 2
        out.append(p.cpu().numpy() * 180.0)
    return np.concatenate(out) if out else np.zeros((0, 2))
