r"""Small U-Net for drop silhouettes (front-lit photos and diffusion renders).

    RGB (B,3,H,W) ──► enc 32 ─► enc 64 ─► enc 128 ─► enc 256 ─► bottleneck 512
                        │         │         │          │             │
                        └─skip────┴─skip────┴─skip─────┴─skip──► dec ... ─► 1×1 conv ─► logit (B,1,H,W)

    sigmoid(logit) is a soft drop mask; its 0.5 level is the sub-pixel silhouette that
    data/mask_fit.py turns into θ_L, θ_R exactly as it did for the D0 mask-fit labels.
    Fully convolutional: trained on 384 px crops of 448 px D0 photos, run on 512 px renders
    (H, W must be multiples of 16).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, base: int = 32, depth: int = 4):
        super().__init__()
        ch = [base * 2**i for i in range(depth + 1)]
        self.enc = nn.ModuleList([_block(3, ch[0])] + [_block(ch[i], ch[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([_block(2 * ch[i], ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.head(x)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize(x: torch.Tensor) -> torch.Tensor:
    """uint8-range or [0,1] RGB batch (B,3,H,W) → normalised float."""
    x = x.float()
    if x.max() > 1.5:
        x = x / 255.0
    m = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


@torch.no_grad()
def predict_soft(model: nn.Module, img: np.ndarray, device: str = "cuda") -> np.ndarray:
    """Soft mask (H, W) in [0, 1] for one RGB uint8 image; pads to a multiple of 16, hflip-averaged."""
    H, W = img.shape[:2]
    ph, pw = (-H) % 16, (-W) % 16
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].to(device)
    x = F.pad(normalize(x), (0, pw, 0, ph), mode="reflect")
    model.eval()
    p = torch.sigmoid(model(x)) + torch.sigmoid(model(x.flip(-1))).flip(-1)
    return (p[0, 0, :H, :W] / 2).float().cpu().numpy()
