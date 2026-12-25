r"""Segmenter: model shapes, loss, split guard, angle-matching helpers.

    synthetic cap mask (θ known)            fit_mask ──► θ (fitted baseline)
         .-''-.                             fit_known_baseline(own line) ──► identical θ
        /      \                            fit_known_baseline(true line) ──► θ within 2°
    ───●────────●───  row y_b
"""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.data.splits import SPLITS_DIR, SplitLeakError
from src.geometry import to_image_coords
from src.measure.mask_fit import fit_mask
from src.train_segmenter import bbox_iou, fit_known_baseline, match_drops
from src.train.losses import bce_dice
from src.train.seg_model import UNet, predict_soft

FIT_CFG = yaml.safe_load(open("configs/data.yaml"))["mask_fit"]


def cap_mask(theta_deg: float, R: float = 60.0, size: int = 448, yb: float = 300.0, cx: float = 224.0,
             ss: int = 4) -> np.ndarray:
    """Anti-aliased (supersampled) gray mask of a circular cap with contact angle θ on row y_b."""
    b = R * np.cos(np.radians(theta_deg))  # center this far below the line (image rows grow downward)
    cy = yb + b
    g = (np.arange(size * ss) + 0.5) / ss - 0.5
    X, Y = np.meshgrid(g, g)
    inside = ((X - cx) ** 2 + (Y - cy) ** 2 <= R**2) & (Y <= yb)
    return (inside.reshape(size, ss, size, ss).mean((1, 3)) * 255).round().astype(np.uint8)


def test_unet_shapes_and_predict():
    m = UNet(base=8, depth=3)
    assert m(torch.zeros(2, 3, 64, 96)).shape == (2, 1, 64, 96)
    p = predict_soft(m, np.zeros((50, 70, 3), np.uint8), device="cpu")  # padded to /16 internally
    assert p.shape == (50, 70) and (p >= 0).all() and (p <= 1).all()


def test_bce_dice_lower_for_correct_prediction():
    y = torch.zeros(1, 1, 8, 8)
    y[..., 2:6, 2:6] = 1
    assert bce_dice(10 * (2 * y - 1), y) < bce_dice(-10 * (2 * y - 1), y)


@pytest.mark.skipif(not (SPLITS_DIR / "SHA256SUMS").exists(), reason="splits not frozen")
def test_segmenter_training_cannot_read_test():
    from src.train.datasets import D0SegDataset

    with pytest.raises(SplitLeakError):
        D0SegDataset("test", "train", crop=384, augment=True, d0_root="dataset")


@pytest.mark.skipif(not Path("dataset/train/images").exists(), reason="the private photos are not here")
def test_segmenter_training_sample():
    from src.train.datasets import D0SegDataset

    ds = D0SegDataset("train", "train", crop=384, augment=True, d0_root="dataset")
    x, y = ds[0]
    assert x.shape == (3, 384, 384) and x.dtype == torch.uint8 and y.shape == (1, 384, 384)
    assert 0 <= float(y.min()) and float(y.max()) <= 1


def test_bbox_iou_and_matching():
    assert bbox_iou((0, 0, 9, 9), (0, 0, 9, 9)) == pytest.approx(1.0)
    assert bbox_iou((0, 0, 9, 9), (10, 10, 19, 19)) == 0.0
    assert bbox_iou((0, 0, 9, 9), (5, 0, 14, 9)) == pytest.approx(50 / 150)
    gt = [(0, 0, 9, 9), (100, 100, 120, 120)]
    pr = [(101, 99, 121, 119), (1, 0, 10, 9), (300, 300, 310, 310)]
    assert match_drops(gt, pr, 0.5) == {0: 1, 1: 0}


@pytest.mark.parametrize("theta", [30.0, 90.0, 150.0])
def test_known_baseline_fit(theta):
    gray = cap_mask(theta)
    (f,) = fit_mask(gray, FIT_CFG)
    assert abs(f.L.theta - theta) < 2.0 and abs(f.R.theta - theta) < 2.0
    img_c = to_image_coords(f.contour, 448)
    own = fit_known_baseline(f.contour, img_c, 448, 448, FIT_CFG, f.baseline.origin, f.baseline.alpha)
    assert own["L"].theta == pytest.approx(f.L.theta, abs=1e-9)
    assert own["R"].theta == pytest.approx(f.R.theta, abs=1e-9)
    # true substrate line: image row 300 → math y = 447 − 300 (pixel centers), horizontal
    true = fit_known_baseline(f.contour, img_c, 448, 448, FIT_CFG, np.array([224.0, 447.0 - 300.0]), 0.0)
    assert abs(true["L"].theta - theta) < 2.0 and abs(true["R"].theta - theta) < 2.0
