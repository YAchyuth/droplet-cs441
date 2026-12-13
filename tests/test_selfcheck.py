r"""Phase 5 self-check: a perfect "segmentation" (the analytic mask itself) must give back the exact labels.

        analytic mask ──► (as soft mask) ──► known-baseline side circles ──► θ̂ ≈ θ_label
            .-'''-.
          .'       '.     |Δθ| < 0.5° on circles and two-arc drops, θ in [10°, 170°]
     ────●───────────●────
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src import phase5_selfcheck as sc

CONTOURS = Path("outputs/phase3/contours.parquet")


@pytest.fixture(scope="module")
def rows():
    if not CONTOURS.exists():
        pytest.skip("Phase 3 contours not built")
    d = pd.read_parquet(CONTOURS)
    pick = [d[d.family == "circle"].theta_L.idxmin(), d[d.family == "circle"].theta_L.idxmax(),
            d[d.family == "two_arc"].index[0], d[d.family == "two_arc"].index[1]]
    return d.loc[pick]


def test_perfect_mask_returns_labels(rows):
    fit_cfg = yaml.safe_load(Path("configs/phase1_data.yaml").read_text())["mask_fit"]
    band = yaml.safe_load(Path("configs/phase5_selfcheck.yaml").read_text())["kb_band_px"]
    sc._init(fit_cfg, band)
    for r in rows.itertuples():
        job = {"id": r.id, "mask_path": r.mask_path, "soft_path": r.mask_path,
               **{k: float(getattr(r, k)) for k in ("bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1", "origin_x", "origin_y",
                                                    "tilt_deg")}}
        out = sc.measure_one(job)
        assert out["iou"] > 0.999
        for s in ("L", "R"):
            assert out[f"valid_{s}"], (r.id, s, out)
            assert abs(out[f"theta_hat_{s}"] - getattr(r, f"theta_{s}")) < 0.5, (r.id, s, out)
            assert abs(out[f"theta_instr_{s}"] - getattr(r, f"theta_{s}")) < 0.5


def test_offset_mask_is_rejected(rows):
    """A drop drawn 6 px too low against the analytic line changes θ̂ by more than τ = 3° somewhere."""
    from PIL import Image

    fit_cfg = yaml.safe_load(Path("configs/phase1_data.yaml").read_text())["mask_fit"]
    sc._init(fit_cfg, 5.0)
    r = rows.iloc[2]
    m = np.asarray(Image.open(r.mask_path).convert("L"))
    shifted = np.zeros_like(m)
    shifted[6:] = m[:-6]
    p = Path(pytest.importorskip("tempfile").mkdtemp()) / "shifted.png"
    Image.fromarray(shifted).save(p)
    job = {"id": r.id, "mask_path": r.mask_path, "soft_path": str(p),
           **{k: float(r[k]) for k in ("bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1", "origin_x", "origin_y", "tilt_deg")}}
    out = sc.measure_one(job)
    d = max(abs(out["theta_hat_L"] - r.theta_L), abs(out["theta_hat_R"] - r.theta_R))
    assert not np.isfinite(d) or d > 3.0
