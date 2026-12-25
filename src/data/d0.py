"""D0 loader: AK's own droplet photos + silhouette masks (read-only, data/raw/D0).

On-disk layout and file naming::

    data/raw/D0/
    ├── train/images/<name>.jpg   448×448 RGB photo
    ├── train/masks/<name>.jpg    448×448 JPEG mask (lossy: threshold, don't trust 0/255)
    ├── test/images/<name>.jpg
    └── test/masks/<name>.jpg

    <name> = <sample_id>_<frame>            e.g. 100_3     (single drop, smooth substrate)
           | <sample_id>_<frame>n_<side>    e.g. 650_6n_R  (L/R crop of a wide frame,
                                                            concrete-like substrate)

    image ──► mask (threshold at `mask_threshold`)
    ┌────────────┐      ┌────────────┐
    │   .-''-.   │      │   ██████   │
    │  (      )  │ ──►  │  ████████  │   True = droplet
    │──┴──────┴──│      │            │
    └────────────┘      └────────────┘

The folder `train`/`test` is the original split as delivered; it is recorded
as `src_split` and is **not** the frozen project split (that is made in make_splits.py
and lives in data/splits/).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

_NAME_RE = re.compile(r"^(?P<sample>\d+)_(?P<frame>\d+)(?:n_(?P<side>[LR]))?$")


@dataclass(frozen=True)
class D0Record:
    dataset: str
    sample_id: str
    frame: int
    crop_side: str  # "" for plain images, "L" / "R" for the n_L / n_R crops
    src_split: str  # folder the file came from: "train" or "test"
    path: Path
    mask_path: Path

    @property
    def name(self) -> str:
        return self.path.stem

    @property
    def family(self) -> str:
        """'n' for the L/R-crop concrete-substrate series, 'plain' otherwise."""
        return "n" if self.crop_side else "plain"


def parse_d0_name(stem: str) -> tuple[str, int, str]:
    """'650_6n_R' → ('650', 6, 'R');  '100_3' → ('100', 3, '')."""
    m = _NAME_RE.match(stem)
    if m is None:
        raise ValueError(f"unrecognised D0 file name: {stem!r}")
    return m["sample"], int(m["frame"]), m["side"] or ""


def list_d0(root: Path | str) -> list[D0Record]:
    """All D0 image/mask pairs under ``root``, sorted by (src_split, sample, frame, side)."""
    root = Path(root)
    recs: list[D0Record] = []
    for src_split in ("train", "test"):
        for img in (root / src_split / "images").glob("*.jpg"):
            mask = root / src_split / "masks" / img.name
            if not mask.exists():
                raise FileNotFoundError(f"mask missing for {img}")
            sample, frame, side = parse_d0_name(img.stem)
            recs.append(D0Record("D0", sample, frame, side, src_split, img, mask))
    recs.sort(key=lambda r: (r.src_split, int(r.sample_id), r.frame, r.crop_side))
    return recs


def load_image(rec: D0Record) -> np.ndarray:
    """RGB uint8 array (H, W, 3), image coordinates."""
    return np.asarray(Image.open(rec.path).convert("RGB"))


def load_mask_gray(rec: D0Record) -> np.ndarray:
    """Raw grayscale mask (H, W) uint8, before thresholding."""
    return np.asarray(Image.open(rec.mask_path).convert("L"))


def load_mask(rec: D0Record, threshold: int) -> np.ndarray:
    """Boolean droplet mask (H, W): gray > threshold."""
    return load_mask_gray(rec) > threshold
