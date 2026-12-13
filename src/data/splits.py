"""Frozen D0 splits and the guard that keeps held-out data out of training.

    data/splits/
    ├── d0_train.csv  d0_val.csv  d0_test.csv     one row per image (manifest columns)
    └── SHA256SUMS                                 written once at freeze time

    split by sample_id (= one physical drop setup; all backdrop frames k=1..6
    and all n_L / n_R crops of a sample land in the same split):

        sample 48: 48_1 48_2 48_3 48_4 48_5 48_6 ──► all test
        sample 97: 97_1 ... 97_6                 ──► all train (or all val)

    purpose      may read
    ─────────    ─────────────────────
    train        train, val            ┐ "training purposes": anything that
    finetune     train, val            │ fits weights, tunes τ, or picks
    threshold    train, val            │ a model (WORKFLOW §5)
    select       train, val            ┘
    eval         train, val, test, d0m

Every load re-hashes the split file against SHA256SUMS, so a silently edited
split fails loudly.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

SPLITS_DIR = Path("data/splits")
SPLITS = ("train", "val", "test", "d0m")
HELD_OUT = frozenset({"test", "d0m"})
TRAINING_PURPOSES = frozenset({"train", "finetune", "threshold", "select"})
PURPOSES = TRAINING_PURPOSES | {"eval"}


class SplitLeakError(RuntimeError):
    """Raised when a training purpose asks for held-out data."""


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_sums(splits_dir: Path) -> dict[str, str]:
    sums = {}
    for line in (splits_dir / "SHA256SUMS").read_text().splitlines():
        h, name = line.split(maxsplit=1)
        sums[name.strip()] = h
    return sums


def load_split(
    split: str, *, purpose: str, splits_dir: Path | str = SPLITS_DIR, include_excluded: bool = False
) -> pd.DataFrame:
    """Rows of one frozen D0 split. Raises SplitLeakError if ``purpose`` may not see it."""
    if purpose not in PURPOSES:
        raise ValueError(f"unknown purpose {purpose!r}; expected one of {sorted(PURPOSES)}")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    if purpose in TRAINING_PURPOSES and split in HELD_OUT:
        raise SplitLeakError(f"purpose={purpose!r} must never read split={split!r}")
    splits_dir = Path(splits_dir)
    path = splits_dir / f"d0_{split}.csv"
    expected = read_sums(splits_dir).get(path.name)
    if expected is None:
        raise FileNotFoundError(f"{path.name} not listed in {splits_dir / 'SHA256SUMS'}")
    if sha256(path) != expected:
        raise RuntimeError(f"{path} does not match its frozen SHA-256; splits were modified")
    df = pd.read_csv(path, dtype={"sample_id": str, "session_id": str})
    assert (df.split == split).all(), f"{path} contains rows from other splits"
    if purpose in TRAINING_PURPOSES:
        assert not df.split.isin(HELD_OUT).any()
    return df if include_excluded else df[~df.excluded].reset_index(drop=True)
