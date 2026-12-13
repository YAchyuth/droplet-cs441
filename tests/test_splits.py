"""Frozen splits: files exist, hashes match, and no sample id is in two splits.

    sample ids ─┬─► train ─┐
                ├─► val   ─┼─► pairwise disjoint (else SplitLeakError); SHA-256 of each csv pinned
                └─► test  ─┘
"""

from pathlib import Path

import pandas as pd
import pytest

from src.data.splits import SPLITS_DIR, SplitLeakError, load_split, sha256


def _freeze(tmp_path: Path) -> Path:
    lines = []
    for s in ("train", "val", "test"):
        p = tmp_path / f"d0_{s}.csv"
        pd.DataFrame({"sample_id": ["1", "2"], "split": [s, s], "excluded": [False, True]}).to_csv(p, index=False)
        lines.append(f"{sha256(p)}  {p.name}")
    (tmp_path / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return tmp_path


@pytest.mark.parametrize("purpose", ["train", "finetune", "threshold", "select"])
def test_training_purposes_cannot_read_test(tmp_path, purpose):
    d = _freeze(tmp_path)
    with pytest.raises(SplitLeakError):
        load_split("test", purpose=purpose, splits_dir=d)
    with pytest.raises(SplitLeakError):
        load_split("d0m", purpose=purpose, splits_dir=d)
    assert len(load_split("train", purpose=purpose, splits_dir=d)) == 1  # excluded row dropped


def test_eval_can_read_test(tmp_path):
    d = _freeze(tmp_path)
    assert len(load_split("test", purpose="eval", splits_dir=d, include_excluded=True)) == 2


def test_modified_split_is_rejected(tmp_path):
    d = _freeze(tmp_path)
    with open(d / "d0_val.csv", "a") as f:
        f.write("3,val,False\n")
    with pytest.raises(RuntimeError, match="SHA-256"):
        load_split("val", purpose="train", splits_dir=d)


def test_unknown_purpose_rejected(tmp_path):
    with pytest.raises(ValueError):
        load_split("train", purpose="whatever", splits_dir=_freeze(tmp_path))


@pytest.mark.skipif(not (SPLITS_DIR / "SHA256SUMS").exists(), reason="splits not frozen yet")
def test_frozen_d0_splits_are_disjoint_by_sample():
    ids = {s: set(load_split(s, purpose="eval", include_excluded=True).sample_id) for s in ("train", "val", "test")}
    assert not ids["train"] & ids["val"]
    assert not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]
