r"""Integrity of the frozen real-data splits and of the mask-fitted label table.

    dataset/{train,test}/images  ──►  data/splits/d0_{train,val,test}.csv  ──►  data/labels/real_drops.csv
          (delivered folders)            (frozen by sample id)                 (one row per drop)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPLITS = Path("data/splits")
LABELS = Path("data/labels/real_drops.csv")
TAGS = Path("data/labels/test_substrate_tags.csv")
LEAKING_IDS = {"48", "521", "541", "551", "561", "571", "581", "591", "601", "611", "631"}

pytestmark = pytest.mark.skipif(not (SPLITS / "SHA256SUMS").exists(), reason="splits not frozen yet")
needs_photos = pytest.mark.skipif(not Path("dataset/train/images").exists(), reason="the private photos are not here")


@pytest.fixture(scope="module")
def frames() -> pd.DataFrame:
    return pd.concat([pd.read_csv(SPLITS / f"d0_{s}.csv", dtype={"sample_id": str}) for s in ("train", "val", "test")],
                     ignore_index=True)


@needs_photos
def test_split_files_point_at_existing_dataset_files(frames):
    assert frames.path.str.startswith("dataset/").all()
    missing = [p for p in list(frames.path) + list(frames.mask_path) if not Path(p).exists()]
    assert not missing, missing[:5]


@needs_photos
def test_every_dataset_image_is_in_exactly_one_split(frames):
    on_disk = {(s, p.stem) for s in ("train", "test") for p in Path(f"dataset/{s}/images").glob("*.jpg")}
    listed = list(zip(frames.src_split, frames.name))
    assert len(listed) == len(set(listed))
    assert set(listed) == on_disk


def test_delivered_test_folder_and_leaking_ids_are_test(frames):
    assert (frames.loc[frames.src_split == "test", "split"] == "test").all()
    assert (frames.loc[frames.sample_id.isin(LEAKING_IDS), "split"] == "test").all()
    owners = frames.groupby("sample_id").split.nunique()
    assert (owners == 1).all()


@pytest.mark.skipif(not LABELS.exists(), reason="labels not computed yet")
def test_label_table_consistent(frames):
    d = pd.read_csv(LABELS, dtype={"sample_id": str})
    assert not d.duplicated(["src_split", "name", "drop"]).any()
    ok = d.valid_L & d.valid_R & d.confident_L & d.confident_R & ~d.excluded
    assert (d.label_ok == ok).all()
    lab = d[d.label_ok]
    for s in ("L", "R"):
        assert lab[f"theta_{s}"].between(0, 180, inclusive="neither").all()
    # every drop's split matches its frame's frozen split
    m = d.merge(frames[["src_split", "name", "split"]], on=["src_split", "name"], suffixes=("", "_frame"))
    assert len(m) == len(d) and (m.split == m.split_frame).all()
    assert (d.in_delivered_test == (d.src_split == "test")).all()
    assert (d.gt_source == "mask_fit").all()
    # bounding boxes inside the 448×448 frame
    assert d[["bbox_x0", "bbox_y0"]].min().min() >= 0 and d[["bbox_x1", "bbox_y1"]].max().max() <= 447
    assert np.isfinite(lab[["cp_L_x", "cp_L_y", "cp_R_x", "cp_R_y"]].to_numpy()).all()


@pytest.mark.skipif(not TAGS.exists(), reason="test substrate tags not written yet")
def test_every_test_sample_is_tagged(frames):
    t = pd.read_csv(TAGS, dtype={"sample_id": str})
    assert set(t.sample_id) == set(frames.loc[frames.split == "test", "sample_id"])
    assert set(t.substrate_tag) <= {"porous", "smooth"}
