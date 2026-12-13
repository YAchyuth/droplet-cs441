r"""Phase 1a — freeze the real-data splits (by sample id) for this repo.

    dataset/{train,test}/images/<sample>_<frame>[n_<L|R>].jpg
                │
                ▼  one sample id = one physical drop set-up, shot against 6 backdrops
    ┌───────────────────────────────────────────────────────────────────────────┐
    │ sample 48 : 48_1 48_2 48_3 48_4 48_5 48_6   ─► ALL frames in ONE split   │
    │ sample 97 : 97_1 ... 97_6                   ─► (train | val | test)       │
    └───────────────────────────────────────────────────────────────────────────┘

    test  = every sample id that has an image in the delivered test/ folder
            (66 ids; pulls the 125 train-folder frames of the 11 leaking ids into test)
    val   = 10 % of the remaining sample ids (stratified plain / n-series), seed 0
    train = the rest
    excluded frames (never used anywhere): misaligned masks (frame IoU < 0.90),
            byte-identical duplicate images, 2 manual (train/48_1, test/211_3)

The assignment is inherited unchanged from the user-approved freeze of 2026-10-27
(/home/aky3/droplet, WORKLOG "splits FROZEN"); this script only rewrites the paths to
this repo's ``dataset/`` folder and re-hashes the files.

Usage:  python -m src.phase1_splits --config configs/phase1_data.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from src.data.splits import sha256


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/phase1_data.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    src = Path(cfg["inherited_manifest"])
    out = Path(cfg["splits_dir"])
    out.mkdir(parents=True, exist_ok=True)
    keep = Path("data/inherited")
    keep.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(src, dtype={"sample_id": str, "session_id": str})
    df.to_csv(keep / "manifest_2026-10-27.csv", index=False)
    old_root = cfg["inherited_root"].rstrip("/") + "/"
    new_root = cfg["dataset_root"].rstrip("/") + "/"
    for col in ("path", "mask_path"):
        assert df[col].str.startswith(old_root).all(), col
        df[col] = new_root + df[col].str[len(old_root):]
    missing = [p for p in list(df.path) + list(df.mask_path) if not Path(p).exists()]
    assert not missing, f"{len(missing)} files missing, e.g. {missing[:3]}"
    lines = []
    for split in ("train", "val", "test"):
        part = df[df.split == split].reset_index(drop=True)
        f = out / f"d0_{split}.csv"
        part.to_csv(f, index=False)
        lines.append(f"{sha256(f)}  {f.name}")
        print(f"{split}: {part.sample_id.nunique()} samples, {len(part)} images "
              f"({int((~part.excluded).sum())} kept, {int(part.excluded.sum())} excluded)")
    # no sample id may appear in two splits
    owners = df.groupby("sample_id").split.nunique()
    assert (owners == 1).all(), owners[owners > 1]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print((out / "SHA256SUMS").read_text())


if __name__ == "__main__":
    main()
