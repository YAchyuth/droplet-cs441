"""Review follow-ups: error-by-θ table (Phase 7), segmenter-box crops (Phase 7b), split similarity (Phase 1c).

    saved predictions, 2 seeds                     theta_table: one row per (training set, label-θ bin)
    ┌────────┬─────┬──────┐                        ┌───────┬──────────┬─────────────┬────────────┐
    │ x      │ θ_L │ pred │ ─┐ contact points      │ bin   │ n_points │ mean_signed │ seed0 / sd │
    │ x_s1   │ θ_R │ pred │ ─┴─ pooled, binned ──► │ 0-90  │ 2        │ seed mean   │ seed 0     │
    └────────┴─────┴──────┘    by label θ          └───────┴──────────┴─────────────┴────────────┘
"""
import numpy as np
import pandas as pd
import pytest

from src.phase1c_split_similarity import chance_share, nearest, one_frame_per_sample
from src.phase6_vit import real_table
from src.phase7_eval import theta_table
from src.phase7b_unet_bbox import box_iou, components, crop_geometry, match_drops, unet_crops


def test_box_iou_inclusive_pixels():
    assert box_iou((0, 0, 9, 9), (0, 0, 9, 9)) == 1.0
    assert box_iou((0, 0, 9, 9), (10, 0, 19, 9)) == 0.0              # adjacent boxes share no pixel
    assert box_iou((0, 0, 9, 9), (5, 0, 14, 9)) == pytest.approx(50 / 150)


def test_components_follow_the_mask_fit_rule():
    soft = np.zeros((40, 60))
    soft[5:15, 10:30] = 0.9            # 200 px drop
    soft[30:35, 40:45] = 0.9           # 25 px speck: below min_px
    soft[20:25, 50:60] = 0.49          # round(0.49 · 255) = 125 ≤ 127: not foreground
    assert components(soft, 127, 50) == [(10, 5, 29, 14)]


def test_match_attaches_labels_by_iou_and_crops_from_the_predicted_box():
    df = pd.DataFrame({"image_path": ["a.jpg", "a.jpg", "b.jpg"], "bbox_x0": [10, 100, 0], "bbox_y0": [5, 5, 0],
                       "bbox_x1": [29, 139, 9], "bbox_y1": [14, 24, 9]})
    boxes = {"a.jpg": [(12, 6, 31, 15), (300, 300, 310, 310)], "b.jpg": []}
    m = match_drops(df, boxes, 0.5)
    assert m.matched.tolist() == [True, False, False]
    assert m.iou.iloc[0] == pytest.approx(162 / 238)
    assert m.loc[0, ["px0", "py0", "px1", "py1"]].tolist() == [12, 6, 31, 15]
    u = unet_crops(m)
    assert len(u) == 1
    assert (u.cx.iloc[0], u.cy.iloc[0], u.bsize.iloc[0]) == crop_geometry(12, 6, 31, 15) == (21.5, 10.5, 20)


def test_crop_geometry_is_the_real_table_rule(tmp_path):
    p = tmp_path / "labels.csv"
    pd.DataFrame({"sample_id": ["7"], "split": ["val"], "label_ok": [True], "excluded": [False], "src_split": ["train"],
                  "name": ["7_1"], "bbox_x0": [10], "bbox_y0": [20], "bbox_x1": [49], "bbox_y1": [39],
                  "theta_L": [80.0], "theta_R": [85.0]}).to_csv(p, index=False)
    r = real_table("val", str(p)).iloc[0]
    assert (r["cx"], r["cy"], r["bsize"]) == crop_geometry(10, 20, 49, 39) == (29.5, 29.5, 40)


def test_nearest_cosine_and_self_exclusion():
    ref = np.eye(3)
    d, j = nearest(np.array([[1.0, 0, 0], [0.6, 0.8, 0]]), ref)
    assert j.tolist() == [0, 1] and d == pytest.approx([0.0, 0.2])
    d2, j2 = nearest(ref, ref, exclude_self=True)
    assert (j2 != np.arange(3)).all() and d2 == pytest.approx([1.0, 1.0, 1.0])


def test_chance_share_counts_ids_within_the_gap():
    ref = np.array([1, 2, 3, 50])
    assert chance_share(np.array([2]), ref, 1) == pytest.approx(3 / 4)
    assert chance_share(np.array([2]), ref, 1, exclude_self=True) == pytest.approx(2 / 3)


def test_one_frame_per_sample_prefers_the_plain_frame_in_the_requested_slot():
    df = pd.DataFrame({"sample_id": ["5", "5", "5", "6", "6", "7"], "frame": ["1", "3", "3", "2", "4", "3"],
                       "crop_side": [np.nan, "L", np.nan, np.nan, np.nan, "L"],
                       "family": ["plain", "n", "plain", "plain", "plain", "n"],
                       "excluded": [False, False, True, False, False, False], "name": list("abcdef")})
    f = one_frame_per_sample(df, 3).set_index("sid")
    assert f.loc[5, "name"] == "a"      # plain frame 3 excluded → nearest plain frame, before the frame-3 crop
    assert f.loc[6, "name"] == "d"      # frames 2 and 4 tie → the lower number
    assert f.loc[7, "name"] == "f"      # only a crop → the crop
    assert f.loc[5, "family"] == "n" and f.loc[6, "family"] == "plain"


def test_theta_table_bins_seed_mean_seed0_and_sd(tmp_path):
    base = pd.DataFrame({"name": ["a", "b", "c"], "theta_L": [30.0, 100.0, 150.0], "theta_R": [50.0, 130.0, 170.0]})
    base.assign(pred_L=[31.0, 98.0, 140.0], pred_R=[50.0, 128.0, 160.0]).to_csv(tmp_path / "x_test.csv", index=False)
    base.assign(pred_L=[33.0, 100.0, 146.0], pred_R=[52.0, 126.0, 166.0]).to_csv(tmp_path / "x_s1_test.csv", index=False)
    # signed errors, points ordered (L a, L b, L c, R a, R b, R c): seed 0 [1,-2,-10,0,-2,-10], seed 1 [3,0,-4,2,-4,-4]
    t = theta_table(["x", "x_s1"], [0, 90, 180], preds_dir=tmp_path).set_index("bin")
    assert set(t.run) == {"x"} and (t.seeds == 2).all()
    assert t.loc["0-90", "n_points"] == 2                                   # θ = 30, 50
    assert t.loc["0-90", "mean_signed"] == pytest.approx(1.5)
    assert t.loc["0-90", "mean_signed_seed0"] == pytest.approx(0.5)
    assert t.loc["0-90", "mean_signed_sd"] == pytest.approx(np.std([0.5, 2.5], ddof=1))
    assert t.loc[">=120", "n_points"] == 3                                  # θ = 150, 130, 170
    assert t.loc[">=120", "mean_signed"] == pytest.approx((-22 - 12) / 6)
    errs = [1, -2, -10, 0, -2, -10, 3, 0, -4, 2, -4, -4]
    assert t.loc["all", "mean_abs"] == pytest.approx(np.mean(np.abs(errs)))
    assert t.loc["all", "n_points"] == 6
