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

from src.phase7_eval import theta_table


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
