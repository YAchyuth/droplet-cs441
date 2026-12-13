"""Phase 7 seed aggregation: runs <name>, <name>_s1, <name>_s2 → one row per training set.

    results_table.csv (one row per run)            results_by_trainset.csv (one row per training set)
    ┌──────────────┬──────────┐                    ┌──────────┬─────────┬──────────────┬─────────────────────┐
    │ c_filt_t5    │ test 4.0 │ ─┐                 │ run      │ n_seeds │ test mean±sd │ CI / test_mae_s0    │
    │ c_filt_t5_s1 │ test 5.0 │ ─┼── groupby base ─► c_filt_t5 │ 3       │ 5.0 ± 1.0    │ from seed 0 only    │
    │ c_filt_t5_s2 │ test 6.0 │ ─┘                 └──────────┴─────────┴──────────────┴─────────────────────┘
    └──────────────┴──────────┘
"""
import numpy as np
import pandas as pd

from src.phase7_eval import aggregate, base_of, ci_halfwidths


def _row(run, test, lo, hi, n_train=746):
    return dict(run=run, train="set:x", n_train=n_train, val_mae=test - 0.5, test_mae=test, test_mae_L=test,
                test_mae_R=test, testall_mae=test + 1, porous_mae=test + 2, smooth_mae=test - 1, test_ci_lo=lo,
                test_ci_hi=hi, testall_ci_lo=lo, testall_ci_hi=hi, test_n=60, testall_n=200, porous_n=127,
                smooth_n=73)


def test_base_of():
    assert base_of("c_filt_t5_s2") == "c_filt_t5"
    assert base_of("e_real500_s1") == "e_real500"
    assert base_of("n_all") == "n_all"            # '_all' is not a seed suffix
    assert base_of("a_geom") == "a_geom"


def test_aggregate_means_sd_and_seed0_ci():
    tab = pd.DataFrame([_row("c_filt_t5", 4.0, 3.5, 4.8), _row("c_filt_t5_s1", 5.0, 4.0, 6.0),
                        _row("c_filt_t5_s2", 6.0, 5.0, 7.0), _row("e_real", 2.0, 1.6, 2.5, n_train=3474)])
    agg = aggregate(tab).set_index("run")
    c = agg.loc["c_filt_t5"]
    assert c.n_seeds == 3 and np.isclose(c.test_mae, 5.0) and np.isclose(c.test_sd, 1.0)
    assert np.isclose(c.test_ci_lo, 3.5) and np.isclose(c.test_ci_hi, 4.8)      # seed-0 interval, not averaged
    assert np.isclose(c.test_mae_s0, 4.0)
    e = agg.loc["e_real"]
    assert e.n_seeds == 1 and np.isnan(e.test_sd) and e.n_train == 3474
    hw = ci_halfwidths(agg.loc[["c_filt_t5"]])
    assert np.allclose(hw[:, 0], [0.5, 0.8])                                     # (s0 − lo, hi − s0)
