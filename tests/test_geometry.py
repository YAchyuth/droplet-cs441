"""Geometry tests (CLAUDE.md §3): every θ function against the closed form, incl. θ = 10°, 90°, 170°.

    circle:   cos θ = b / R,  contact x = ±√(R² − b²),  θ < 90° ⇔ b > 0 (centre below the substrate)
    two_arc:  per side (R_side, b_side = R_side cos θ_side); θ_L = θ_R reduces exactly to the circle
    tangent:  a one-sided chord at each contact point reproduces the analytic θ (0.01°)
    sampler:  Phase 3 drops fit the 512² canvas, θ marginals uniform, apex height ≥ 12 px
"""

import numpy as np
import pytest
import yaml

from src import phase3_contours as P3
from src.geometry.circle import circle_profile, theta_from_bR
from src.geometry.ellipse import ellipse_profile
from src.geometry.parabola import parabola_profile
from src.geometry.profile import numeric_contact_angles
from src.geometry.sampler import load_sample, sample_drop, save_sample
from src.geometry.tilt import chord_angle, transform
from src.geometry.two_arc import two_arc_profile

THETAS = [5.0, 10.0, 20.0, 45.0, 89.0, 90.0, 91.0, 120.0, 160.0, 170.0, 175.0]
EDGE = [10.0, 90.0, 170.0]


def all_profiles():
    for th in THETAS:
        yield circle_profile(th, 40.0)
        yield ellipse_profile(th, 40.0, 0.8)
        yield ellipse_profile(th, 40.0, 1.2)
        if th < 90:
            yield parabola_profile(th, 40.0)
        for th_R in (th, 10.0, 30.0, 150.0, 170.0):
            yield two_arc_profile(th, th_R, 80.0)


# ---- closed forms (CLAUDE.md §3) -------------------------------------------------------------

@pytest.mark.parametrize("theta", list(np.linspace(1, 179, 37)) + EDGE)
def test_circle_theta_from_b_R(theta):
    R = 37.5
    b = R * np.cos(np.radians(theta))
    assert theta_from_bR(b, R) == pytest.approx(theta, abs=1e-9)
    p = circle_profile(theta, 25.0)
    assert theta_from_bR(-p.params["yc"], p.params["R"]) == pytest.approx(theta, abs=1e-9)


@pytest.mark.parametrize("theta", EDGE)
def test_circle_contacts_and_sign_convention(theta):
    a = 30.0
    p = circle_profile(theta, a)
    sp = P3.side_params(p)
    R, b = sp["R_L"], sp["b_L"]
    assert np.degrees(np.arccos(b / R)) == pytest.approx(theta, abs=1e-9)
    # contact points at x = ± sqrt(R² − b²) from the centre's x (= 0 here)
    assert p.x_R == pytest.approx(np.sqrt(R**2 - b**2), abs=1e-9)
    assert p.x_L == pytest.approx(-np.sqrt(R**2 - b**2), abs=1e-9)
    # b > 0 (centre below the line) ⇔ θ < 90°;  b < 0 ⇔ θ > 90°
    if theta < 90:
        assert b > 0
    elif theta > 90:
        assert b < 0
    else:
        assert b == pytest.approx(0.0, abs=1e-9)
    assert p.height == pytest.approx(R - b, rel=1e-12)


@pytest.mark.parametrize("th_L,th_R", [(10.0, 10.0), (10.0, 40.0), (90.0, 90.0), (60.0, 90.0), (170.0, 170.0),
                                       (140.0, 170.0), (10.0, 170.0), (35.0, 120.0)])
def test_two_arc_side_circles_closed_form(th_L, th_R):
    w = 120.0
    p = two_arc_profile(th_L, th_R, w)
    sp = P3.side_params(p)
    xa = p.params["x_apex"]
    for side, th, x_c in (("L", th_L, p.x_L), ("R", th_R, p.x_R)):
        R, b = sp[f"R_{side}"], sp[f"b_{side}"]
        assert np.degrees(np.arccos(b / R)) == pytest.approx(th, abs=1e-9)
        # the side circle (centre (x_apex, −b)) passes through its contact point and the apex
        assert np.hypot(x_c - xa, 0.0 + b) == pytest.approx(R, rel=1e-12)
        assert (p.height + b) == pytest.approx(R, rel=1e-12)
    assert p.base_width == pytest.approx(w, rel=1e-12)


@pytest.mark.parametrize("theta", THETAS)
def test_two_arc_equal_angles_is_the_circle(theta):
    w = 80.0
    c, t = circle_profile(theta, w / 2), two_arc_profile(theta, theta, w)
    assert t.x_L == pytest.approx(c.x_L, abs=1e-9) and t.x_R == pytest.approx(c.x_R, abs=1e-9)
    assert t.height == pytest.approx(c.height, abs=1e-9)
    assert t.params["R_L"] == pytest.approx(c.params["R"], rel=1e-12)
    assert t.params["R_R"] == pytest.approx(c.params["R"], rel=1e-12)
    pts = t.arc(2001)  # every two-arc point lies on the circle
    np.testing.assert_allclose(np.hypot(pts[:, 0], pts[:, 1] - c.params["yc"]), c.params["R"], atol=1e-9)


@pytest.mark.parametrize("prof", list(all_profiles()), ids=lambda p: f"{p.family}-{p.theta_L:g}-{p.theta_R:g}")
def test_numeric_tangent_matches_analytic(prof):
    th_L, th_R = numeric_contact_angles(prof)
    assert th_L == pytest.approx(prof.theta_L, abs=0.01)
    assert th_R == pytest.approx(prof.theta_R, abs=0.01)


@pytest.mark.parametrize("alpha", [-8.0, -2.5, 0.0, 3.0, 8.0])
@pytest.mark.parametrize("prof", [two_arc_profile(40.0, 110.0, 90.0), two_arc_profile(10.0, 35.0, 200.0),
                                  two_arc_profile(170.0, 150.0, 20.0), ellipse_profile(130.0, 30.0, 0.85)],
                         ids=["two_arc", "two_arc_flat", "two_arc_tall", "ellipse"])
def test_tilt_leaves_theta_unchanged(prof, alpha):
    eps = 1e-7
    p = transform(prof.arc_fn(np.array([0.0, eps, 1 - eps, 1.0])), alpha, (123.4, 56.7))
    assert chord_angle(p[3], p[2], alpha, "L") == pytest.approx(prof.theta_L, abs=0.01)
    assert chord_angle(p[0], p[1], alpha, "R") == pytest.approx(prof.theta_R, abs=0.01)
    c0, c1 = prof.contour(64, 8), transform(prof.contour(64, 8), alpha, (5.0, 7.0))
    np.testing.assert_allclose(np.linalg.norm(c1[1:] - c1[:-1], axis=1), np.linalg.norm(c0[1:] - c0[:-1], axis=1),
                               atol=1e-9)


# ---- structure -------------------------------------------------------------------------------

@pytest.mark.parametrize("prof", list(all_profiles())[:16], ids=lambda p: f"{p.family}-{p.theta_L:g}")
def test_contour_closed_ccw_and_on_substrate(prof):
    c = prof.contour(513, 32)  # odd: u = 0.5 (the apex in every family) is sampled
    x, y = c.T
    signed_area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    assert signed_area > 0  # counter-clockwise
    assert y.min() == pytest.approx(0.0, abs=1e-9)
    assert y.max() == pytest.approx(prof.height, rel=1e-6)
    np.testing.assert_allclose(prof.arc(3)[[0, -1]], prof.contacts[::-1], atol=1e-9)


def test_parabola_rejects_obtuse():
    with pytest.raises(ValueError):
        parabola_profile(95.0, 10.0)


# ---- Phase 3 sampler (configs/phase3_contours.yaml) ------------------------------------------

@pytest.fixture(scope="module")
def p3():
    cfg = yaml.safe_load(open("configs/phase3_contours.yaml"))
    stats = P3.real_stats(cfg["real_drops_csv"], cfg["image_size"], cfg["real_image_size"], cfg["size_clip_pct"])
    draws = [P3.sample_contour(np.random.default_rng([99, i]), cfg, stats, f"t{i}", [99, i]) for i in range(1500)]
    return cfg, stats, draws


def test_phase3_drops_inside_frame(p3):
    cfg, _, draws = p3
    S, m = cfg["image_size"], cfg["margin_px"]
    for contour, meta in draws:
        assert contour.min() >= m - 1e-9 and contour.max() <= S - 1 - m + 1e-9, meta["id"]
        assert 0 <= meta["bbox_x0"] < meta["bbox_x1"] <= S - 1 and 0 <= meta["bbox_y0"] < meta["bbox_y1"] <= S - 1


def test_phase3_theta_marginals_uniform(p3):
    cfg, _, draws = p3
    lo, hi = cfg["theta_range"]
    for key in ("theta_L", "theta_R"):
        th = np.array([m[key] for _, m in draws])
        assert th.min() >= lo and th.max() <= hi
        for edge in (50.0, 90.0, 130.0):
            expected = (hi - edge) / (hi - lo)
            se = np.sqrt(expected * (1 - expected) / len(th))
            assert abs((th > edge).mean() - expected) < 4 * se, (key, edge)


def test_phase3_families_and_asymmetry(p3):
    cfg, _, draws = p3
    sym = np.array([m["symmetric"] for _, m in draws])
    p = cfg["symmetric_frac"]
    assert abs(sym.mean() - p) < 4 * np.sqrt(p * (1 - p) / len(sym))
    for _, m in draws:
        assert (m["family"] == "circle") == m["symmetric"]
        if m["symmetric"]:
            assert m["theta_L"] == m["theta_R"]
        else:
            assert abs(m["theta_L"] - m["theta_R"]) <= cfg["max_asym_deg"] + 1e-9


def test_phase3_side_params_and_contacts(p3):
    cfg, _, draws = p3
    for contour, m in draws[:300]:
        for s in ("L", "R"):
            assert np.degrees(np.arccos(m[f"b_{s}"] / m[f"R_{s}"])) == pytest.approx(m[f"theta_{s}"], abs=1e-6)
        # contact points lie on the substrate line through the origin, tilted by α
        a = np.radians(m["tilt_deg"])
        n = np.array([-np.sin(a), np.cos(a)])
        o = np.array([m["origin_x"], m["origin_y"]])
        for s in ("L", "R"):
            assert (np.array([m[f"cp{s}_x"], m[f"cp{s}_y"]]) - o) @ n == pytest.approx(0.0, abs=1e-9)
        assert m["H"] >= cfg["min_height_px"] - 1e-9
        # arc endpoints are the contact points (CP_R first, CP_L last)
        arc = contour[: m["n_arc"]]
        np.testing.assert_allclose(arc[0], [m["cpR_x"], m["cpR_y"]], atol=1e-9)
        np.testing.assert_allclose(arc[-1], [m["cpL_x"], m["cpL_y"]], atol=1e-9)


def test_phase3_sampler_deterministic(p3):
    cfg, stats, _ = p3
    a = P3.sample_contour(np.random.default_rng([7, 3]), cfg, stats, "x", [7, 3])
    b = P3.sample_contour(np.random.default_rng([7, 3]), cfg, stats, "x", [7, 3])
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1] == b[1]


def test_phase3_size_tracks_real_drops(p3):
    """Median synthetic drop size within 25 % of the real median (flat drops are widened by the height floor)."""
    _, stats, draws = p3
    syn = np.median([m["size_px"] for _, m in draws])
    assert abs(syn / np.median(stats["size_px"]) - 1) < 0.25


# ---- inherited sampler (ported, still tested; not used by the Phase 3 pipeline) ---------------

OLD_CFG = {
    "image_size": [512, 512], "theta_prior": "pooled_uniform",
    "families": {"circle": 0.30, "two_arc": 0.30, "ellipse": 0.25, "parabola": 0.15},
    "theta_range": [20.0, 160.0], "parabola_theta_max": 85.0, "two_arc_max_asym": 40.0,
    "ellipse_k": [0.75, 1.15], "base_width_frac": [0.15, 0.60], "tilt_sigma_deg": 2.0, "tilt_max_deg": 8.0,
    "substrate_y_frac": [0.20, 0.60], "margin_px": 8, "n_arc": 1024, "n_base": 128, "max_tries": 200,
    "shrink_factor": 0.9,
}


def test_old_sampler_fits_frame_and_roundtrips(tmp_path):
    cfg = OLD_CFG
    W, H = cfg["image_size"]
    for i in range(100):
        contour, meta = sample_drop(np.random.default_rng([0, i]), cfg, f"g{i:05d}", [0, i])
        assert contour.min(0).min() >= cfg["margin_px"] - 1e-9
        assert contour[:, 0].max() <= W - 1 - cfg["margin_px"] + 1e-9
        assert contour[:, 1].max() <= H - 1 - cfg["margin_px"] + 1e-9
        if meta.family != "two_arc":
            assert meta.theta_L == meta.theta_R
    d = save_sample(tmp_path, contour, meta)
    c2, m2 = load_sample(d)
    np.testing.assert_array_equal(c2, contour)
    assert m2["theta_L"] == meta.theta_L and m2["sample_id"] == meta.sample_id


def test_old_sampler_min_height_enforced():
    c = dict(OLD_CFG, base_width_frac=[0.08, 0.80], base_width_lognormal={"median": 0.226, "sigma": 0.567},
             min_height_px=15.0, parabola_theta_max=50.0)
    for i in range(150):
        _, m = sample_drop(np.random.default_rng([4, i]), c, "x", [4, i])
        assert m.height_px >= c["min_height_px"] - 1e-9
        if m.family == "parabola":
            assert m.theta_L < c["parabola_theta_max"]
