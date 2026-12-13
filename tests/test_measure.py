"""Baseline and contact-angle measurement from exact soft masks and rendered images.

    exact soft mask of a secant cap ─► measure ─► θ̂ ≈ θ (≤ 1°), baseline tilt and height recovered
       .-~~-.
    ──●──────●──  (tilted)
"""

from dataclasses import asdict

import numpy as np
import pytest

from src.geometry.circle import circle_profile
from src.geometry.ellipse import ellipse_profile
from src.geometry.sampler import place_profile
from src.measure.angle import measure_angles
from src.measure.baseline import baseline_from_image
from src.measure.fit import conic_contact_angle, fit_conic
from src.render.classic_render import render_classic
from src.render.conditioning import make_conditioning

CLEAN = dict(bg_level=0.85, bg_gradient=0.05, vignette=0.1, sub_level=0.3, drop_level=0.1, highlight_gain=0.3,
             highlight_sigma=0.2, reflection_gain=0.6, blur_sigma=0.8, noise_sigma=0.01, gamma=1.0)


# Settings of the ported classical (back-lit) measurement module, inlined from the inherited
# configs p3_conditioning.yaml / p4_measure.yaml of /home/aky3/droplet (not used by this repo's pipeline,
# kept as regression tests of the ported code).
COND_CFG = {"conditioning": dict(resample_step_px=0.05, band_px=6.0, edge_width_px=1.5, reflection_gain=0.6,
                                 reflection_fade=0.6, needle_width_px=10.0, needle_gap_px=25.0, needle_prob=0.3)}
MEASURE_CFG = {
    "baseline": dict(bg_percentile=90, ransac_iters=400, ransac_tol_px=0.75, local_window_px=12, local_gap_px=4),
    "segment": dict(cut_px=1.0, bg_col_drop_frac=0.25, edge_profile_px=8.0, edge_profile_percentile=90,
                    min_contrast=0.05, bg_margin_px=5, bg_percentile=95, bg_smooth_cols=31, drop_percentile=0.05,
                    base_touch_px=2.0),
    "fit": dict(mask_threshold=127, min_component_px=50, dilate_px=2, tilt_max_deg=15.0, tilt_step_deg=0.1,
                base_tol_px=1.0, skip_px=1.0, apex_band_px=0.5, border_px=1.0, min_side_pts=8, local_frac=0.4,
                local_min_px=8.0, poly_deg=2, poly_frac=0.3, poly_min_px=6.0, stab_tol_deg=4.0, rms_max_px=1.0),
    "min_confident_height_px": 10.0,
    "fit_switch_deg": 90.0,
}


@pytest.fixture(scope="module")
def cfgs():
    return COND_CFG, MEASURE_CFG


def b0(prof, alpha, cfgs, origin=(256.0, 180.0), needle=False, seed=0):
    contour, meta = place_profile(prof, alpha, origin, (512, 512), "t", [seed], 1024, 128)
    meta = asdict(meta)
    maps = make_conditioning(contour, meta, cfgs[0]["conditioning"], needle=needle)
    return render_classic(maps, meta, CLEAN, np.random.default_rng(seed)), meta


# ---- conic -----------------------------------------------------------------

def test_conic_fit_recovers_ellipse_exactly():
    t = np.linspace(0.2, 2.0, 200)
    pts = np.c_[3 + 40 * np.cos(t), -5 + 25 * np.sin(t)]
    A, B, C, D, E, F = fit_conic(pts)
    x, y = pts.T
    resid = A * x * x + B * x * y + C * y * y + D * x + E * y + F
    assert np.abs(resid).max() < 1e-8 * np.abs([A, C, F]).max()


@pytest.mark.parametrize("theta", [35.0, 90.0, 140.0])
@pytest.mark.parametrize("side", ["L", "R"])
def test_conic_contact_angle_on_analytic_ellipse(theta, side):
    p = ellipse_profile(theta, 40.0, 0.8)
    arc = p.arc(2001)
    xa = arc[np.argmax(arc[:, 1]), 0]
    pts = arc[arc[:, 0] < xa] if side == "L" else arc[arc[:, 0] > xa]
    assert conic_contact_angle(pts[pts[:, 1] > 0.5], side).theta == pytest.approx(theta, abs=0.01)


# ---- baseline + full measurement on B0 renders -------------------------------

@pytest.mark.parametrize("alpha", [-3.0, 0.0, 2.5])
def test_baseline_from_image_recovers_tilt_and_height(cfgs, alpha):
    img, meta = b0(circle_profile(100.0, 50.0), alpha, cfgs)
    o, a = baseline_from_image(img, cfgs[1]["baseline"])
    assert a == pytest.approx(alpha, abs=0.1)
    # signed distance of the true origin from the detected line
    n = np.array([-np.sin(np.radians(a)), np.cos(np.radians(a))])
    assert abs((np.array(meta["origin"]) - o) @ n) < 0.3


@pytest.mark.parametrize("theta", [30.0, 60.0, 90.0, 120.0, 150.0])
def test_measure_b0_circle_within_1deg(cfgs, theta):
    a = min(60.0, 150.0 / np.tan(np.radians(theta) / 2))
    img, meta = b0(circle_profile(theta, a), 1.5, cfgs)
    r = measure_angles(img, cfgs[1])
    assert r.ok
    assert r.theta_L == pytest.approx(theta, abs=1.0)
    assert r.theta_R == pytest.approx(theta, abs=1.0)


def test_measure_ignores_needle(cfgs):
    img, meta = b0(circle_profile(80.0, 50.0), 0.0, cfgs, needle=True)
    r = measure_angles(img, cfgs[1])
    assert r.theta_L == pytest.approx(80.0, abs=1.0) and r.theta_R == pytest.approx(80.0, abs=1.0)


def test_given_baseline_matches_detected(cfgs):
    img, meta = b0(ellipse_profile(130.0, 45.0, 0.85), -2.0, cfgs)
    r1 = measure_angles(img, cfgs[1])
    r2 = measure_angles(img, cfgs[1], baseline=(np.array(meta["origin"]), meta["tilt_deg"]))
    assert r2.baseline_source == "given"
    assert r1.theta_L == pytest.approx(r2.theta_L, abs=0.5)


def test_blank_image_returns_nan_not_crash(cfgs):
    img = np.full((256, 256, 3), 200, np.uint8)
    img[180:] = 60
    r = measure_angles(img, cfgs[1])
    assert not r.ok and np.isnan(r.theta_L)


def test_conic_far_root_falls_back_to_circle(cfgs):
    """Regression (Phase 4 log): an undercut side whose conic misses the baseline must not return a far root."""
    img, meta = b0(circle_profile(152.0, 30.0), 0.5, cfgs, origin=(256.0, 120.0))
    r = measure_angles(img, cfgs[1])
    assert r.theta_L == pytest.approx(152.0, abs=2.0) and r.theta_R == pytest.approx(152.0, abs=2.0)


@pytest.mark.parametrize("theta", [35.0, 90.0, 145.0])
def test_measure_from_exact_soft_mask(cfgs, theta):
    """measure_angles_soft on the exact anti-aliased mask (a perfect segmenter) recovers θ."""
    from src.measure.angle import measure_angles_soft

    a = min(60.0, 150.0 / np.tan(np.radians(theta) / 2))
    contour, meta = place_profile(circle_profile(theta, a), 2.0, (256.0, 180.0), (512, 512), "t", [0], 1024, 128)
    meta = asdict(meta)
    soft = make_conditioning(contour, meta, cfgs[0]["conditioning"]).mask
    r = measure_angles_soft(soft, cfgs[1], (np.array(meta["origin"]), meta["tilt_deg"]))
    assert r.theta_L == pytest.approx(theta, abs=1.0) and r.theta_R == pytest.approx(theta, abs=1.0)
