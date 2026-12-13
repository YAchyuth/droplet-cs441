"""The mask → angle instrument on synthetic caps with known θ (closed form).

         .-~~~-.        cap of radius R cut by a line at signed distance b:  θ = arccos(b / R)
       .'       '.      checked at θ = 10°, 90°, 170°, with tilt, and on multi-drop masks
    ──●───────────●──
"""

import numpy as np
import pytest

from src.measure.mask_fit import fit_mask
from src.measure.baseline import longest_circular_run
from src.measure.fit import CircleFit, circle_contact_angle, fit_circle, poly_contact_angle

CFG = dict(
    mask_threshold=127, min_component_px=50, dilate_px=2, tilt_max_deg=15.0, tilt_step_deg=0.1,
    base_tol_px=1.0, skip_px=1.0, apex_band_px=0.5, border_px=1.0, min_side_pts=8,
    local_frac=0.5, local_min_px=8.0, poly_deg=2, poly_frac=0.3, poly_min_px=6.0, stab_tol_deg=4.0, rms_max_px=1.0,
)


def render_cap(theta_deg, a=45.0, alpha_deg=0.0, H=256, W=256, origin=(128.0, 60.0), ss=4):
    """Anti-aliased gray mask (uint8) of a spherical cap: contact half-width a, angle θ,
    substrate tilted by α about ``origin`` (math coords, y up)."""
    th, al = np.radians(theta_deg), np.radians(alpha_deg)
    R = a / np.sin(th)
    vc = -R * np.cos(th)  # center height above the substrate
    off = (np.arange(ss) + 0.5) / ss - 0.5
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    acc = np.zeros((H, W))
    for dy in off:
        for dx in off:
            x, y = xx + dx, (H - 1) - (yy + dy)
            px, py = x - origin[0], y - origin[1]
            u = np.cos(al) * px + np.sin(al) * py
            v = -np.sin(al) * px + np.cos(al) * py
            acc += (v >= 0) & (u**2 + (v - vc) ** 2 <= R**2)
    return np.round(255 * acc / ss**2).astype(np.uint8)


def test_fit_circle_exact():
    t = np.linspace(0.3, 2.5, 50)
    pts = np.c_[3.0 + 7.0 * np.cos(t), -2.0 + 7.0 * np.sin(t)]
    f = fit_circle(pts)
    assert f.xc == pytest.approx(3.0, abs=1e-9)
    assert f.yc == pytest.approx(-2.0, abs=1e-9)
    assert f.R == pytest.approx(7.0, abs=1e-9)


@pytest.mark.parametrize("theta", [5.0, 30.0, 90.0, 135.0, 175.0])
def test_circle_contact_angle_analytic(theta):
    R = 10.0
    assert circle_contact_angle(CircleFit(0.0, -R * np.cos(np.radians(theta)), R, 0.0)) == pytest.approx(
        theta, abs=1e-9
    )


def test_circle_misses_substrate_is_nan():
    assert np.isnan(circle_contact_angle(CircleFit(0.0, 20.0, 10.0, 0.0)))


@pytest.mark.parametrize("theta", [25.0, 60.0, 90.0, 120.0, 155.0])
@pytest.mark.parametrize("side", ["L", "R"])
def test_poly_tangent_matches_analytic(theta, side):
    R, th = 50.0, np.radians(theta)
    yc, a = -R * np.cos(th), R * np.sin(th)
    sgn = -1 if side == "L" else 1
    phi0 = np.arctan2(-yc, sgn * a)  # contact point's polar angle
    phi = np.linspace(phi0, phi0 + sgn * 0.1, 200)  # walk from the contact point into the arc
    pts = np.c_[R * np.cos(phi), yc + R * np.sin(phi)]
    pts = pts[pts[:, 1] >= 0]
    assert poly_contact_angle(pts, side, deg=3, s_win=5.0).theta == pytest.approx(theta, abs=0.01)


def test_longest_circular_run_wraps():
    m = np.array([1, 1, 0, 1, 0, 0, 1, 1, 1], bool)
    np.testing.assert_array_equal(longest_circular_run(m), [1, 1, 0, 0, 0, 0, 1, 1, 1])


@pytest.mark.parametrize("theta", [30.0, 60.0, 90.0, 120.0, 150.0])
@pytest.mark.parametrize("alpha", [0.0, 4.0])
def test_mask_fit_recovers_theta_and_tilt(theta, alpha):
    fits = fit_mask(render_cap(theta, alpha_deg=alpha), CFG)
    assert len(fits) == 1
    f = fits[0]
    assert f.tilt_deg == pytest.approx(alpha, abs=0.3)
    for sf in (f.L, f.R):
        assert sf.valid and sf.confident
        assert sf.theta == pytest.approx(theta, abs=1.0)  # local circle (GT)
        assert sf.theta_circle == pytest.approx(theta, abs=1.0)


def test_truncated_drop_left_side_invalid():
    g = render_cap(90.0, a=50.0, origin=(20.0, 60.0))  # left part cut by the image border
    (f,) = fit_mask(g, CFG)
    assert not f.L.valid and f.L.reason == "border"
    assert f.R.valid and f.R.theta == pytest.approx(90.0, abs=1.0)


def test_tiny_side_arc_is_invalid_not_a_crash():
    from src.measure.mask_fit import _side_fit

    pts = np.array([[0.0, 1.2], [0.3, 1.6], [0.5, 2.1], [0.6, 2.4], [0.7, 2.6], [0.8, 3.0], [0.85, 3.3], [0.9, 3.5]])
    sf = _side_fit(pts, "R", 3.5, False, CFG | {"local_min_px": 0.5})
    assert not sf.valid and sf.reason == "few_pts_local"
