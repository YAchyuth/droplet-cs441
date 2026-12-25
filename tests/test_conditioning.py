"""Condition / mask rendering tests (analytic and real conditions must use the same format).

    render_condition (shared with the real training pairs):  bright along the arc and at both contact
    points, dark away from the arc and the substrate line, 512² uint8, 1.5 px wide
    analytic mask: 0.5 iso-line within 1 px of the exact contour; bbox shortcut == full-frame field
"""

from dataclasses import asdict

import numpy as np
import pytest
import yaml

from src import make_contours as mc
from src.geometry import to_image_coords
from src.geometry.circle import circle_profile
from src.geometry.sampler import place_profile, sample_drop
from src.train_controlnet import render_condition
from src.render.classic_render import render_classic, sample_render_params
from src.render.conditioning import (curve_distance, densify, make_conditioning, mask_boundary_error, mirror,
                                     pixel_centers, signed_distance)

COND = {"resample_step_px": 0.05, "band_px": 6.0, "edge_width_px": 1.5, "reflection_gain": 0.6,
        "reflection_fade": 0.6, "needle_width_px": 10.0, "needle_gap_px": 25.0, "needle_prob": 0.3}
CLASSIC = {"bg_level": [0.70, 0.95], "bg_gradient": [-0.15, 0.15], "vignette": [0.0, 0.35],
           "sub_level": [0.10, 0.40], "drop_level": [0.03, 0.20], "highlight_gain": [0.15, 0.6],
           "highlight_sigma": [0.10, 0.30], "reflection_gain": [0.3, 1.0], "blur_sigma": [0.4, 1.4],
           "noise_sigma": [0.005, 0.03], "gamma": [0.8, 1.25]}
OLD_GEOM = {"image_size": [512, 512], "theta_prior": "pooled_uniform",
            "families": {"circle": 0.30, "two_arc": 0.30, "ellipse": 0.25, "parabola": 0.15},
            "theta_range": [20.0, 160.0], "parabola_theta_max": 85.0, "two_arc_max_asym": 40.0,
            "ellipse_k": [0.75, 1.15], "base_width_frac": [0.15, 0.60], "tilt_sigma_deg": 2.0, "tilt_max_deg": 8.0,
            "substrate_y_frac": [0.20, 0.60], "margin_px": 8, "n_arc": 1024, "n_base": 128, "max_tries": 200,
            "shrink_factor": 0.9}


@pytest.fixture(scope="module")
def contours():
    cfg = yaml.safe_load(open("configs/contours.yaml"))
    stats = mc.real_stats(cfg["real_drops_csv"], cfg["image_size"], cfg["real_image_size"], cfg["size_clip_pct"])
    draws = [mc.sample_contour(np.random.default_rng([5, i]), cfg, stats, f"t{i}", [5, i]) for i in range(12)]
    return cfg, draws


def old_drop(i):
    contour, meta = sample_drop(np.random.default_rng([3, i]), OLD_GEOM, f"t{i}", [3, i])
    return contour, asdict(meta)


# ---- analytic condition / mask ----------------------------------------------------------------

def test_condition_format_matches_controlnet(contours):
    cfg, draws = contours
    cn = yaml.safe_load(open(cfg["controlnet_config"]))
    assert cn["resolution"] == cfg["image_size"] == 512
    assert cn["edge_width_px"] == cfg["edge_width_px"]
    contour, meta = draws[0]
    cond = mc.condition_image(contour, meta, cfg["image_size"], cfg["edge_width_px"])
    assert cond.shape == (512, 512) and cond.dtype == np.uint8


@pytest.mark.parametrize("i", range(12))
def test_condition_bright_on_arc_and_contacts(contours, i):
    """Nearest pixel centre to any arc point is ≤ 0.71 px away → value ≥ 1.25 − 0.71 > 0.5."""
    cfg, draws = contours
    contour, meta = draws[i]
    S = cfg["image_size"]
    cond = mc.condition_image(contour, meta, S, cfg["edge_width_px"]).astype(float) / 255
    arc = to_image_coords(contour[: meta["n_arc"]], S)
    cols, rows = np.round(arc[:, 0]).astype(int), np.round(arc[:, 1]).astype(int)
    assert cond[rows, cols].min() > 0.5
    for s in ("L", "R"):
        p = to_image_coords(np.array([[meta[f"cp{s}_x"], meta[f"cp{s}_y"]]]), S)[0]
        assert cond[int(round(p[1])), int(round(p[0]))] > 0.5
    # dark ≥ 3 px from both the arc and the substrate line (e.g. the drop interior)
    q = pixel_centers(S, S)
    d_arc = curve_distance(q, contour[: meta["n_arc"]], closed=False, step=0.1, band=8.0)
    a = np.radians(meta["tilt_deg"])
    d_base = np.abs((q - np.array([meta["origin_x"], meta["origin_y"]])) @ np.array([-np.sin(a), np.cos(a)]))
    far = (d_arc > 3) & (d_base > 3)
    assert cond.ravel()[far].max() == 0.0


def test_condition_identical_to_direct_render_condition(contours):
    cfg, draws = contours
    contour, meta = draws[3]
    a = mc.condition_image(contour, meta, 512, 1.5)
    b = render_condition([contour[: meta["n_arc"]]], np.array([meta["origin_x"], meta["origin_y"]]),
                         np.radians(meta["tilt_deg"]), 512, 1.5)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("i", range(12))
def test_mask_boundary_within_1px(contours, i):
    cfg, draws = contours
    contour, meta = draws[i]
    mask = mc.analytic_mask(contour, cfg["image_size"], cfg["mask_band_px"])
    assert mask_boundary_error(mask, contour) < cfg["alignment_tol_px"]


@pytest.mark.parametrize("i", [0, 5, 9])
def test_analytic_mask_bbox_shortcut_is_exact(contours, i):
    _, draws = contours
    contour, _ = draws[i]
    full = np.clip(0.5 - signed_distance(pixel_centers(512, 512), contour, step=0.05, band=6.0), 0, 1).reshape(512, 512)
    np.testing.assert_array_equal(mc.analytic_mask(contour, 512, 6.0), full)


def test_analytic_mask_area_matches_polygon(contours):
    _, draws = contours
    contour, _ = draws[1]
    x, y = contour.T
    area = 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    assert mc.analytic_mask(contour, 512).sum() == pytest.approx(area, rel=0.01)


def test_silhouette_deterministic_and_drop_differs_from_background(contours):
    cfg, draws = contours
    contour, meta = draws[2]
    mask = mc.analytic_mask(contour, 512)
    a = mc.silhouette(mask, meta, np.random.default_rng(1), cfg["silhouette"])
    b = mc.silhouette(mask, meta, np.random.default_rng(1), cfg["silhouette"])
    np.testing.assert_array_equal(a, b)
    assert a.shape == (512, 512, 3) and a.dtype == np.uint8
    inside = mask > 0.99
    q = pixel_centers(512, 512)
    t = np.radians(meta["tilt_deg"])
    depth = ((q - np.array([meta["origin_x"], meta["origin_y"]])) @ np.array([-np.sin(t), np.cos(t)])).reshape(512, 512)
    sky = (mask == 0) & (depth > 5)
    assert abs(a[inside].mean() - a[sky].mean()) > 0.05 * 255


# ---- inherited conditioning maps (ported) ------------------------------------------------------

def test_pixel_centers_match_coord_convention():
    q = pixel_centers(4, 3).reshape(3, 4, 2)
    assert tuple(q[0, 0]) == (0.0, 2.0)  # top-left pixel → highest y
    assert tuple(q[2, 3]) == (3.0, 0.0)


def test_densify_spacing_and_endpoints():
    poly = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 3.0]])
    d = densify(poly, 0.1, closed=False)
    assert np.hypot(*np.diff(d, axis=0).T).max() <= 0.1 + 1e-12
    np.testing.assert_array_equal(d[[0, -1]], poly[[0, -1]])


@pytest.mark.parametrize("i", range(6))
def test_mask_boundary_within_1px_of_contour(i):
    contour, meta = old_drop(i)
    maps = make_conditioning(contour, meta, COND)
    assert mask_boundary_error(maps.mask, contour) < 1.0


def test_edge_lies_on_the_arc_only():
    contour, meta = old_drop(1)
    m = make_conditioning(contour, meta, COND)
    H = meta["image_H"]
    arc = contour[: meta["n_arc"]]
    mid = arc[len(arc) // 4 : 3 * len(arc) // 4 : 50]
    cols, rows = np.round(mid[:, 0]).astype(int), np.round((H - 1) - mid[:, 1]).astype(int)
    assert m.edge[rows, cols].min() > 0.5
    base = contour[meta["n_arc"] :][10:-10]
    cols, rows = np.round(base[:, 0]).astype(int), np.round((H - 1) - base[:, 1]).astype(int)
    up = np.clip(rows - 3, 0, H - 1)
    assert m.edge[up, cols].max() < 0.5 or meta["height_px"] < 6
    assert m.edge.sum() / np.hypot(*np.diff(arc, axis=0).T).sum() == pytest.approx(COND["edge_width_px"], rel=0.15)


def test_baseline_passes_through_contacts():
    contour, meta = old_drop(2)
    m = make_conditioning(contour, meta, COND)
    H = meta["image_H"]
    for p in (meta["contact_L"], meta["contact_R"]):
        assert m.baseline[int(round((H - 1) - p[1])), int(round(p[0]))] > 0.5


def test_mirror_is_involution():
    p = np.random.default_rng(0).normal(size=(50, 2)) * 30
    o = np.array([3.0, -2.0])
    np.testing.assert_allclose(mirror(mirror(p, o, 7.0), o, 7.0), p, atol=1e-12)


def test_classic_render_deterministic():
    contour, meta = place_profile(circle_profile(100.0, 60.0), 2.0, (256.0, 200.0), (512, 512), "c", [0], 1024, 128)
    meta = asdict(meta)
    maps = make_conditioning(contour, meta, COND)
    params = sample_render_params(np.random.default_rng(5), {"ranges": CLASSIC})
    a = render_classic(maps, meta, params, np.random.default_rng(9))
    b = render_classic(maps, meta, params, np.random.default_rng(9))
    np.testing.assert_array_equal(a, b)
    assert a.shape == (512, 512, 3) and a.dtype == np.uint8
