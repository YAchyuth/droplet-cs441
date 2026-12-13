"""D0 file-name parsing and mask audit statistics.

    <sample>_<frame>[n_<L|R>].jpg ─► (sample id, frame, crop side)      mask ─► area, bbox, n components
"""

import numpy as np
import pytest

from src.data.d0 import parse_d0_name
from src.data.mask_audit import mask_stats

KW = dict(threshold=127, min_component_px=50, box_fill=0.97, gray_band=(30, 225))


@pytest.mark.parametrize(
    "stem, expected",
    [("100_3", ("100", 3, "")), ("650_6n_R", ("650", 6, "R")), ("2_1n_L", ("2", 1, "L"))],
)
def test_parse_d0_name(stem, expected):
    assert parse_d0_name(stem) == expected


@pytest.mark.parametrize("bad", ["100", "a_1", "100_3n", "100_3n_X", "100_3.jpg"])
def test_parse_d0_name_rejects(bad):
    with pytest.raises(ValueError):
        parse_d0_name(bad)


def _cap(theta_deg: float, R: float = 60, size: int = 256) -> np.ndarray:
    """Gray mask of a spherical cap with contact angle θ sitting on row y_s (image coords)."""
    yy, xx = np.mgrid[0:size, 0:size]
    y_s, xc = 200, size / 2
    yc = y_s + R * np.cos(np.radians(theta_deg))  # image y down: center below substrate when θ < 90°
    disc = (xx - xc) ** 2 + (yy - yc) ** 2 <= R**2
    return np.where(disc & (yy <= y_s), 255, 0).astype(np.uint8)


def test_half_disc_fill_is_pi_over_4():
    st = mask_stats(_cap(90.0), **KW)
    assert st.kind == "silhouette" and st.n_components == 1
    assert st.largest.fill == pytest.approx(np.pi / 4, abs=0.02)
    assert st.largest.base_ratio == pytest.approx(1.0, abs=0.03)


def test_obtuse_cap_base_ratio_is_sin_theta():
    st = mask_stats(_cap(140.0), **KW)
    assert st.largest.base_ratio == pytest.approx(np.sin(np.radians(140)), abs=0.04)


def test_box_detected():
    g = np.zeros((128, 128), np.uint8)
    g[30:90, 20:100] = 255
    st = mask_stats(g, **KW)
    assert st.kind == "box" and st.largest.fill == pytest.approx(1.0)


def test_noise_components_ignored_and_border_flag():
    g = _cap(90.0)
    g[0:3, 0:3] = 255  # 9-px speck at the corner: below min_component_px
    g[150:201, 0:40] = 255  # a truncated drop touching the left border
    st = mask_stats(g, **KW)
    assert st.n_components == 2
    assert st.n_complete == 1


def test_empty_mask():
    st = mask_stats(np.zeros((64, 64), np.uint8), **KW)
    assert st.kind == "empty" and st.largest is None


def test_frame_consistency_flags_shifted_mask():
    from src.data.mask_audit import frame_consistency

    g = _cap(90.0) > 127
    shifted = np.roll(g, 40, axis=1)
    iou = frame_consistency([g, g, g, g, shifted])
    np.testing.assert_allclose(iou[:4], 1.0)
    assert iou[4] < 0.5
