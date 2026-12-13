"""Smoke tests: the package imports and the image ↔ math coordinate round trip.

    image (c, r), y down  ◄──►  math (x, y) = (c, H − 1 − r), y up
"""

import numpy as np

import src
from src.geometry import to_image_coords, to_math_coords


def test_import():
    assert src.__version__


def test_coords_roundtrip_and_flip():
    H = 448
    pts = np.array([[0.0, 0.0], [10.0, 447.0], [3.5, 100.25]])
    m = to_math_coords(pts, H)
    assert m[0, 1] == 447.0 and m[1, 1] == 0.0  # top row ↔ highest y
    np.testing.assert_array_equal(m[:, 0], pts[:, 0])
    np.testing.assert_allclose(to_image_coords(m, H), pts)
