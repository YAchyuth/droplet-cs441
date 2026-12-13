"""Geometry package: droplet profiles in math coordinates (y up).

Coordinate conventions (WORKFLOW.md §4)::

    image coords (loaders, viz/)         math coords (everything else)
    (0,0) ──► x                          y ↑
      │   row 0 at the top                 │   y = 0 at the bottom row
      ▼ y                                  └──► x
                                        (0,0)

    x_math = x_img
    y_math = (H - 1) - y_img        (pixel centers map to pixel centers;
                                     the map is its own inverse)

Only loaders and ``viz/`` should call these two functions.
"""

from __future__ import annotations

import numpy as np


def to_math_coords(pts_img: np.ndarray, height: int) -> np.ndarray:
    """Image (x, y-down) points → math (x, y-up) points.

        (x, y_img)  ──►  (x, (H-1) - y_img)

    ``pts_img`` has shape (N, 2) with columns (x, y).
    """
    pts = np.asarray(pts_img, dtype=float).copy()
    pts[:, 1] = (height - 1) - pts[:, 1]
    return pts


def to_image_coords(pts_math: np.ndarray, height: int) -> np.ndarray:
    """Math (x, y-up) points → image (x, y-down) points. Inverse of ``to_math_coords``."""
    return to_math_coords(pts_math, height)
