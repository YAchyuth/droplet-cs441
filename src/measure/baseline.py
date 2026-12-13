r"""Substrate baseline from a droplet silhouette contour (math coords, y up).

The base of a sessile-drop silhouette is the one long straight run of the
contour, with the whole drop on one side of it::

            .-''''-.
          .'        '.
         /            \            sweep α ∈ [−α_max, α_max]:
        |              |             d_i = −x_i sin α + y_i cos α
         \            /              score(α) = #{ i : d_i − min d < tol }
    ──────●══════════●──────      → α* = argmax score (longest flat bottom)
        CP_L  base   CP_R           refine: line fit to inliers,
                                            keep the longest contiguous run

    Baseline frame (used by fit.py):
        origin  = midpoint of the base run, on the line
        x' axis = along the base (+x direction), y' = normal pointing into the drop
        p' = Rot(−α) · (p − origin)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Baseline:
    origin: np.ndarray  # (2,) math coords
    alpha: float  # radians, substrate tilt w.r.t. image horizontal (CCW +)
    run: np.ndarray  # bool (N,), contour points on the base run
    length: float  # px, base-run extent along the line

    def to_frame(self, pts: np.ndarray) -> np.ndarray:
        c, s = np.cos(self.alpha), np.sin(self.alpha)
        d = np.asarray(pts, float) - self.origin
        return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]

    def from_frame(self, pts: np.ndarray) -> np.ndarray:
        c, s = np.cos(self.alpha), np.sin(self.alpha)
        p = np.asarray(pts, float)
        return np.c_[c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]] + self.origin


def longest_circular_run(mask: np.ndarray) -> np.ndarray:
    """Longest run of True in a closed (circular) boolean sequence, as a bool mask."""
    n = len(mask)
    if mask.all():
        return mask.copy()
    if not mask.any():
        return mask.copy()
    start = int(np.argmin(mask))  # rotate so index 0 is False: no run wraps
    m = np.roll(mask, -start)
    best, best_len, i = (0, 0), 0, 0
    while i < n:
        if m[i]:
            j = i
            while j < n and m[j]:
                j += 1
            if j - i > best_len:
                best, best_len = (i, j), j - i
            i = j
        else:
            i += 1
    out = np.zeros(n, bool)
    out[best[0] : best[1]] = True
    return np.roll(out, start)


def baseline_from_silhouette(
    pts: np.ndarray, *, tilt_max_deg: float, tilt_step_deg: float, tol_px: float
) -> Baseline:
    """Find the straight base of a closed silhouette contour (N, 2), math coords."""
    pts = np.asarray(pts, float)
    x, y = pts.T
    best_a, best_score = 0.0, -1
    for a in np.radians(np.arange(-tilt_max_deg, tilt_max_deg + 1e-9, tilt_step_deg)):
        d = -x * np.sin(a) + y * np.cos(a)
        score = int((d - d.min() < tol_px).sum())
        if score > best_score:
            best_a, best_score = a, score
    d = -x * np.sin(best_a) + y * np.cos(best_a)
    inl = d - d.min() < tol_px
    m, c = np.polyfit(x[inl], y[inl], 1)
    alpha = float(np.arctan(m))
    resid = (-x * np.sin(alpha) + y * np.cos(alpha)) - c * np.cos(alpha)
    run = longest_circular_run(np.abs(resid) < tol_px)
    # origin: midpoint of the run's extent along the line, projected onto the line
    u = np.array([np.cos(alpha), np.sin(alpha)])
    t = pts[run] @ u
    p0 = np.array([0.0, c])
    mid_t = 0.5 * (t.min() + t.max())
    origin = p0 + (mid_t - p0 @ u) * u
    return Baseline(origin, alpha, run, float(t.max() - t.min()))


def baseline_from_image(img: np.ndarray, cfg: dict, seed: int = 0) -> tuple[np.ndarray, float]:
    """Substrate line of a back-lit image → (origin on the line, α in degrees), math coords.

        column c:  bright background ─┐  first downward crossing of the mid level
                                      ▼  (sub-pixel, linear interpolation)
        ░░░░░░░░░░ ▄██▄ ░░░░░░  ◄─ drop / needle columns cross early → outliers
        ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓  ◄─ substrate columns cross at the baseline
        RANSAC line on (x, y_cross), then least squares on its inliers.

    Pass 1 uses one global mid level; pass 2 re-crosses each column at the mid level of
    its own background just above and substrate just below the pass-1 line.
    """
    from src.measure.segment import to_gray

    g = to_gray(img)
    H, W = g.shape
    hi = np.percentile(g[: H // 2], cfg["bg_percentile"])
    lo = np.median(g[-max(H // 10, 1):])

    def crossings(mid: np.ndarray) -> np.ndarray:
        below = g < mid[None, :]
        r = np.argmax(below, axis=0)
        ok = below[r, np.arange(W)] & (r > 0)
        r1 = np.clip(r - 1, 0, H - 1)
        a, b = g[r1, np.arange(W)], g[r, np.arange(W)]
        frac = np.where(ok, (a - mid) / np.where(a - b == 0, 1, a - b), np.nan)
        return np.where(ok, r1 + frac, np.nan)  # image row (sub-pixel)

    def ransac(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(seed)
        best = np.zeros_like(x, bool)
        for _ in range(cfg["ransac_iters"]):
            i, j = rng.choice(len(x), 2, replace=False)
            if x[i] == x[j]:
                continue
            m = (y[j] - y[i]) / (x[j] - x[i])
            inl = np.abs(y - (y[i] + m * (x - x[i]))) < cfg["ransac_tol_px"]
            if inl.sum() > best.sum():
                best = inl
        m, c = np.polyfit(x[best], y[best], 1)
        return np.abs(y - (m * x + c)) < cfg["ransac_tol_px"]

    xs = np.arange(W, dtype=float)
    y1 = crossings(np.full(W, (hi + lo) / 2))
    ok = np.isfinite(y1)
    inl = ransac(xs[ok], y1[ok])
    m, c = np.polyfit(xs[ok][inl], y1[ok][inl], 1)
    # pass 2: local mid level per column
    line = m * xs + c
    k, gap = cfg["local_window_px"], cfg["local_gap_px"]
    mids = np.full(W, (hi + lo) / 2)
    for col in range(W):
        r = int(round(line[col]))
        up = g[max(r - gap - k, 0): max(r - gap, 0), col]
        dn = g[min(r + gap, H): min(r + gap + k, H), col]
        if len(up) and len(dn):
            mids[col] = 0.5 * (np.median(up) + np.median(dn))
    y2 = crossings(mids)
    ok = np.isfinite(y2) & (np.abs(y2 - line) < cfg["local_window_px"])
    inl = ransac(xs[ok], y2[ok])
    m, c = np.polyfit(xs[ok][inl], y2[ok][inl], 1)
    # image (x, row) line → math coords: y = (H − 1) − row; slope flips sign
    x0 = W / 2
    origin = np.array([x0, (H - 1) - (m * x0 + c)])
    return origin, float(np.degrees(np.arctan(-m)))
