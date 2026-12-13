r"""Edge cases of the secant-circle law and of the mask → angle instrument (CLAUDE.md §3: θ = 10°, 90°, 170°).

            ___---___
         .-'         '-.          cos θ = b / R      (b > 0: center below the substrate → θ < 90°)
        /       O       \
  ─────┴────────┼────────┴─────   substrate
     θ_L        b        θ_R

Near 0° and 180° a baseline error Δb moves θ by ≈ Δb / (R sin θ), so the instrument tolerance is
stated per angle and the synthetic drops are made large enough (≥ 12 px tall at 10°).
"""

import numpy as np
import pytest

from src.measure.fit import CircleFit, circle_contact_angle
from src.measure.mask_fit import fit_mask
from test_mask_fit import CFG, render_cap  # tests/ is on sys.path under pytest (prepend import mode)


@pytest.mark.parametrize("theta", [10.0, 90.0, 170.0])
@pytest.mark.parametrize("R", [5.0, 37.5, 400.0])
def test_closed_form_theta_from_b_R_exact(theta, R):
    b = R * np.cos(np.radians(theta))  # signed: center b below the substrate y = 0
    fit = CircleFit(xc=3.0, yc=-b, R=R, rms=0.0)
    assert circle_contact_angle(fit) == pytest.approx(theta, abs=1e-9)


def test_closed_form_sign_convention():
    # center below the substrate (b > 0) → acute; above (b < 0) → obtuse
    assert circle_contact_angle(CircleFit(0.0, -5.0, 10.0, 0.0)) == pytest.approx(60.0, abs=1e-9)
    assert circle_contact_angle(CircleFit(0.0, 5.0, 10.0, 0.0)) == pytest.approx(120.0, abs=1e-9)


# (θ, contact half-width a, canvas H=W, substrate origin) — drop sizes chosen so the cap is resolvable:
#   10°: height = a·tan(5°) = 13.1 px;  90°: R = 45 px;  170°: R = a / sin 170° = 115 px
EDGE_CAPS = [
    (10.0, 150.0, 512, (256.0, 100.0)),
    (90.0, 45.0, 256, (128.0, 60.0)),
    (170.0, 20.0, 320, (160.0, 40.0)),
]


@pytest.mark.parametrize("theta, a, size, origin", EDGE_CAPS)
def test_mask_instrument_edge_angles_within_2deg(theta, a, size, origin):
    g = render_cap(theta, a=a, H=size, W=size, origin=origin)
    fits = fit_mask(g, CFG)
    assert len(fits) == 1
    f = fits[0]
    if theta == 10.0:
        assert f.height_px >= 12.0
    for sf in (f.L, f.R):
        assert sf.valid, sf.reason
        assert sf.theta == pytest.approx(theta, abs=2.0)


@pytest.mark.parametrize("theta, a, size, origin", EDGE_CAPS)
def test_mask_instrument_left_right_symmetric(theta, a, size, origin):
    f = fit_mask(render_cap(theta, a=a, H=size, W=size, origin=origin), CFG)[0]
    assert f.L.theta == pytest.approx(f.R.theta, abs=0.5)
