# SPDX-License-Identifier: BSD-3-Clause
"""TEA is Faucher & Blanton (2024), Eq. 3, with A_V as the overall scale (#3081).

The curve is pinned against the equation evaluated by hand here (NumPy and SciPy, not the
JAX code under test), and against values read off the paper's figure of TEA curves. The
last term is taken with -f2: the equation as typeset in arXiv:2401.11007v1 has +f2, which
the figure and the paper's own description of the term both contradict.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import erf

import tengri
from tengri import DEFAULT, FREE, Fixed
from tengri.components.dust.attenuation import tea
from tengri.config.exceptions import ParameterError

pytestmark = pytest.mark.regression_paper


def _eq3_over_av(wave_aa, p, bump):
    """Faucher & Blanton (2024) Eq. 3 divided by A_V, written out independently."""
    lg = np.log10(wave_aa)
    f1 = lg - 3.312
    f2 = 16.0 * (lg - 3.285)
    skew = (1.0 + erf(6.95 * f1)) * (1.0 + (6.0 * f1) ** 2) ** -1.5
    shift = -0.25 * (f2**5 / (f2**4 + 1.0) - f2)
    return (wave_aa / 5500.0) ** p + bump * (skew + shift)


@pytest.mark.parametrize("p, bump", [(-0.8, 1.0), (-0.8, 0.0), (-2.5, 0.3), (-0.2, 4.0)])
def test_curve_equals_eq3_by_hand(p, bump):
    wave = np.array([1000.0, 1500.0, 1928.0, 2175.0, 2600.0, 3500.0, 5500.0, 9000.0, 2.0e4])
    got = np.asarray(tea(jnp.asarray(wave), dust_tea_slope=p, dust_tea_bump=bump))
    np.testing.assert_allclose(got, _eq3_over_av(wave, p, bump), rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    "log_lam, bump, read_off",
    [(3.0, 1.0, 3.91), (3.335, 1.0, 3.40), (3.335, 0.5, 2.77), (4.0, 1.0, 0.65), (4.0, 0.0, 0.62)],
)
def test_curve_matches_the_paper_figure(log_lam, bump, read_off):
    """A_V = 1, p = -0.8 curves of the paper's TEA figure, read to about 0.02."""
    k = float(tea(jnp.asarray([10.0**log_lam]), dust_tea_slope=-0.8, dust_tea_bump=bump)[0])
    assert k == pytest.approx(read_off, abs=0.03)


def test_bump_off_is_the_power_law():
    wave = jnp.geomspace(1000.0, 3.0e4, 50)
    got = tea(wave, dust_tea_slope=-1.3, dust_tea_bump=0.0)
    np.testing.assert_allclose(np.asarray(got), (np.asarray(wave) / 5500.0) ** -1.3, rtol=1e-12)


def test_tea_has_no_default_curve():
    with pytest.raises(TypeError):
        tea(jnp.asarray([5500.0]))


@pytest.fixture
def ssp(synthetic_ssp_wide):
    return synthetic_ssp_wide


def _build(ssp, **dust):
    return tengri.SEDModel.build(
        ssp_data=ssp,
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        dust_attenuation={"type": "two_component", "law": "tea", **dust},
        neb={"type": "none"},
        redshift=Fixed(0.1),
    )


@pytest.mark.parametrize(
    "dust, missing",
    [
        ({"all_params": Fixed(DEFAULT)}, "dust_tea_bump, dust_tea_slope"),
        ({"tea_slope": Fixed(-1.0), "all_params": Fixed(DEFAULT)}, "dust_tea_bump"),
    ],
)
def test_selecting_tea_requires_both_parameters(ssp, dust, missing):
    with pytest.raises(ParameterError, match=f"no default curve.*Missing: {missing}"):
        _build(ssp, **dust)


def test_tea_builds_with_values_and_with_free(ssp):
    _build(ssp, tea_slope=Fixed(-1.0), tea_bump=Fixed(0.5), all_params=Fixed(DEFAULT))
    model = _build(ssp, all_params=FREE)
    assert {"dust_tea_slope", "dust_tea_bump"} <= set(model.spec.free_params)
    assert model.spec.get_distribution("dust_tea_slope").bounds == (-5.0, 0.0)
    assert model.spec.get_distribution("dust_tea_bump").bounds == (0.0, 5.0)


def test_delta_with_tea_is_refused_naming_the_new_names(ssp):
    with pytest.raises(ParameterError, match=r"tea_slope.*tea_bump|tea_bump.*tea_slope"):
        _build(ssp, tea_slope=Fixed(-1.0), tea_bump=Fixed(0.5), delta=Fixed(-0.2))


def test_retired_tea_scatter_names_the_new_names(ssp):
    with pytest.raises(ValueError, match=r"dust_tea_slope.*dust_tea_bump"):
        _build(ssp, tea_slope=Fixed(-1.0), tea_bump=Fixed(0.5), tea_scatter=Fixed(0.1))


def test_slope_value_reaches_the_curve(ssp):
    """A Fixed slope moves the attenuated SED: the parameter is wired, not inert."""
    a = _build(ssp, tea_slope=Fixed(-0.5), tea_bump=Fixed(0.5), all_params=Fixed(DEFAULT))
    b = _build(ssp, tea_slope=Fixed(-2.5), tea_bump=Fixed(0.5), all_params=Fixed(DEFAULT))
    sa = np.asarray(a.predict(dict(a.spec.sample(jax.random.PRNGKey(0)))).rest_sed())
    sb = np.asarray(b.predict(dict(b.spec.sample(jax.random.PRNGKey(0)))).rest_sed())
    assert float(np.max(np.abs(sa / np.where(sb > 0, sb, 1) - 1))) > 1e-3
