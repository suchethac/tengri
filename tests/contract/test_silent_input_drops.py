# SPDX-License-Identifier: BSD-3-Clause
"""Inputs that were accepted and then silently ignored or scored wrongly (#3645, #3646).

One case per reported defect, each synthetic and small.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from tengri.observation.batched import GalaxySpectrum, TemplatePolicy, _prepare_galaxy
from tengri.observation.line_flux_data import LineFluxData
from tengri.observation.line_ratio_data import LineRatioData
from tengri.parameters._aliases import _REVERSE_ALIASES
from tengri.parameters.translate import (
    _build_param_map,
    _unknown_param_keys,
    get_internal_params,
)

pytestmark = pytest.mark.contract

SFH_FAMILIES = ["dpl", "tsnorm"]


class _NoDistSpec:
    """Parameters stub with no declared distributions (every entry is absent) and no ties."""

    def __init__(self):
        self.mirrors = {}

    def get_distribution(self, name):
        raise KeyError(name)


# ── #3645 item 2: alias table read from the wrong side ────────────────────────


@pytest.mark.parametrize("family", SFH_FAMILIES)
def test_legacy_alias_is_recognized_for_its_own_model(family):
    param_map = _build_param_map([family])
    for canonical, legacy in _REVERSE_ALIASES.items():
        if canonical not in param_map:
            continue
        params = {legacy: 1.0, "redshift": 0.1}
        assert _unknown_param_keys(params, param_map) == [], (family, legacy)
        out = get_internal_params(params, param_map, _NoDistSpec(), has_field=False)
        int_name, scale, offset = param_map[canonical]
        assert out[int_name] == pytest.approx(1.0 * scale + offset), (family, legacy)


@pytest.mark.parametrize("family", SFH_FAMILIES)
def test_canonical_name_of_another_model_is_rejected(family):
    param_map = _build_param_map([family])
    foreign = [c for c in _REVERSE_ALIASES if c not in param_map]
    assert foreign, "need a canonical SFH name that this model does not declare"
    for canonical in foreign:
        assert _unknown_param_keys({canonical: 1.0}, param_map) == [canonical], (family, canonical)


# ── #3646 item 1: photometry width against the template's filters ─────────────

_N_PIX = 20


def _galaxy(n_phot):
    phot = (
        {} if n_phot is None else {"phot_flux": np.ones(n_phot), "phot_err": np.full(n_phot, 0.1)}
    )
    return GalaxySpectrum(
        wave=np.linspace(4000.0, 5000.0, _N_PIX),
        flux=np.ones(_N_PIX),
        ivar=np.ones(_N_PIX),
        resolution=1000.0,
        z=0.1,
        **phot,
    )


def _policy(n_filters):
    return TemplatePolicy(
        lsf_n_bins=16,
        resample="point",
        rest_wave=np.linspace(3000.0, 9000.0, 50),
        sigma_v_zero=True,
        igm=False,
        n_filters=n_filters,
    )


@pytest.mark.parametrize(
    ("n_phot", "n_filters", "match"),
    [
        (1, 8, r"galaxy 3 has 1 photometric filters but the template has 8"),
        (8, None, r"galaxy 3 has 8 photometric filters but the template has None"),
    ],
    ids=["width-mismatch", "template-without-photometry"],
)
def test_photometry_width_must_match_template_filters(n_phot, n_filters, match):
    with pytest.raises(ValueError, match=match):
        _prepare_galaxy(3, _galaxy(n_phot), None, 16, None, _policy(n_filters))


def test_photometry_width_matching_template_is_accepted():
    _prepare_galaxy(0, _galaxy(8), None, 16, None, _policy(8))
    _prepare_galaxy(0, _galaxy(None), None, 16, None, _policy(None))


# ── #3646 item 2: missing lines (non-finite flux, bad errors) ─────────────────

_LINE_BASE = {"Halpha": (1.2e-16, 0.1e-16), "Hbeta": (3.5e-17, 0.5e-17)}


@pytest.mark.parametrize(
    "halpha",
    [
        (float("nan"), 0.1e-16),
        (float("inf"), 0.1e-16),
        (1.2e-16, 0.0),
        (1.2e-16, -0.1e-16),
        (1.2e-16, float("nan")),
    ],
    ids=["nan-flux", "inf-flux", "zero-error", "negative-error", "nan-error"],
)
def test_line_flux_data_refuses_missing_lines(halpha):
    with pytest.raises(ValueError, match="drop missing lines"):
        LineFluxData.from_dict({**_LINE_BASE, "Halpha": halpha})


def test_line_flux_data_accepts_finite_positive_lines():
    lfd = LineFluxData.from_dict(_LINE_BASE)
    assert lfd.n_lines == 2


@pytest.mark.parametrize(
    ("ratio", "error"),
    [
        (float("nan"), 0.1),
        (2.8, 0.0),
        (2.8, -0.1),
        (2.8, float("nan")),
    ],
    ids=["nan-ratio", "zero-error", "negative-error", "nan-error"],
)
def test_line_ratio_data_refuses_missing_ratios(ratio, error):
    with pytest.raises(ValueError, match="drop missing"):
        LineRatioData(
            numerators=("Halpha",),
            denominators=("Hbeta",),
            ratios=jnp.array([ratio]),
            errors=jnp.array([error]),
            numerator_waves=jnp.array([6562.8]),
            denominator_waves=jnp.array([4861.3]),
        )
