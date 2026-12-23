# SPDX-License-Identifier: BSD-3-Clause
"""Contract: ``WavePrecomp`` sizes its redshift table from ``catalog_z_range``.

With no explicit ``n_z`` the table defaults to 250 nodes, or, when a
``catalog_z_range`` is set, to one node per 0.0018 in ln(1+z), floored at 25 and
capped at 250. That keeps the redshift interpolation error at or below 25
percent of the lookup table's own error against exact (4e-4 against 1.56e-3,
#3153).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

pytestmark = pytest.mark.contract

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, WavePrecomp, load_ssp_data
from tengri.forward.sed_model import resolve_n_z

_SSP = "data/ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5"
_BANDS = ["sdss_g", "sdss_r", "sdss_i"]
_Z_RANGE = (0.5, 0.7)
_ZS = np.linspace(_Z_RANGE[0], _Z_RANGE[1], 20)


@lru_cache(maxsize=1)
def _ssp():
    return load_ssp_data(_SSP)


@lru_cache(maxsize=1)
def _obs():
    return Observation(photometry=Photometry.from_names(_BANDS))


def _build(n_z):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=_ssp(),
            observation=_obs(),
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            dust_attenuation={"type": "single_component", "law": "calzetti", "tau_v": Fixed(0.3)},
            redshift=Fixed(0.55),
            approx=WavePrecomp(catalog_z_range=_Z_RANGE, n_z=n_z),
        )


def test_resolve_n_z_no_range_is_default():
    assert resolve_n_z(WavePrecomp(), 0.0, 3.0) == 250


def test_resolve_n_z_from_range_is_floored_and_capped():
    # The width rule only applies when catalog_z_range is set; z_min/z_max are
    # the resolved bounds, equal to the range.
    # ln(2.11) - ln(2.0) = 0.0535 -> ceil(0.0535/0.0018) + 1 = 31.
    assert resolve_n_z(WavePrecomp(catalog_z_range=(1.00, 1.11)), 1.00, 1.11) == 31
    # ln(1.01) - ln(1.0) = 0.00995 -> 7, floored to 25.
    assert resolve_n_z(WavePrecomp(catalog_z_range=(0.0, 0.01)), 0.0, 0.01) == 25
    # ln(4) - ln(1) = 1.386 -> ceil(1.386/0.0018) + 1 = 771, capped at 250.
    assert resolve_n_z(WavePrecomp(catalog_z_range=(0.0, 3.0)), 0.0, 3.0) == 250
    # ln(1.5) - ln(1.05) = 0.357 -> ceil(0.357/0.0018) + 1 = 200.
    assert resolve_n_z(WavePrecomp(catalog_z_range=(0.05, 0.5)), 0.05, 0.5) == 200


def test_resolve_n_z_honors_explicit_n_z():
    cfg = WavePrecomp(n_z=100)
    assert resolve_n_z(cfg, 1.00, 1.11) == 100
    assert resolve_n_z(cfg, 0.0, 3.0) == 100


def _node_count(model) -> int:
    return len(np.asarray(model._response_z_nodes()))


def test_default_table_follows_the_range_width_and_stays_within_the_bound():
    """Range (0.5, 0.7) is 0.1252 wide in ln(1+z): 71 nodes by default, 250 when asked.

    The default table's interpolation error against the 250-node table stays at or below
    4e-4 (measured 3.4e-4 on the 13-band reference model; the g, r, i model here is less
    demanding). The node count is asserted first, so a rule that returned 250 or the floor
    of 25 fails before the accuracy is looked at.
    """
    default_model = _build(None).with_runtime_redshift(_Z_RANGE)
    converged_model = _build(250).with_runtime_redshift(_Z_RANGE)
    assert _node_count(default_model) == 71
    assert _node_count(converged_model) == 250

    worst = 0.0
    for z in _ZS:
        params = {"redshift": float(z)}
        got = np.asarray(default_model.predict_photometry(params))
        ref = np.asarray(converged_model.predict_photometry(params))
        rel = np.abs(got - ref) / np.maximum(np.abs(ref), 1e-10)
        worst = max(worst, float(rel.max()))
    assert worst <= 4e-4, f"worst relative difference {worst:g} > 4e-4"


def test_promotion_without_a_declared_range_keeps_the_default_table():
    """A redshift override promotes the model over an internal span; the table stays at 250.

    The width rule is for a ``catalog_z_range`` the user declared. Applied to the promotion
    span it moved an overridden fit up to 2e-5 away from a direct build at that redshift.
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = SEDModel.build(
            ssp_data=_ssp(),
            observation=_obs(),
            sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.55),
            approx=WavePrecomp(),
        )
    assert _node_count(base.with_runtime_redshift((0.55, 0.65))) == 250


@pytest.mark.parametrize(("n_z", "expected"), [(None, 250), (60, 60)])
def test_joint_runtime_z_build_resolves_n_z(ssp_data_wne, monkeypatch, n_z, expected):
    """The spectrum table asks for 250 nodes by default, whatever the width of the range.

    The width rule of ``resolve_n_z`` was measured on photometry only, so it must not size the
    spectrum table; an explicit ``n_z`` is honored. The request is recorded rather than the
    built table, whose IGM redshift axis has its own floor of 400 nodes.
    """
    import warnings

    from tengri.components.igm.component import IGMSEDComponent

    requested = []
    original = IGMSEDComponent.precompute_spec_factors

    def _record(self, *args, **kwargs):
        requested.append(kwargs["redshift_spec"]["n_z"])
        return original(self, *args, **kwargs)

    from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, WavePrecomp
    from tengri.observation.spectroscopy import Spectroscopy

    obs = Observation(
        photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]),
        spectroscopy=Spectroscopy(
            resample="conserving", wave_obs=np.linspace(4000.0, 7900.0, 300), resolution=2000.0
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = SEDModel.build(
            ssp_data=ssp_data_wne,
            observation=obs,
            redshift=Fixed(0.1),
            sfh={"type": "tsnorm", "all_params": Fixed(DEFAULT)},
            neb={"type": "none"},
            igm={"type": "madau"},
        )
        monkeypatch.setattr(IGMSEDComponent, "precompute_spec_factors", _record)
        model = SEDModel(
            base.spec,
            ssp_data_wne,
            observation=obs,
            approx=WavePrecomp(catalog_z_range=(0.05, 0.3), n_z=n_z),
        )
        spectrum = np.asarray(model.predict_spectrum({"redshift": 0.12}))
    assert requested and set(requested) == {expected}
    assert model._approx.get("spectrum_precomp"), "the spectrum table did not engage"
    assert np.all(np.isfinite(spectrum))
