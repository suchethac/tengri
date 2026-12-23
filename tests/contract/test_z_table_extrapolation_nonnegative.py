# SPDX-License-Identifier: BSD-3-Clause
"""Linear continuation of the shipped z-tables stays non-negative past the table.

Every registered dust emission, SF radio, AGN radio and X-ray type is built
(through :func:`_build_free_z_models`) and each band table it produces is read
half a cell past both ends through :func:`interp_z_table` with
``extrapolate=True``; the continuation must stay finite and above
``-1e-12 x column peak``.
"""

from __future__ import annotations

import itertools
from collections import namedtuple
from collections.abc import Callable

import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform, WavePrecomp
from tengri.components._z_response import interp_z_table
from tengri.components.dust.emission.emission import DUST_EMISSION_MODELS
from tengri.components.radio.component import AGN_RADIO_MODELS, SF_RADIO_MODELS
from tengri.components.stellar.sps.dsps_wrapper import load_ssp_data
from tengri.components.xray import XRAY_MODELS
from tengri.forward.precompute.band_table import arrays_of
from tests._data_skip import DATA_DIR

pytestmark = pytest.mark.contract

_SSP_PATH = DATA_DIR / "fsps_prsc_miles_chabrier.h5"
_BANDS = ["galex_nuv", "sdss_r", "wise_w1", "wise_w3", "wise_w4", "herschel_250", "xray_soft"]

#: Dust emission types that build no band table, with the reason the builder records.
#: The table test asserts the reason, so an entry that stops being true fails.
_NO_BAND_TABLE: dict[str, str] = {
    "bosa": "dust emission template is not homogeneous in L_ir: its shape depends on "
    "luminosity, so a constant per-filter response cannot represent it",
    "dh02_ce01": "dust emission template is not homogeneous in L_ir: its shape depends on "
    "luminosity, so a constant per-filter response cannot represent it",
}

_ZModelBundle = namedtuple(
    "_ZModelBundle", ["model", "dust_type", "radio_sf", "radio_agn", "xray_type"]
)


def _dust_types() -> list[str]:
    """Dust emission types covered by the fixture.

    Taken from :data:`DUST_EMISSION_MODELS` at import time. ``pah_drude`` is
    skipped: it is a PAH building block, not an energy-balanced dust emission
    model. Names that resolve to the same callable (``dl07``/``draine_li2007``,
    ``dl14``/``draine_li2014``, ``mbb``/``modified_blackbody``) are deduplicated
    so each dust function is covered exactly once.
    """
    seen: set[Callable] = set()
    types: list[str] = []
    for name in sorted(DUST_EMISSION_MODELS):
        if name == "pah_drude":
            continue
        fn = DUST_EMISSION_MODELS[name]
        if fn in seen:
            continue
        seen.add(fn)
        types.append(name)
    return types


def _xray_types() -> list[str]:
    """Accepted ``xray={'type': ...}`` values covered by the fixture.

    From :data:`XRAY_MODELS` in ``tengri.components.xray``; the builder validates
    the name through ``parameters.groups._require_type("xray", ...)``, whose menu
    is ``parameters.groups._valid_xray_types`` derived from :data:`XRAY_MODELS`.
    The ``"none"`` disable toggle is excluded (as for radio: it builds no table
    to check), and ``"simple"``/``"yang20"`` wrap the same callable, so the
    alias is deduplicated by callable identity.
    """
    seen: set[Callable | None] = set()
    types: list[str] = []
    for name in sorted(XRAY_MODELS):
        if name == "none":
            continue
        entry = XRAY_MODELS[name]
        fn = entry.callable if hasattr(entry, "callable") else entry
        if fn in seen:
            continue
        seen.add(fn)
        types.append(name)
    return types


def _build_free_z_models() -> list[_ZModelBundle]:
    """Fixture parameters: one model per dust type.

    The number of models equals the number of dust types. Each SF radio, AGN
    radio and X-ray type appears at least once, pairing :func:`itertools.cycle`
    over the shorter lists. ``dale2014`` templates carry their own radio tail, so
    it is built with SF radio type ``"none"``.
    """
    dust_types = _dust_types()
    sf_types = [rt for rt in SF_RADIO_MODELS if rt != "none"]
    agn_types = [rt for rt in AGN_RADIO_MODELS if rt != "none"]
    xray_types = _xray_types()

    bundles: list[_ZModelBundle] = []
    sf_cycle = itertools.cycle(sf_types)
    agn_cycle = itertools.cycle(agn_types)
    xray_cycle = itertools.cycle(xray_types)
    for dust_type in dust_types:
        radio_sf = "none" if dust_type == "dale2014" else next(sf_cycle)
        bundles.append(
            _ZModelBundle(
                model=None,
                dust_type=dust_type,
                radio_sf=radio_sf,
                radio_agn=next(agn_cycle),
                xray_type=next(xray_cycle),
            )
        )
    return bundles


_FREE_Z_MODELS = _build_free_z_models()


def _build_z_model(
    dust_type: str,
    radio_sf: str,
    radio_agn: str,
    xray_type: str,
    *,
    redshift,
) -> SEDModel:
    """Build a free-redshift WavePrecomp model for one (dust, radio, xray) choice."""
    return SEDModel.build(
        ssp_data=load_ssp_data(str(_SSP_PATH)),
        observation=Observation(photometry=Photometry.from_names(_BANDS)),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        dust_emission={"type": dust_type, "all_params": Fixed(DEFAULT)},
        radio={
            "sf": {"type": radio_sf},
            "agn": {"type": radio_agn},
            "all_params": Fixed(DEFAULT),
        },
        xray={"type": xray_type, "all_params": Fixed(DEFAULT)},
        neb={"type": "none"},
        redshift=redshift,
        approx=WavePrecomp(n_z=60, z_min=0.01, z_max=10.0),
    )


#: These cover every radio and X-ray type; the remaining dust types run in the slow tier.
_N_FAST_MODELS = 5


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(b, id=b.dust_type, marks=() if i < _N_FAST_MODELS else pytest.mark.slow)
        for i, b in enumerate(_FREE_Z_MODELS)
    ],
)
def free_z_model(request):
    """A free-redshift WavePrecomp model with dust infrared, radio and X-ray emission."""
    if not _SSP_PATH.is_file():
        pytest.skip(f"needs {_SSP_PATH}")
    bundle = request.param
    model = _build_z_model(
        bundle.dust_type,
        bundle.radio_sf,
        bundle.radio_agn,
        bundle.xray_type,
        redshift=Uniform(0.01, 10.0),
    )
    return _ZModelBundle(
        model,
        bundle.dust_type,
        bundle.radio_sf,
        bundle.radio_agn,
        bundle.xray_type,
    )


@pytest.mark.parametrize(
    ("component", "table_name", "keys"),
    [
        ("dust_emission", "emission_band_response", ("values",)),
        ("radio", "term_band_response", ("R", "S_ref")),
        ("xray", "term_band_response", ("R", "S_ref")),
    ],
)
def test_shipped_tables_stay_nonnegative_past_the_ends(free_z_model, component, table_name, keys):
    """Every tabulated response is finite and >= -1e-12 x column peak past both ends."""
    table = arrays_of(free_z_model.model.band_table(component, table_name))
    if component == "dust_emission" and free_z_model.dust_type in _NO_BAND_TABLE:
        assert table is None, f"{free_z_model.dust_type} builds a table: drop its entry"
        decline = free_z_model.model.band_table_decline(component, table_name)
        assert decline.reason == _NO_BAND_TABLE[free_z_model.dust_type]
        return
    assert table is not None, f"{component}: no {table_name} was built"
    for key in keys:
        values = np.asarray(table[key])
        assert np.any(values > 0.0), f"{component}.{key} is all zero: nothing is checked"
        outside = _outside_values(table["ln1pz"], values)
        assert np.all(np.isfinite(outside)), f"{component}.{key}: non-finite past the table"
        assert _stays_nonnegative(values, outside), (
            f"{component}.{key} dips below -1e-12 x column peak past the table "
            f"(min {outside.min():.3e} at {np.unravel_index(outside.argmin(), outside.shape)})"
        )


def _outside_values(nodes, values) -> np.ndarray:
    """Read values half a cell past each end of nodes, through the shipped reader."""
    nodes = np.asarray(nodes)
    z_out = np.expm1([1.5 * nodes[0] - 0.5 * nodes[1], 1.5 * nodes[-1] - 0.5 * nodes[-2]])
    table = {"ln1pz": nodes, "values": values}
    return np.stack([np.asarray(interp_z_table(table, z, extrapolate=True)) for z in z_out])


def _stays_nonnegative(values, outside) -> bool:
    """True when the extrapolated values stay above -1e-12 x column peak."""
    return bool(np.all(outside >= -1e-12 * np.max(values, axis=0)))


def test_registry_types_are_all_built():
    """The fixture builds every SF radio, AGN radio and X-ray type, and each dust function."""
    assert {b.radio_sf for b in _FREE_Z_MODELS} == set(SF_RADIO_MODELS)
    assert {b.radio_agn for b in _FREE_Z_MODELS} == set(AGN_RADIO_MODELS) - {"none"}
    assert {b.xray_type for b in _FREE_Z_MODELS} == set(_xray_types())
    built = {DUST_EMISSION_MODELS[b.dust_type] for b in _FREE_Z_MODELS}
    assert built == {fn for name, fn in DUST_EMISSION_MODELS.items() if name != "pah_drude"}


def test_a_steep_end_cell_is_held_at_zero():
    """An end node at a tenth of its neighbor continues to 1.5 * 0.1 - 0.5 = -0.35, held at 0."""
    values = np.ones((5, 1))
    values[-1] = 0.1
    outside = _outside_values(np.linspace(0.0, 1.0, 5), values)
    np.testing.assert_allclose(outside[:, 0], [1.0, 0.0], rtol=1e-12)
    assert _stays_nonnegative(values, outside)


def test_a_signed_table_keeps_its_line():
    """A table whose end node is negative continues along the line, and the check sees it."""
    values = np.ones((5, 1))
    values[-1] = -0.1
    outside = _outside_values(np.linspace(0.0, 1.0, 5), values)
    np.testing.assert_allclose(outside[:, 0], [1.0, -0.65], rtol=1e-12)
    assert not _stays_nonnegative(values, outside)
