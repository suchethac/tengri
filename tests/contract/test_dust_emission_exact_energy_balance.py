# SPDX-License-Identifier: BSD-3-Clause
"""Every energy-balanced dust emission type integrates to L_ir on the public grid.

The contract: ``integral(sed_dust_ir d nu) == L_ir`` for the spectrum
``predict_state`` publishes, evaluated on the model's own wavelength grid.
Template models used to normalize on their native grid and resample
afterwards, so the delivered spectrum carried the resampling error
(3-13% for Dale+2014, BOSA, THEMIS, Draine & Li on coarse grids; 7e-6 for
astrodust from the spinning-dust term riding outside the budget). They now
resample first and normalize on the evaluation grid.

Tolerances come from a measured run at z = 0 (2026-09-05): every template
model is 1.00000000 to eight digits; the analytic closures sit at
0.9999984-0.9999994 because the 2.725 K CMB contrast removes a physical
1e-6 of a 35 K blackbody. ``pah_drude`` is a building block that is not
energy balanced by design (0.00019) and ``energy_balance_split`` is a
partition, so both are excluded and the census below is the record of what
must run.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

import tengri
from tests._data_skip import PAHSPEC_EMISSION_TYPES, has_pahspec, requires_pahspec

pytestmark = pytest.mark.contract

_C_AA_PER_S = 2.99792458e18

# The names as a measured run listed them; a rename or removal must edit this
# on purpose. Written under the PUBLIC dust_emission.type spelling (Ruling
# R82/R84): ``draine2021_pah`` here, not the internal ``draine2021_pah_ir``
# registry key -- the grammar (and so tengri.list_dust_emission_models(), the
# source of _all_balanced_types() below) has never advertised the latter.
# See tests._dust_emission_names for the registry-key -> public-spelling map
# this list is written consistently with.
_REQUIRED = (
    "astrodust",
    "bosa",
    "casey2012",
    "dale2014",
    "dale2014_cigale",
    "dh02_ce01",
    "draine2021_pah",
    "draine_li2007",
    "draine_li2014",
    "graybody",
    "modified_blackbody",
    "schreiber2016",
    "schreiber2018",
    "themis",
)
_NOT_BALANCED_BY_DESIGN = ("pah_drude", "energy_balance_split")
# Menu spellings that select a component already covered under its canonical name.
_ALIASES_OF_REQUIRED = ("dl07", "dl14", "mbb")
_ANALYTIC = ("casey2012", "graybody", "modified_blackbody", "schreiber2016")
_RTOL_TEMPLATE = 1e-7
_RTOL_ANALYTIC = 5e-6

_COMPLETED: list[str] = []


@functools.lru_cache(maxsize=1)
def _ssp():
    return tengri.load_ssp("mist_c3k_hr_chabrier_wNE")


def _all_balanced_types() -> list[str]:
    excluded = _NOT_BALANCED_BY_DESIGN + _ALIASES_OF_REQUIRED
    return sorted(
        m["name"]
        for m in tengri.list_dust_emission_models()
        if m["status"] in ("production", "experimental") and m["name"] not in excluded
    )


def _integral_over_l_ir(dust_type: str) -> float:
    model = tengri.SEDModel.build(
        _ssp(),
        sfh={"type": ["dpl", "field"], "all_params": tengri.Fixed(tengri.DEFAULT)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": tengri.Fixed(tengri.DEFAULT),
        },
        dust_emission={"type": dust_type, "all_params": tengri.Fixed(tengri.DEFAULT)},
        redshift=tengri.Fixed(0.0),
    )
    state = model.predict_state({})
    wave_aa = np.asarray(state.wave, dtype=np.float64)
    sed = np.asarray(state.derived["sed_dust_ir"], dtype=np.float64)
    l_ir = float(np.asarray(state.derived["L_ir"]))
    assert l_ir > 0.0, f"{dust_type}: no absorbed luminosity (L_ir={l_ir})"
    nu = _C_AA_PER_S / wave_aa
    # nu descends with wavelength, so the signed trapezoid is negative.
    return float(-np.trapezoid(sed, nu)) / l_ir


def _all_balanced_type_params() -> list:
    """The census as parametrize cases; the PAH spellings gated on their grid.

    ``data/pahspec_draine2021.h5`` is untracked, so CI never has it; without it
    the Draine+2021 component publishes nothing (#1278) and the check would
    fail on a missing key rather than on physics. The gate skips the measurement
    and the census below treats a data-gated skip as recorded, not missing.
    """
    return [
        pytest.param(name, marks=requires_pahspec) if name in PAHSPEC_EMISSION_TYPES else name
        for name in _all_balanced_types()
    ]


@pytest.mark.parametrize("dust_type", _all_balanced_type_params())
def test_integral_of_sed_dust_ir_equals_l_ir(dust_type: str):
    ratio = _integral_over_l_ir(dust_type)
    rtol = _RTOL_ANALYTIC if dust_type in _ANALYTIC else _RTOL_TEMPLATE
    assert abs(ratio - 1.0) <= rtol, (
        f"{dust_type}: integral(sed_dust_ir)/L_ir = {ratio:.8f}, |1 - ratio| > {rtol:g}"
    )
    _COMPLETED.append(dust_type)


def test_census_every_required_type_completed():
    """Runs last in file order; a skip, rename, or removal above fails here, not silently.

    The one skip this census accepts is the data gate: a PAH spelling skipped
    because the untracked grid is absent is a known, named absence, not a
    silent drop, and it is subtracted only when the grid really is missing.

    Also pins ``_REQUIRED`` to the PUBLIC ``dust_emission`` spelling for the
    Draine+2021 PAHspec component (Ruling R82/R84): the registry key
    ``draine2021_pah_ir`` is an internal spelling ``SEDModel.build``'s grammar
    has refused directly since Ruling R82 (commit 8963b591f), reachable only
    through its alias ``draine2021_pah``. Checked against
    :func:`tests._dust_emission_names.dust_ir_registry_to_public`, the shared
    helper Ruling R84 introduced, rather than repeating that mapping by hand.
    """
    from tests._dust_emission_names import dust_ir_registry_to_public

    data_gated = set() if has_pahspec() else set(PAHSPEC_EMISSION_TYPES)
    missing = sorted(set(_REQUIRED) - set(_COMPLETED) - data_gated)
    assert not missing, (
        f"required dust emission types did not complete the balance check: {missing}"
    )
    unexpected = sorted(set(_all_balanced_types()) - set(_REQUIRED))
    assert not unexpected, f"new energy-balanced types must be added to _REQUIRED: {unexpected}"

    draine2021_public_name = dust_ir_registry_to_public()["draine2021_pah_ir"]
    assert draine2021_public_name in _REQUIRED and "draine2021_pah_ir" not in _REQUIRED, (
        "_REQUIRED must name the Draine+2021 PAHspec component by its public "
        f"spelling ({draine2021_public_name!r}), not the internal registry key "
        "'draine2021_pah_ir'"
    )
