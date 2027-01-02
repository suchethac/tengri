# SPDX-License-Identifier: BSD-3-Clause
"""Full escape leaves no nebular emission, for every backend that has an escape fraction.

With neb_fesc = 1 every ionizing photon escapes, so no gas is ionized and the nebular
continuum and the emission lines are exactly zero. The same model at neb_fesc = 0 must
be strictly positive, so the zero cannot come from a model that has no nebular emission.
The backends are read from the registry: a backend is covered when its class declares a
neb_fesc parameter. A backend is left out of the sweep only when its build refuses on the
tracked data (MAPPINGS), or when its grid is absent or the flat placeholder on this machine
(CLOUDY, CB_19). Cue is never left out, so the sweep is never empty.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform
from tengri.components.nebular import NEBULAR_MODELS
from tengri.components.nebular._models import nebular_backend_classes
from tengri.components.nebular._recombination_coeffs import ALPHA_1, ALPHA_B
from tengri.components.nebular.cloudy_cb19 import CB19Backend, CB19DegenerateGridError
from tengri.components.nebular.mappings_photo import MappingsPhotoStellarBackend
from tengri.config.exceptions import TengriIOError
from tests._data_skip import requires_cloudy_grid

_BANDS = ["galex_nuv", "des_g", "des_r", "wise_w1"]
_Z = 0.15

# Refused on the tracked data itself, so the refusal is the same on every machine (MAPPINGS
# ionizes with Starburst99). The parked-backend test asserts the named refusal.
_REFUSED_BY_TRACKED_DATA = {"mappings": TengriIOError}


def _cb19_builds_here() -> bool:
    """True when the CB_19 grid this machine resolves is not the flat placeholder (#924)."""
    try:
        CB19Backend()
    except CB19DegenerateGridError:
        return False
    return True


# Data gates for the backends whose grid is not tracked. CLOUDY is absent on CI. CB_19 is the
# flat placeholder on a developer checkout and the synthetic fixture on CI, so it is gated on
# the backend's own loader rather than on a file path.
_DATA_MARKS = {
    "cloudy": [requires_cloudy_grid],
    "cb19": [
        pytest.mark.skipif(
            not _cb19_builds_here(),
            reason="the CB_19 grid resolved on this machine is the flat placeholder (#924), "
            "so CB19Backend refuses to build (CB19DegenerateGridError)",
        )
    ],
}


def _backends_declaring_neb_fesc() -> list[str]:
    """Return the grammar names of the registered backends whose class has neb_fesc."""
    grammar_name = {
        entry.config_backend: name
        for name, entry in NEBULAR_MODELS.items()
        if entry.config_backend
    }
    return sorted(
        grammar_name[config_name]
        for config_name, cls in nebular_backend_classes().items()
        if "neb_fesc" in {getattr(p, "name", p) for p in cls.parameters()}
    )


_FESC_BACKENDS = [
    name for name in _backends_declaring_neb_fesc() if name not in _REFUSED_BY_TRACKED_DATA
]


def _build(ssp_data, backend: str, neb_fesc: object | None):
    """Build a dusty-free SED model whose nebular block is ``backend``.

    ``neb_fesc`` is the value of the escape-fraction key, or None to leave it undeclared.
    """
    neb = {
        "type": backend,
        **({"ionizing_combine": "per_age"} if backend == "cue" else {}),
        "all_params": Fixed(DEFAULT),
    }
    if neb_fesc is not None:
        neb["fesc"] = neb_fesc
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=ssp_data,
            observation=Observation(photometry=Photometry.from_names(_BANDS)),
            redshift=Fixed(_Z),
            sfh={
                "type": "dpl",
                "all_params": Fixed(DEFAULT),
                "age_frac": Uniform(0.00362663, 0.725327),
                "log_total_mass": Uniform(8, 12),
            },
            neb=neb,
        )


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(name, marks=_DATA_MARKS.get(name, []), id=name) for name in _FESC_BACKENDS
    ],
)
def nebular_model(request, ssp_data_fsps):
    """One build per backend; the escape fraction stays free so the test re-evaluates it."""
    model = _build(ssp_data_fsps, request.param, Uniform(0.0, 1.0))
    return model, dict(model.spec.sample(jax.random.PRNGKey(0)))


def _nebular_sed_and_lines(model, params, fesc: float):
    """Return the nebular continuum L_nu [erg/s/Hz] and the line luminosities [erg/s]."""
    derived = model.predict_state({**params, "neb_fesc": fesc}).derived
    return np.asarray(derived["sed_nebular"]), np.asarray(derived["line_lums"])


@pytest.mark.limit
def test_full_escape_gives_zero_nebular_continuum_and_lines(nebular_model):
    """At neb_fesc = 1 all ionizing photons escape, so the nebular continuum and lines are zero.

    The same model at neb_fesc = 0 must emit, so the zero is not a missing component.
    """
    model, params = nebular_model
    sed_escaped, lines_escaped = _nebular_sed_and_lines(model, params, 1.0)
    np.testing.assert_array_equal(sed_escaped, 0.0)
    np.testing.assert_array_equal(lines_escaped, 0.0)

    sed_none, lines_none = _nebular_sed_and_lines(model, params, 0.0)
    assert np.sum(np.abs(sed_none)) > 0.0
    assert np.sum(np.abs(lines_none)) > 0.0


@pytest.mark.limit
@pytest.mark.parametrize("fesc", [0.25, 0.5])
def test_nebular_lines_scale_as_the_lyc_escape_factor(nebular_model, fesc):
    """With no dust, the summed nebular lines scale as (1 - f) / (1 + (alpha_1/alpha_B) f).

    This is the escape branch of the k-factor in ``lyc_dust_escape_factor``, written out
    here with the imported Ferland (1980) coefficients. The dust share is zero because
    ``neb_fdust_frac`` sits at its default.
    """
    model, params = nebular_model
    _, lines_none = _nebular_sed_and_lines(model, params, 0.0)
    _, lines_esc = _nebular_sed_and_lines(model, params, fesc)
    alpha_ratio = ALPHA_1 / ALPHA_B
    k = (1.0 - fesc) / (1.0 + alpha_ratio * fesc)
    np.testing.assert_allclose(np.sum(lines_esc) / np.sum(lines_none), k, rtol=1e-9)


@pytest.mark.limit
def test_escape_sweep_includes_cue():
    """Cue is never parked and its grid is tracked, so the sweep cannot check nothing."""
    assert "cue" in _FESC_BACKENDS
    assert "cue" not in _DATA_MARKS


@pytest.mark.limit
def test_parked_backend_still_refuses_to_build(ssp_data_fsps):
    """The parked MAPPINGS backend must still refuse via its own grid-completeness guard.

    ``SEDModel.build`` now refuses earlier with a ConfigError naming #2082, before any
    grid is read, so the backend's own ``TengriIOError`` guard (51.2% NaN in the shipped
    grid, issue #2082) is exercised by constructing the class directly through
    ``from_spec`` instead of through the grammar.
    """
    spec = SimpleNamespace(
        nebular_mappings_grid_path=None,
        nebular_mappings_model=None,
        nebular_mappings_density=None,
        nebular_mappings_ionizing_source_warning="suppress",
    )
    with pytest.raises(TengriIOError):
        MappingsPhotoStellarBackend.from_spec(spec, ssp_data_fsps)
