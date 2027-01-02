# SPDX-License-Identifier: BSD-3-Clause
"""#4379: the four ``chem_evol`` parameters reach the ``met`` group.

``tengri.describe('chem_evol')`` lists ``chem_yield``, ``chem_eta_outflow``,
``chem_f_gas_init`` and ``chem_return_frac``, and the met registry declares a
prior for each, but the ``met`` group refused all four: ``_partition_by_group``
routed every ``chem_*`` name to ``_structural`` and ``_extract_short_name``
had no ``chem_`` branch. ``met={'type': 'chem_evol', ...}`` rejected the keys
and ``all_params: FREE`` freed none, so through ``SEDModel.build`` a chem_evol
model always ran at the hard-coded fallbacks in the stellar component and no
fit could vary them.

These contracts pin the routing (short and full spellings), the wildcard, the
``to_groups`` round trip, the refusal of a typo'd key, and that each parameter
reaches ``predict_photometry``. Built on the synthetic wide SSP so it runs on
CI without the ``data/`` grids.
"""

from __future__ import annotations

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fixed, Observation, Photometry, SEDModel
from tengri.observation.photometry import FilterCurve
from tengri.parameters.groups import parse_groups
from tengri.parameters.priors import Uniform

pytestmark = pytest.mark.contract

# Declared chem_evol ranges in components/stellar/sfh/met_registry.py:
# yield (0.005, 0.1), eta_outflow (0.0, 10.0), f_gas_init (0.55, 0.99),
# return_frac (0.2, 0.6). Each prior sits strictly inside its declared range.
CHEM_PRIORS = {
    "chem_yield": Uniform(0.02, 0.08),
    "chem_eta_outflow": Uniform(1.0, 5.0),
    "chem_f_gas_init": Uniform(0.6, 0.8),
    "chem_return_frac": Uniform(0.3, 0.5),
}
# The met group reads short names; _extract_short_name strips the prefix.
CHEM_SHORT = {full: full[len("chem_") :] for full in CHEM_PRIORS}


def _parse(**kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if "redshift" not in kwargs:
            kwargs["redshift"] = Fixed(0.1)
        kwargs.setdefault("sfh", {"type": ["dpl", "field"]})
        return parse_groups(**kwargs)


def _tophat(center: float, frac: float = 0.16, n: int = 40) -> FilterCurve:
    """Tapered top-hat filter, the builder tests/conftest.py pairs with the synthetic SSPs."""
    wave = jnp.linspace(center * (1.0 - frac), center * (1.0 + frac), n)
    trans = jnp.sin(jnp.linspace(0.0, jnp.pi, n)) * 0.6
    return FilterCurve(wave=wave, trans=trans, name=f"b{int(center)}")


@pytest.fixture(scope="module")
def obs():
    """Three-band top-hat photometry over the bright part of the synthetic SSP grid."""
    centers = (3500.0, 4800.0, 6200.0)
    return Observation(photometry=Photometry(filters=tuple(_tophat(c) for c in centers)))


@pytest.mark.parametrize("given", [*CHEM_SHORT.values(), *CHEM_PRIORS])
def test_prior_given_in_met_group_reaches_the_spec(given):
    """Short and full spellings both land on the full chem_* name, with that prior."""
    full = given if given.startswith("chem_") else f"chem_{given}"
    spec = _parse(met={"type": "chem_evol", given: CHEM_PRIORS[full]})
    assert full in spec.free_params
    assert spec.get_distribution(full) == CHEM_PRIORS[full]


def test_all_params_free_frees_all_four():
    """met={'type': 'chem_evol', 'all_params': FREE} frees all four."""
    spec = _parse(met={"type": "chem_evol", "all_params": FREE})
    assert set(CHEM_PRIORS) <= set(spec.free_params)


def test_round_trip_preserves_the_four_distributions():
    """parse_groups(**spec.to_groups()) gives the same distributions for the four."""
    met = {"type": "chem_evol", **{CHEM_SHORT[f]: p for f, p in CHEM_PRIORS.items()}}
    spec = _parse(met=met)
    roundtripped = _parse(**spec.to_groups())
    for full, prior in CHEM_PRIORS.items():
        assert spec.get_distribution(full) == roundtripped.get_distribution(full) == prior


@pytest.mark.parametrize("full", list(CHEM_PRIORS))
def test_chem_param_moves_the_photometry(synthetic_ssp_wide, obs, full):
    """lo -> hi inside the prior moves at least one band by more than 1e-3 relative.

    The return fraction is checked with an outflow: in a closed box (eta = 0) the yield is
    per unit locked-up mass, so Z depends on the gas fraction alone and R cancels exactly.
    """
    met = {"type": "chem_evol", CHEM_SHORT[full]: CHEM_PRIORS[full]}
    if full == "chem_return_frac":
        met["eta_outflow"] = Fixed(2.0)
    model = SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=obs,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        met=met,
        redshift=Fixed(0.1),
    )
    lo, hi = (float(v) for v in CHEM_PRIORS[full].bounds)
    flux_lo = np.asarray(model.predict_photometry({full: lo}))
    flux_hi = np.asarray(model.predict_photometry({full: hi}))
    max_rel_change = float(np.max(np.abs(flux_hi / flux_lo - 1.0)))
    assert max_rel_change > 1e-3, (
        f"{full}: photometry did not move between {lo} and {hi} "
        f"(max relative change {max_rel_change:.3e})"
    )


def test_typo_key_still_raises():
    """A typo key (met={'type': 'chem_evol', 'yeild': 0.02}) still raises."""
    with pytest.raises(ValueError, match="yeild"):
        _parse(met={"type": "chem_evol", "yeild": 0.02})
