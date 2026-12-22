# SPDX-License-Identifier: BSD-3-Clause
"""Every SFH family forms the mass it was asked for, from its SFR history and its age weights.

For each family in ``SFH_REGISTRY`` at its default shape, the trapezoid integral of the
SFR history from lookback time 0 to age(z) equals ``10**log_total_mass`` [Msun]. The
(metallicity, age) weights that the stellar component applies to the SSP grid sum to
the same mass on both age kernels (``'cic'`` and ``'dsps'``).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from tengri import DEFAULT, Fixed, SEDModel, Uniform
from tengri.components.stellar.sfh.registry import SFH_REGISTRY

pytestmark = pytest.mark.conservation

ZS = (0.0, 2.0)
LOG_MASSES = (8.0, 11.0)
KERNELS = ("cic", "dsps")
#: Relative closure bound. The mass correction and the published grid both run in float64,
#: so the closure is set by quadrature, not by a physics allowance.
RTOL = 1e-6

#: Families the grammar refuses alone, with the registry's own refusal message. Each
#: must still raise that message, so the exclusion cannot go stale. The current-episode
#: types splice over a smooth member and cannot be built alone (they need a list SFH
#: with a partner and a per-member mass, which this one-family sweep does not model).
REFUSED = {
    "bursty_continuity": "not yet validated",
    "gaussian_burst": "not yet validated",
    "prospector_beta": "not yet validated",
    "top_hat": "not yet validated",
    "burst": "additive",
    "field": "additive",
    "table": "runtime arrays",
    "recent": "needs a smooth member",
    "recent_ssfr": "needs a smooth member",
}


def _unique_families() -> list[str]:
    """One key per distinct registry spec, so aliases are swept once."""
    seen: dict[int, str] = {}
    for key, spec in SFH_REGISTRY.items():
        seen.setdefault(id(spec), key)
    return sorted(seen.values())


FAMILIES = [f for f in _unique_families() if f not in REFUSED]


@pytest.fixture(scope="module")
def built(synthetic_ssp_wide):
    """Return ``(model, mass_key)`` for a family, built once per (family, z, kernel)."""
    cache: dict[tuple[str, float, str], tuple[SEDModel, str]] = {}

    def _get(family: str, z: float, kernel: str):
        key = (family, z, kernel)
        if key not in cache:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = SEDModel.build(
                    ssp_data=synthetic_ssp_wide,
                    sfh={
                        "type": family,
                        "all_params": Fixed(DEFAULT),
                        "log_total_mass": Uniform(7.0, 12.0),
                        "age_kernel": kernel,
                    },
                    met={"type": "delta", "logzsol": Fixed(0.0), "all_params": Fixed(DEFAULT)},
                    dust_attenuation={"type": "none"},
                    dust_emission={"type": "none"},
                    neb={"type": "none"},
                    redshift=Fixed(z),
                )
            (mass_key,) = [k for k in model.spec.free_params if k.endswith("log_total_mass")]
            cache[key] = (model, mass_key)
        return cache[key]

    return _get


@pytest.mark.parametrize("log_mass", LOG_MASSES)
@pytest.mark.parametrize("z", ZS)
@pytest.mark.parametrize("family", FAMILIES)
def test_sfr_history_integrates_to_requested_mass(family, z, log_mass, built):
    """The trapezoid integral of SFR(t) over [0, age(z)] equals 10**log_total_mass."""
    model, mass_key = built(family, z, "cic")
    st = model.predict_state({mass_key: log_mass})
    lookback_yr = np.asarray(st.derived["sfh_grid_lbt_yr"])
    sfr = np.asarray(st.derived["sfr_history"])
    # The first cell back to lookback 0 is formed mass too (#3228).
    integral = float(np.trapezoid(sfr, lookback_yr) + sfr[0] * lookback_yr[0])
    assert integral == pytest.approx(10.0**log_mass, rel=RTOL)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("z", ZS)
@pytest.mark.parametrize("family", FAMILIES)
def test_age_weights_sum_to_requested_mass(family, z, kernel, built):
    """The stellar component's (metallicity, age) weights sum to 10**log_total_mass."""
    model, mass_key = built(family, z, kernel)
    log_mass = LOG_MASSES[0]
    st = model.predict_state({mass_key: log_mass})
    weights = np.asarray(st.derived["joint_weights"])
    formed = 10.0 ** float(st.derived["log_mstar_formed"])
    assert float(np.sum(weights)) * formed == pytest.approx(10.0**log_mass, rel=RTOL)


@pytest.mark.parametrize("family", sorted(REFUSED))
def test_refused_families_still_refuse(family, synthetic_ssp_wide, synthetic_tophat_obs):
    """Each excluded family still raises its registry refusal, so the exclusion is real."""
    with (
        pytest.raises((ValueError, TypeError), match=REFUSED[family]),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        SEDModel.build(
            ssp_data=synthetic_ssp_wide,
            observation=synthetic_tophat_obs,
            sfh={"type": family},
            neb={"type": "none"},
            redshift=Fixed(0.0),
        ).predict_photometry({})
