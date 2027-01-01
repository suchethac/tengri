# SPDX-License-Identifier: BSD-3-Clause
"""Parity: tengri's grain-model laws equal ``dust_extinction``'s own evaluation.

Every registered grain-model law is a precomputed copy of a
``dust_extinction.grain_models`` table, interpolated with ``jnp.interp``. This
cross-validation evaluates each law at the upstream model's native wavelength
nodes — where tengri's linear interpolation reproduces the table exactly — and
compares against ``dust_extinction``'s own interpolator over the full tabulated
wavelength range, so a wrong submodel, a dropped node, a wavenumber/wavelength
conversion slip, or a normalization change fails here rather than in a fit.

Tolerance: ``rtol = 1e-6``, the ``data_tolerance`` dust-extinction 1.7 declares
for these grain tables (each class sets ``self.data_tolerance = 1e-6``). The
reference is brought to tengri's k(5500 Å) = 1 convention by dividing by the
same linear-in-wavelength interpolation at 5500 Å the tengri precompute uses;
dust_extinction's own nearest-node V-band normalization differs by up to
~4e-5 (linear-in-x versus linear-in-wavelength interpolation at 5500 Å), so
comparing the two packages' native normalizations cannot reach 1e-6.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tengri.components.dust.attenuation import resolve_dust_law
from tengri.utils.physics_constants import V_BAND_ANGSTROM
from tests._dust_laws import requires_dust_extinction

pytestmark = pytest.mark.crossval

#: Registered law name -> (upstream class, upstream submodel). Must cover every
#: law in ``tests._dust_laws.GRAIN_MODEL_LAWS`` (checked below).
PARITY_CASES: dict[str, tuple[str, str]] = {
    "dbp90_mwrv31": ("DBP90", "MWRV31"),
    "wd01_smcbar": ("WD01", "SMCBar"),
    "wd01_mwrv31": ("WD01", "MWRV31"),
    "wd01_mwrv40": ("WD01", "MWRV40"),
    "wd01_mwrv55": ("WD01", "MWRV55"),
    "wd01_lmcavg": ("WD01", "LMCAvg"),
    "wd01_lmc2": ("WD01", "LMC2"),
    "d03_mwrv31": ("D03", "MWRV31"),
    "d03_mwrv40": ("D03", "MWRV40"),
    "d03_mwrv55": ("D03", "MWRV55"),
    "zda04_bare_gr_s": ("ZDA04", "BARE-GR-S"),
    "c11_mwrv31": ("C11", "MWRV31"),
    "j13_mwrv31": ("J13", "MWRV31"),
    "hd23_mwrv31": ("HD23", "MWRV31"),
    "y24_mwrv31": ("Y24", "MWRV31"),
}

#: Tolerance of the parity, from dust-extinction's own declared accuracy.
RTOL = 1e-6


def _reference_curve(model) -> tuple[np.ndarray, np.ndarray]:
    """``dust_extinction``'s own curve at its native nodes, k(5500 Å) = 1.

    Returns
    -------
    wave_aa : ndarray, shape (n,)
        Native node wavelengths [Å], ascending.
    k_ref : ndarray, shape (n,)
        The model's own evaluation at those nodes, divided by the same
        linear-in-wavelength interpolation at 5500 Å the tengri precompute
        normalizes by.
    """
    import astropy.units as u

    x_nodes = np.asarray(model.data_x, dtype=np.float64)
    # The model's own interpolator, evaluated at its own table nodes.
    axav_nodes = np.asarray(model(x_nodes[x_nodes > 0] / u.micron), dtype=np.float64)
    x_nodes = x_nodes[x_nodes > 0]

    wave_aa = 1e4 / x_nodes
    order = np.argsort(wave_aa)
    wave_aa, axav_nodes = wave_aa[order], axav_nodes[order]

    k_at_v = np.interp(V_BAND_ANGSTROM, wave_aa, axav_nodes)
    return wave_aa, axav_nodes / k_at_v


@requires_dust_extinction
@pytest.mark.parametrize("law_name", sorted(PARITY_CASES))
def test_grain_law_matches_dust_extinction_at_native_nodes(law_name: str):
    """tengri's curve equals dust_extinction's evaluation to rtol 1e-6."""
    import dust_extinction.grain_models as grain_models

    cls_name, submodel = PARITY_CASES[law_name]
    model = getattr(grain_models, cls_name)(submodel)
    wave_aa, k_ref = _reference_curve(model)

    # The tabulated range must sit inside the model's declared valid range, so
    # the parity below spans that range rather than a subset of it.
    x_min, x_max = model.x_range
    assert wave_aa.min() >= 1e4 / x_max - 1e-6 * (1e4 / x_max)
    assert wave_aa.max() <= 1e4 / x_min + 1e-6 * (1e4 / x_min)

    k_tengri = np.asarray(resolve_dust_law(law_name)(jnp.asarray(wave_aa)))
    assert_allclose(
        k_tengri,
        k_ref,
        rtol=RTOL,
        err_msg=(
            f"{law_name} disagrees with dust_extinction.{cls_name}({submodel!r}) "
            f"at its native nodes (rtol {RTOL})"
        ),
    )


def test_parity_covers_every_registered_grain_law():
    """A grain law registered without a parity case would escape this file."""
    from tests._dust_laws import GRAIN_MODEL_LAWS

    missing = sorted(set(GRAIN_MODEL_LAWS) - set(PARITY_CASES))
    unknown = sorted(set(PARITY_CASES) - set(GRAIN_MODEL_LAWS))
    assert not missing, f"grain laws without a parity case: {missing}"
    assert not unknown, f"parity cases that are not registered grain laws: {unknown}"
