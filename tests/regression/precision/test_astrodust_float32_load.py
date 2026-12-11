# SPDX-License-Identifier: BSD-3-Clause
"""Astrodust templates must not be flushed by float32 loading (#3773).

The shipped grid is stored as float32 with values 1e-45..1.4e-31 erg/s/Hz/H.
Loading it as float32 under x64 flushed the sub-1.2e-38 tail to zero in the
wavelength resample and the lgU interpolation. The L_ir-normalized SED must
match the same math run on float64 copies of the file arrays.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.dust import astrodust_hd23 as hd23
from tengri.components.dust.emission.templates import astrodust as ad

pytestmark = pytest.mark.regression_bug

_WAVE_AA = np.geomspace(1.0e3, 3.0e8, 1500)
_FIELDS = [
    "L_nu_total",
    "L_nu_astrodust",
    "L_nu_pah",
    "L_nu_spdust_Ad_CNM",
    "L_nu_spdust_Ad_WNM",
    "L_nu_spdust_PAH_CNM",
    "L_nu_spdust_PAH_WNM",
]
_CASES = [(c, s) for c in ("total", "pah") for s in (False, True)]


def _sed(monkeypatch, tpl, component, spinning, lgU):
    monkeypatch.setattr(ad, "_cached_astrodust_grid", lambda path: tpl)
    comp = ad.AstrodustIRSEDComponent(
        ad.AstrodustIRConfig(component=component, spinning_dust=spinning)
    )
    wave = jnp.asarray(_WAVE_AA)
    data = comp.load(wave)
    _, aux = comp.predict(
        {"lgU": jnp.asarray(lgU)}, jnp.zeros_like(wave), wave, L_ir=1.0, templates=data
    )
    return np.asarray(aux["sed_dust_ir"], dtype=np.float64)


def _float64_reference():
    h5py = pytest.importorskip("h5py")
    path = hd23._resolve_astrodust_path(None)
    if not path.is_file():
        pytest.skip(f"Astrodust grid not found at {path}")
    with h5py.File(path, "r") as f:
        ns = {k: jnp.asarray(np.asarray(f[k][...], dtype=np.float64)) for k in _FIELDS}
        ns["wavelength_um"] = jnp.asarray(np.asarray(f["wavelength_um"][:], dtype=np.float64))
        ns["lgU"] = jnp.asarray(np.asarray(f["lgU"][:], dtype=np.float64))
    return SimpleNamespace(**ns)


@pytest.mark.parametrize("lgU", [-3.0, 0.0, 1.0])
@pytest.mark.parametrize(("component", "spinning"), _CASES)
def test_x64_matches_float64_file_arrays(monkeypatch, component, spinning, lgU):
    ref_tpl = _float64_reference()
    ref = _sed(monkeypatch, ref_tpl, component, spinning, lgU)
    got = _sed(monkeypatch, hd23.load_astrodust_hd23_or_raise(None), component, spinning, lgU)
    assert np.all(got[ref > 0.0] > 0.0), "in-support zeros"
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize(("component", "spinning"), _CASES)
def test_float32_finite_and_close_to_x64_at_default(monkeypatch, component, spinning):
    ref_tpl = _float64_reference()
    ref = _sed(monkeypatch, ref_tpl, component, spinning, 1.0)
    with jax.enable_x64(False):
        got = _sed(monkeypatch, hd23.load_astrodust_hd23_or_raise(None), component, spinning, 1.0)
    assert np.all(np.isfinite(got))
    assert np.any(got != 0.0), "identically zero SED"
    assert np.all(got[ref > 0.0] > 0.0), "in-support zeros"
    np.testing.assert_allclose(got, ref, rtol=1e-3, atol=0.0)


def _predict(wave, lgU):
    comp = ad.AstrodustIRSEDComponent(ad.AstrodustIRConfig(spinning_dust=True))
    return comp.predict({"lgU": lgU}, jnp.zeros_like(wave), wave, L_ir=1.0)[0]


@pytest.mark.parametrize("x64", [True, False])
def test_lazy_load_inside_jit_matches_eager(x64):
    with jax.enable_x64(x64):
        wave = jnp.asarray(_WAVE_AA)
        lgU = jnp.asarray(1.0)
        eager = _predict(wave, lgU)
        jitted = jax.jit(_predict)(wave, lgU)
        assert jitted.dtype == eager.dtype == jnp.result_type(float)
        np.testing.assert_allclose(np.asarray(jitted), np.asarray(eager), rtol=1e-5, atol=0.0)
