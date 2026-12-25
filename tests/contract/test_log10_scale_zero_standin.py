# SPDX-License-Identifier: BSD-3-Clause
"""Every ``apply_log10_scale`` call keeps an all-zero array finite in float32.

An all-zero array is scaled as ``0 * 10**(log10_scale + log10(zero_peak))``. In float32 that
power overflows past 38.5 dex and the product is NaN, so each call site's ``zero_peak`` must
keep the sum below 37 at the bright ends of the priors. The models come from the public
``list_*`` menus, so a new model is covered without editing this file.

Only the stand-in bound for finite scales is checked. A non-finite ``log10_scale`` (+inf or
NaN) is skipped, not reported: see issues #4449 (NaN in the float32 AGN broad-line region)
and #4477 (+inf in the dust-emission linearity probe).

Slow: every model is compiled on the exact and ``WavePrecomp`` routes at two redshifts.
"""

import functools
import importlib
import importlib.util
import pkgutil
import re
import sys
import traceback
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, WavePrecomp, load_ssp
from tengri.components.stellar.sfh.registry import LOG_TOTAL_MASS_PRIOR_RANGE
from tengri.config.exceptions import TengriIOError
from tengri.parameters.parameters import Parameters
from tengri.utils import scale
from tests._data_skip import PAHSPEC_EMISSION_TYPES, has_pahspec

pytestmark = [pytest.mark.contract, pytest.mark.slow]

LIMIT_DEX = 37.0
REDSHIFTS = (0.01, 10.0)
BRIGHT = re.compile(r"lbol|lum_ratio|log_mbh|log_mdot|log_ledd|l5100|log_L|log_lx")
SSP_NAME = "fsps_prsc_miles_chabrier"


def _menu_module():
    path = Path(__file__).with_name("test_every_menu_entry_is_selectable.py")
    spec = importlib.util.spec_from_file_location("_menu_sweep", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cases():
    menus = ("dust model", "dust emission", "nebular backend", "shock model")
    cases = [c for c in MENU.CASES if c[0] in menus or c[0].startswith("agn")]
    for row in tengri.list_agn_models():
        name = row["name"] if isinstance(row, dict) else str(row)
        cases.append(("agn model", name, {"agn": {"type": name, "all_params": Fixed(DEFAULT)}}))
    return cases


MENU = _menu_module()
CASES = _cases()


@functools.cache
def _bright_values():
    """Upper prior bound of every declared luminosity, mass or accretion parameter."""
    values = {}
    for info in pkgutil.walk_packages(tengri.__path__, "tengri."):
        try:
            module = importlib.import_module(info.name)
        except ImportError:
            continue
        for declaration in getattr(module, "PARAMS", ()):
            upper = getattr(getattr(declaration, "prior", None), "hi", None)
            if upper is not None and BRIGHT.search(declaration.name):
                values[declaration.name] = float(upper)
    return values


@pytest.fixture
def calls(monkeypatch):
    """Record ``(site, log10_scale + log10(zero_peak))`` for every call, at the bright ends."""
    bright = _bright_values()  # imports every submodule, so every binding is patched below
    seen = []
    original = scale.apply_log10_scale

    def recording(arr, log10_scale, *, zero_peak=scale.ZERO_PEAK_LUMINOSITY, unit_log2=0):
        frame = traceback.extract_stack(limit=2)[0]
        site = f"{frame.filename.split('tengri/')[-1]}:{frame.lineno}"

        def record(value):
            finite = np.asarray(value, dtype=float)
            # -inf is a scale of exactly zero. +inf and NaN are not checked here (#4449, #4477).
            finite = finite[np.isfinite(finite)]
            if finite.size:
                # The factor of a float32 fit's flux unit multiplies the same power.
                net = float(finite.max()) + float(np.log10(zero_peak))
                seen.append((site, net + unit_log2 * float(np.log10(2.0))))

        jax.debug.callback(record, jnp.asarray(log10_scale))
        return original(arr, log10_scale, zero_peak=zero_peak, unit_log2=unit_log2)

    for module in list(sys.modules.values()):
        is_tengri = getattr(module, "__name__", "").startswith("tengri")
        if is_tengri and getattr(module, "apply_log10_scale", None) is original:
            monkeypatch.setattr(module, "apply_log10_scale", recording)

    init = Parameters.__init__

    def bright_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        for name, distribution in list(self._distributions.items()):
            if type(distribution).__name__ != "Fixed":
                continue
            if "log_total_mass" in name:
                self._distributions[name] = Fixed(LOG_TOTAL_MASS_PRIOR_RANGE[1])
            elif name in bright:
                self._distributions[name] = Fixed(bright[name])

    monkeypatch.setattr(Parameters, "__init__", bright_init)
    jax.clear_caches()  # a kernel traced before the patch would record nothing
    yield seen
    jax.clear_caches()


@pytest.mark.parametrize(
    ("menu", "entry", "kwargs"), CASES, ids=[f"{m.replace(' ', '-')}:{n}" for m, n, _ in CASES]
)
def test_every_call_has_a_safe_stand_in(menu, entry, kwargs, calls):
    if not (Path(__file__).resolve().parents[2] / "data" / f"{SSP_NAME}.h5").is_file():
        pytest.skip("bare-stellar SSP grid not available")
    # PAHspec is read at the first prediction, past the guard around the build below.
    if entry in PAHSPEC_EMISSION_TYPES and not has_pahspec():
        pytest.skip(f"{menu} {entry} needs the PAHspec grid, which is not installed")
    if menu.startswith("agn.") and menu != "agn.disc":
        disc = {"type": "multicolor", "all_params": Fixed(DEFAULT)}
        kwargs = {"agn": {**kwargs["agn"], "disc": disc}}
    kwargs = {"sfh": {"type": "delayed", "all_params": Fixed(DEFAULT)}, **kwargs}
    with jax.enable_x64(False):
        ssp = load_ssp(SSP_NAME)
        observation = Observation(
            photometry=Photometry.from_names(["galex_fuv", "sdss_r", "wise_w4"])
        )
        for redshift in REDSHIFTS:
            for approx in (None, WavePrecomp()):
                try:
                    model = SEDModel.build(
                        ssp_data=ssp,
                        observation=observation,
                        redshift=Fixed(redshift),
                        approx=approx,
                        **kwargs,
                    )
                except (TengriIOError, FileNotFoundError) as exc:
                    pytest.skip(f"{menu} {entry} needs a grid that is not installed: {exc}")
                except ValueError as exc:
                    if approx is None:
                        refusals = MENU.ALLOWED_REFUSALS + MENU.MISSING_DATA_MARKERS[:1]
                        assert any(reason in str(exc) for reason in refusals), str(exc)
                        pytest.skip(f"{menu} {entry} does not build: {exc}")
                    assert "no WavePrecomp" in str(exc), str(exc)
                    continue
                model.predict_photometry({})  # float32 SED unit where the chain carries it
                model.predict_state({})  # the same chain without the unit
                jax.effects_barrier()
    assert calls, "no apply_log10_scale call was recorded"
    unsafe = sorted({(site, round(net, 2)) for site, net in calls if not net < LIMIT_DEX})
    assert not unsafe, f"log10_scale + log10(zero_peak) reaches {LIMIT_DEX} dex: {unsafe}"
