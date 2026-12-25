# SPDX-License-Identifier: BSD-3-Clause
"""The fit surfaces agree about what a fit is (#1289).

Surfaces that started a fit disagreed about the default (``SEDModel.fit`` and ``Galaxy.fit`` were
removed in #3547 D2; the table shows the history):

    ForwardModel.fit   'vi'                  <- canonical
    Fitter.run         'vi_nonlinear_fast'   <- the engine ForwardModel.fit calls
    SEDModel.fit       'vi'                  <- sugar over ForwardModel.fit
    fit_batch          'vi'
    Galaxy.fit         'map'                 <- and a different kwarg name

plus a sixth answer in ``defaults.toml`` (``method = "auto"``). The sharpest
edge was that ``ForwardModel.fit`` *delegates to* ``Fitter``:

    forward.fit(data, noise)                # ran "vi"
    Fitter(forward, data, noise).run()      # ran "vi_nonlinear_fast"

Same objects, same data, two backends, no warning. ``'vi'`` and
``'vi_nonlinear_fast'`` are the same geoVI algorithm — both pass
``sample_mode="nonlinear_resample"``, differing only in Python logging — so
aligning them preserves the posterior.

"""

from __future__ import annotations

import inspect
import warnings

import pytest

import tengri
from tengri import Fixed, ForwardModel
from tengri.inference._backend_registry import DEFAULT_METHOD, get_backend

pytestmark = pytest.mark.contract

#: Surfaces that must share the one default.
SHARED_DEFAULT = {
    "ForwardModel.fit": lambda: tengri.ForwardModel.fit,
    "Fitter.run": lambda: tengri.Fitter.run,
    "fit_batch": lambda: tengri.fit_batch,
}


@pytest.mark.parametrize("label", sorted(SHARED_DEFAULT))
def test_every_fit_surface_shares_one_default(label):
    fn = SHARED_DEFAULT[label]()
    param = inspect.signature(fn).parameters.get("method")
    assert param is not None, f"{label} has no 'method' argument"
    assert param.default == DEFAULT_METHOD, (
        f"{label} defaults to {param.default!r}, not DEFAULT_METHOD "
        f"({DEFAULT_METHOD!r}). Which doc a user follows must not determine "
        "their inference."
    )


def test_the_default_is_a_real_working_backend():
    """Guard the guard: a DEFAULT_METHOD naming a phantom would pass above."""
    entry = get_backend(DEFAULT_METHOD)
    assert entry.tier != "broken", f"DEFAULT_METHOD={DEFAULT_METHOD!r} is tier='broken' (#1287)"


def test_defaults_toml_advertises_only_real_methods():
    """The user-facing config file must not name backends that raise.

    It listed "vi_nifty_fast", "vi_nifty_fast_linear", "vi_native" and
    "vi_native_linear" — four of fifteen options, none registered.
    """
    import re
    from pathlib import Path

    import tengri.inference._backend_registry as reg

    toml = Path(tengri.__file__).parent / "defaults.toml"
    text = toml.read_text()
    # The method names the file advertises are its per-method tables and any quoted name.
    names = set(re.findall(r"^\[inference\.([a-z0-9_]+)\]", text, flags=re.M))
    names |= set(re.findall(r'"([a-z0-9_]+)"', text.split("[inference]")[1]))
    candidates = {n for n in names if n.startswith(("vi", "mcmc", "map", "laplace", "nss"))}
    assert candidates

    registered = set(reg._BACKENDS)
    phantom = sorted(candidates - registered)
    assert not phantom, (
        f"defaults.toml advertises inference methods that are not registered "
        f"and raise KeyError if set: {phantom}"
    )


def test_the_phantom_names_really_do_raise():
    """Guard the guard: proves the test above is checking something real."""
    for name in ("vi_native", "vi_nifty_fast", "vi_native_linear"):
        with pytest.raises((ValueError, KeyError)):
            get_backend(name)


def test_forward_fit_and_fitter_run_no_longer_diverge():
    """The specific pair that made the divergence dangerous."""
    fwd = inspect.signature(tengri.ForwardModel.fit).parameters["method"].default
    fit = inspect.signature(tengri.Fitter.run).parameters["method"].default
    assert fwd == fit, (
        f"ForwardModel.fit defaults to {fwd!r} but delegates to Fitter.run, "
        f"which defaults to {fit!r}. forward.fit(d, n) and "
        "Fitter(forward, d, n).run() would run different backends."
    )


def test_no_deprecation_warning_on_the_canonical_path():
    """Aligning the defaults must not make ordinary use noisy."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        inspect.signature(tengri.ForwardModel.fit)
        inspect.signature(tengri.Fitter.run)


def test_forward_fit_emits_no_deprecation_warning(ssp_data_wne, simple_observation):
    """ForwardModel.fit must not warn.

    Regression for #1322 Wave 3, kept on the canonical surface now that the SEDModel.fit sugar
    is removed (#3547 D2): a real fit emits NO tengri DeprecationWarning.
    """
    from tengri import DEFAULT

    sed = tengri.SEDModel.build(
        ssp_data=ssp_data_wne,
        observation=simple_observation,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
        redshift=Fixed(0.1),
    )
    # Generate a trivial mock for fitting
    # Pass only free parameters; mock() will handle Fixed values internally (#2296)
    params = {name: 0.5 for name in sed.spec.free_params}
    mock = sed.mock(params, snr=5.0, key=__import__("jax").random.PRNGKey(0))

    # Verify ForwardModel.build(sed=sed).fit(method="map") emits NO DeprecationWarning
    # (excluding unrelated JAX warnings)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = ForwardModel.build(sed=sed).fit(mock.flux_obs, mock.noise, method="map")

    # sed.fit is un-deprecated sugar, so it must emit NO tengri DeprecationWarning
    # — neither its own (removed) warning nor the internal Fitter(sed_model) one
    # (suppressed in fit_model). Any non-third-party DeprecationWarning is a
    # regression. We exclude only JAX's own version-deprecation chatter, matched by
    # its message (never by a tengri-specific substring, so re-introducing ANY
    # tengri deprecation text — e.g. the original "SEDModel.fit is deprecated" —
    # fails this guard rather than slipping past a tailored string match).
    tengri_deprecations = [
        w
        for w in caught
        if issubclass(w.category, DeprecationWarning) and "jax" not in str(w.message).lower()
    ]
    assert not tengri_deprecations, (
        "SEDModel.fit (un-deprecated sugar) must emit no tengri DeprecationWarning; "
        f"got: {[str(w.message) for w in tengri_deprecations]}"
    )

    # Sanity check: the fit did run and returned a Posterior
    from tengri.inference.posterior import Posterior

    assert isinstance(result, Posterior)
