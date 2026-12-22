# SPDX-License-Identifier: BSD-3-Clause
"""Every public prediction surface is unit invariant (#1388).

Forcing the float32 SED unit in float64 must change no published number: scaling by ``2**100``
is exact, so every public ``predict_*`` output and every ``Posterior`` method that returns
SED-derived values must equal the unit-0 output at ``rtol = 1e-12``. The surfaces are enumerated
programmatically; a new public ``predict_*`` function or ``Posterior`` method that is in neither
the call table nor the skip table fails the census, so adding one forces a decision.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tengri
from tengri import Observation, Photometry, SEDModel, recipes
from tengri.inference.posterior import Posterior
from tengri.observation import LineRatioData
from tengri.observation.spectral_indices import STANDARD_INDICES
from tengri.utils.scale import SED_UNIT_LOG10_F32, force_sed_unit_log10

pytestmark = [pytest.mark.regression_bug, pytest.mark.slow]

BANDS = ["sdss_g", "sdss_r", "sdss_i", "wise_w1", "wise_w2"]
BARE_SSP = "fsps_prsc_miles_chabrier"
RTOL = 1e-12
_MODELS: dict = {}


def _entry(recipe):
    """One built model and one parameter draw per recipe, shared by the tests of this module."""
    if recipe not in _MODELS:
        model = SEDModel.build(
            ssp_data=tengri.load_ssp(BARE_SSP),
            observation=Observation(photometry=Photometry.from_names(BANDS)),
            **getattr(recipes, recipe)(),
        )
        sample = dict(model.spec.sample(jax.random.PRNGKey(0)))
        params = {
            k: jnp.asarray(float(v)) for k, v in sample.items() if k in model.spec.free_params
        }
        _MODELS[recipe] = {"model": model, "params": params}
    return _MODELS[recipe]


def _as_float_array(value):
    """A float64 numpy view of a numeric leaf, or None for a non-array leaf (str, BandSpec,
    None, ...)."""
    if isinstance(value, (np.ndarray, jax.Array)) or np.isscalar(value):
        try:
            return np.asarray(value, dtype=float)
        except (TypeError, ValueError):
            return None
    return None


def _normalize(node):
    """Mappings (dict, PosteriorProperties) to plain dicts so tree_leaves flattens them."""
    if isinstance(node, Mapping):
        return {key: _normalize(value) for key, value in node.items()}
    return node


def _is_rounding_residual(values):
    """Where ``values`` are what a cancellation of order-one numbers leaves: whole multiples of
    ``2**-53`` no larger than 1e-14. A physical flux of 1e-28 is not one, so it stays compared."""
    units = values * 2.0**53
    return (np.abs(values) <= 1e-14) & (units == np.round(units))


def _compare_outputs(plain, forced, label: str):
    """Two outputs are the same physical values: same tree structure, every numeric leaf
    allclose at ``rtol = 1e-12`` (see ``atol`` below; NaN in plain must be NaN in forced at the
    same places), non-array leaves equal."""
    plain_n, forced_n = _normalize(plain), _normalize(forced)
    if jax.tree_util.tree_structure(plain_n) != jax.tree_util.tree_structure(forced_n):
        raise AssertionError(
            f"{label}: output structure differs\n"
            f"plain: {jax.tree_util.tree_structure(plain_n)!r}\n"
            f"forced: {jax.tree_util.tree_structure(forced_n)!r}"
        )
    for i, (p, f) in enumerate(
        zip(jax.tree_util.tree_leaves(plain_n), jax.tree_util.tree_leaves(forced_n))
    ):
        pa, fa = _as_float_array(p), _as_float_array(f)
        if pa is None or fa is None:
            if p != f:
                raise AssertionError(f"{label}: leaf {i}: {p!r} != {f!r}")
            continue
        finite = np.abs(pa[np.isfinite(pa)])
        floor = 1e-20 * float(finite.max()) if finite.size else 0.0
        # A rounding residual (a log ratio that cancels to -6.7e-16 in one run and 0.0 in the
        # other) must not fail. A scale leak never produces an exact zero from a nonzero value,
        # so where either run is exactly 0 the other may be a residual up to 1e-14.
        zero = (pa == 0.0) | (fa == 0.0)
        if zero.any():
            assert np.all(np.abs(pa[zero] - fa[zero]) <= 1e-14), f"{label}: leaf {i}: {fa[zero]}"
        # The same residual can also be nonzero in both runs (-2.2e-16 against -6.7e-16).
        compared = ~(zero | (_is_rounding_residual(pa) & _is_rounding_residual(fa)))
        if compared.any():
            np.testing.assert_allclose(
                fa[compared],
                pa[compared],
                rtol=RTOL,
                atol=floor,
                equal_nan=bool(np.isnan(pa).any()),
                err_msg=f"{label}: leaf {i}",
            )


_LINE_RATIO_DATA = LineRatioData.from_dict(
    {("Halpha", "Hbeta"): (4.2, 0.3), ("NII_6584", "Halpha"): (0.35, 0.05)}
)
_INDEX_DEFS = [STANDARD_INDICES["D4000"]]


def _plain(name):
    """A call table entry for a method that takes only the parameters."""
    return lambda model, params: getattr(model, name)(params)


#: name -> callable(model, params) -> output. One entry per public ``predict_*`` function;
#: functions that need extra inputs (line ratios, index definitions, a stacked batch) close over
#: them here.
CALLS = {
    name: _plain(name)
    for name in (
        "predict_derived",
        "predict_emission_lines",
        "predict_hbeta",
        "predict_ionizing_quantities",
        "predict_line_fluxes",
        "predict_luminosity",
        "predict_magnitudes",
        "predict_obs_sed",
        "predict_observables",
        "predict_observables_jit",
        "predict_photometry",
        "predict_photometry_components",
        "predict_properties",
        "predict_radio_quantities",
        "predict_rest_sed",
        "predict_sed_quantities",
        "predict_sed_quantities_components",
        "predict_sfh",
        "predict_sfh_quantities",
        "predict_sfh_quantities_components",
        "predict_spectrum",
        "predict_spectrum_components",
        "predict_xray_quantities",
        "predict_state",
    )
}
CALLS["predict_line_ratios"] = lambda model, params: model.predict_line_ratios(
    params, _LINE_RATIO_DATA
)
CALLS["predict_spectral_indices"] = lambda model, params: model.predict_spectral_indices(
    params, _INDEX_DEFS
)
CALLS["predict_photometry_batch"] = lambda model, params: model.predict_photometry_batch(
    _batch_params(params)
)
CALLS["predict_spectrum_batch"] = lambda model, params: model.predict_spectrum_batch(
    _batch_params(params)
)

#: predict_* names with no CALLS entry (none today). A per-recipe failure (missing line catalog,
#: missing grid data) skips at call time instead.
SKIPPED: dict[str, str] = {}

PUBLIC_PREDICT = [
    n for n, _ in inspect.getmembers(SEDModel, inspect.isfunction) if n.startswith("predict_")
]
assert set(PUBLIC_PREDICT) == set(CALLS) | set(SKIPPED), (
    "a new public predict_* function must be added to CALLS or SKIPPED"
)


def _batch_params(params):
    """Two identical parameter sets stacked along axis 0 (a batch of 2)."""
    return jax.tree_util.tree_map(
        lambda a, b: jnp.stack([jnp.asarray(a), jnp.asarray(b)]), params, params
    )


_RECIPES = ("star_forming_photometry", "dust_demo", "quiescent_z0")


def test_compare_outputs_accepts_rounding_residuals_and_catches_a_unit_leak():
    """Residuals of a cancellation pass; a small flux off by the unit, or by 1e-9, fails."""
    _compare_outputs({"r": -(2.0**-52)}, {"r": -3 * 2.0**-52}, "residual")
    flux = np.array([3.1e-28, 4.7e-29])
    for wrong in (flux * 2.0**-100, flux * 2.0**100, flux * (1.0 + 1e-9)):
        with pytest.raises(AssertionError):
            _compare_outputs({"f": flux}, {"f": wrong}, "leak")
    with pytest.raises(AssertionError):
        _compare_outputs({"r": -(2.0**-52)}, {"r": -(2.0**-152)}, "leaked residual")


@pytest.mark.parametrize("function_name", sorted(CALLS))
@pytest.mark.parametrize("recipe", _RECIPES)
def test_every_public_predict_function_is_unit_invariant(function_name, recipe):
    """Every public ``predict_*`` output is invariant under the forced unit.

    Fails if one run raises and the other does not (a fail-open on one precision), or if the
    outputs differ beyond ``rtol = 1e-12``. Both runs raising the same exception type is a
    skip (for example a line catalog the recipe lacks), never a silent pass.
    """
    entry = _entry(recipe)
    model, params = entry["model"], entry["params"]
    call = CALLS[function_name]
    err_plain = err_forced = None
    try:
        out_plain = call(model, params)
    except Exception as exc:  # recorded, not re-raised yet
        err_plain = exc
    jax.clear_caches()
    try:
        with force_sed_unit_log10(SED_UNIT_LOG10_F32):
            out_forced = call(model, params)
    except Exception as exc:
        err_forced = exc
    if err_plain is not None or err_forced is not None:
        if (
            err_plain is not None
            and err_forced is not None
            and type(err_plain) is type(err_forced)
        ):
            pytest.skip(f"{function_name} on {recipe}: {err_plain}")
        raise AssertionError(
            f"{function_name} on {recipe}: raises in only one run: "
            f"plain={err_plain!r} forced={err_forced!r}"
        )
    _compare_outputs(out_plain, out_forced, f"{function_name}[{recipe}]")


POSTERIOR_CALLS = ("agn_fraction", "derived", "observables", "properties", "sed_components")
POSTERIOR_SKIPPED = {
    "autocorrelation": "chain statistics, not an SED value",
    "autocorrelation_time": "chain statistics, not an SED value",
    "balmer_av": "needs emission-line fluxes, which a photometry-only model has none of",
    "balmer_decrement": "needs emission-line fluxes",
    "bpt_class": "needs emission-line fluxes",
    "bpt_nii": "needs emission-line fluxes",
    "check_convergence": "chain statistics",
    "diagnostics_summary": "chain statistics report",
    "effective_sample_size": "chain statistics",
    "equivalent_widths": "needs emission-line fluxes",
    "fixed_values": "parameter bookkeeping",
    "free_names": "parameter bookkeeping",
    "information": "needs a fit context the test posterior does not carry",
    "line_fluxes": "needs emission-line fluxes",
    "load": "I/O classmethod",
    "plot_corner": "plotting",
    "plot_sed": "plotting",
    "plot_sfh": "plotting",
    "pointwise_log_likelihood": "needs the fitter",
    "posterior_predictive": "needs observed flux and noise arrays",
    "refine": "needs a Fitter",
    "resample": "needs a PRNGKey",
    "rhat": "chain statistics",
    "runtime_values": "parameter bookkeeping",
    "save": "I/O",
    "spectra": "a photometry-only model has no spectroscopy",
    "stats": "chain statistics",
    "summary": "prints a report",
    "summary_str": "a string report",
    "summary_table": "a string report",
    "to_arviz": "I/O conversion",
    "to_param_spec": "parameter spec, not an SED value",
    "validate": "needs a Fitter and data",
}


def _public_posterior_names():
    names = []
    for name in dir(Posterior):
        if name.startswith("_"):
            continue
        attr = getattr(Posterior, name, None)
        if callable(attr) or isinstance(attr, (property, functools.cached_property)):
            names.append(name)
    return sorted(names)


def _call_posterior(post, name):
    attr = getattr(Posterior, name)
    if isinstance(attr, (property, functools.cached_property)):
        return attr.__get__(post, Posterior)
    return attr(post)


def _posterior(model):
    free = tuple(model.spec.free_params)
    draws = [model.spec.sample(k) for k in jax.random.split(jax.random.PRNGKey(11), 3)]
    samples = {k: jnp.stack([jnp.asarray(d[k]) for d in draws]) for k in free}
    return Posterior(
        samples=samples,
        params={k: samples[k][0] for k in free},
        method="mcmc_nuts",
        wall_time_s=1.0,
        diagnostics={},
        _model=model,
    )


def test_every_public_posterior_method_is_classified():
    """A new public Posterior method must be added to POSTERIOR_CALLS or POSTERIOR_SKIPPED."""
    public = set(_public_posterior_names())
    assert public == set(POSTERIOR_CALLS) | set(POSTERIOR_SKIPPED), (
        f"unclassified: {public ^ (set(POSTERIOR_CALLS) | set(POSTERIOR_SKIPPED))}"
    )


@pytest.mark.parametrize("name", POSTERIOR_CALLS)
def test_posterior_methods_are_unit_invariant(name):
    """Posterior SED-derived values equal the unit-0 values under the forced unit.

    A fresh posterior is built for each run because ``properties`` and ``derived`` cache per
    instance. ``properties`` is a mapping, compared name by name.
    """
    model = _entry("star_forming_photometry")["model"]
    plain = _call_posterior(_posterior(model), name)
    jax.clear_caches()
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        forced = _call_posterior(_posterior(model), name)
    _compare_outputs(_to_tree(plain), _to_tree(forced), f"posterior.{name}")


def _to_tree(value):
    """A PosteriorProperties (a mapping that is not a dict) as a plain dict of arrays.

    A property the model does not define raises ``ConfigError``; that is part of the value (the
    same name must raise in both runs), so it is recorded as the string of its type.
    """
    from tengri.config.exceptions import ConfigError

    if isinstance(value, Mapping) or hasattr(value, "keys"):
        out = {}
        for key in list(value.keys()):
            try:
                out[key] = value[key]
            except ConfigError:
                out[key] = "ConfigError"
        return out
    return value
