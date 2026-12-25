# SPDX-License-Identifier: BSD-3-Clause
"""Contract test for the ``Fitter(..., extra_log_prior=...)`` hook.

Surface protected: ``Fitter.__init__``'s ``extra_log_prior`` parameter and
its wiring into BOTH ``tengri.inference.loss_functions.build_logprior_fn``
(physical-space prior, used by nested sampling / evidence) AND
``build_loss_fn`` (the standardized-space objective that MAP, VI, and MCMC
all minimize via ``InferenceContext.neg_log_posterior_fn`` /
``Fitter._get_or_build_loss_fn``) -- the task-7/D7 fix: the informative AGN
priors in ``tengri.agn.priors`` were "unreachable from the public API," and
review round 1 (RULING R10) found that wiring the hook into only
``build_logprior_fn`` left it a silent no-op on every primary inference
backend. The physics-correctness of any specific prior (e.g.
``prior_energy_balance``) is covered in
``tests/crossval/test_agn_priors_vs_agnfitter.py`` and
``tests/contract/test_agn_priors.py``; this file only checks that a supplied
``extra_log_prior`` callable is actually invoked, on every objective, with
the documented ``(params, state)`` signature, and its return value folded in
by exact addition/subtraction -- not silently dropped, and (round 1) not
silently swapped between two Fitters sharing one Model object (the engine
cache is keyed on the Model, and ``extra_log_prior`` was not originally part
of ``Fitter._engine_cache_key()``).

Uses the session-scoped ``synthetic_ssp`` fixture (no ``data/ssp_*.h5``
needed, #613) so this runs in the default fast tier.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, ForwardModel, Observation, Photometry, SEDModel, Uniform
from tengri.inference.context import InferenceContext
from tengri.inference.fitter import Fitter
from tengri.inference.loss_functions import (
    _unstandardize_parameters,
    build_logprior_fn,
    build_loss_fn,
)
from tengri.observation.photometry import FilterCurve
from tengri.utils.scale import SED_UNIT_LOG10_F32, force_sed_unit_log10

pytestmark = pytest.mark.contract
_FNU = 7e-27  # erg/s/cm^2/Hz, the scale of the model


def _tophat(center, frac=0.16, n=40):
    wave = jnp.linspace(center * (1.0 - frac), center * (1.0 + frac), n)
    trans = jnp.sin(jnp.linspace(0.0, jnp.pi, n)) * 0.6
    return FilterCurve(wave=wave, trans=trans, name=f"b{int(center)}")


# Centers sit inside the toy SSP axis at z=0.5 (observed [4500, 15000] A), so no band
# trips the #2620 coverage refusal; the bluest band reaches 5040 A at its short edge.
_PHOT = Photometry(filters=tuple(_tophat(c) for c in (6000.0, 7000.0, 8000.0)))


def _build_model(ssp):
    obs = Observation(photometry=_PHOT)
    return SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8, 12)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
        redshift=Fixed(0.5),
    ), obs


def _extra_term(params, state):
    """A deliberately simple, non-physical extra term.

    Uses BOTH ``params`` (a free parameter) and ``state`` (a core
    ``ForwardState`` field guaranteed present regardless of which components
    are configured) so the test exercises the full documented contract
    without depending on any specific component's ``state.derived`` keys.
    """
    log_total_mass = params["sfh_dpl_log_total_mass"]
    return -0.5 * (log_total_mass - 10.0) ** 2 - 1e-6 * jnp.sum(state.sed_intrinsic**2)


@pytest.fixture(scope="module")
def _fitters(synthetic_ssp):
    model_a, _obs = _build_model(synthetic_ssp)
    model_b, _ = _build_model(synthetic_ssp)
    data = jnp.ones(len(_PHOT.filters)) * _FNU
    noise = 0.1 * jnp.ones_like(data) * _FNU
    plain = Fitter(model_a, data, noise, data_type="photometry")
    hooked = Fitter(model_b, data, noise, data_type="photometry", extra_log_prior=_extra_term)
    return plain, hooked


def test_extra_log_prior_changes_logprior_by_exactly_the_extra_term(_fitters):
    plain, hooked = _fitters
    free_name = next(iter(plain._free_names))
    assert free_name == "sfh_dpl_log_total_mass"
    free_params = {free_name: 9.3}

    lp_plain = float(build_logprior_fn(plain)(free_params))
    lp_hooked = float(build_logprior_fn(hooked)(free_params))

    # Independently reconstruct what the extra term SHOULD be: predict_state
    # handles merging fixed values internally (#2296), so we pass only
    # free_params to it. Then construct the full dict for _extra_term.
    state = hooked.model.predict_state(free_params)
    params = dict(free_params)
    for name, val in hooked._fixed_values.items():
        params[name] = val
    params = hooked.spec.resolve_mirrors(params)
    expected_extra = float(_extra_term(params, state))

    assert (lp_hooked - lp_plain) == pytest.approx(expected_extra, rel=1e-9, abs=1e-9)
    # And the extra term must be genuinely nonzero for this input, otherwise
    # the assertion above would pass vacuously even if the hook were ignored.
    assert abs(expected_extra) > 1e-6


def test_extra_log_prior_none_is_bit_identical_to_no_hook(synthetic_ssp):
    """Default ``extra_log_prior=None`` must not perturb the existing log-prior."""
    model_a, _obs = _build_model(synthetic_ssp)
    model_b, _ = _build_model(synthetic_ssp)
    data = jnp.ones(len(_PHOT.filters)) * _FNU
    noise = 0.1 * jnp.ones_like(data) * _FNU
    plain = Fitter(model_a, data, noise, data_type="photometry")
    explicit_none = Fitter(model_b, data, noise, data_type="photometry", extra_log_prior=None)
    free_params = {"sfh_dpl_log_total_mass": 9.3}
    lp_plain = float(build_logprior_fn(plain)(free_params))
    lp_explicit_none = float(build_logprior_fn(explicit_none)(free_params))
    assert lp_plain == lp_explicit_none


def test_hooked_logprior_fn_is_jit_compiled(_fitters):
    _, hooked = _fitters
    logprior_fn = build_logprior_fn(hooked)
    free_params = {"sfh_dpl_log_total_mass": 9.3}
    eager = float(logprior_fn(free_params))
    jitted = float(jax.jit(logprior_fn)(free_params))
    assert jitted == pytest.approx(eager, rel=1e-9, abs=1e-9)


def test_non_callable_extra_log_prior_raises_type_error(synthetic_ssp):
    model, _obs = _build_model(synthetic_ssp)
    data = jnp.ones(len(_PHOT.filters)) * _FNU
    noise = 0.1 * jnp.ones_like(data) * _FNU
    with pytest.raises(TypeError, match="extra_log_prior must be callable"):
        Fitter(model, data, noise, data_type="photometry", extra_log_prior="not callable")


# ── RULING R10: build_loss_fn / MAP / VI / MCMC objective ───────────────────


def _reconstruct_extra_term(fitter, params_unbounded):
    """Independently recompute what build_loss_fn's hook path should add.

    Mirrors ``_unstandardize_parameters`` + ``predict_state`` + ``_extra_term``
    exactly as the production code path does, so this checks WIRING (is the
    term actually folded in, with the right sign) rather than re-deriving the
    unstandardization math.
    """
    params = _unstandardize_parameters(
        params_unbounded,
        fitter.spec,
        fitter._free_names,
        fitter._fixed_values,
        fitter.spec.stochastic,
        fitter._data_args,
    )
    # predict_state handles merging Fixed values internally (#2296),
    # so extract only the free params for prediction
    free_params = {k: v for k, v in params.items() if k in fitter._free_names}
    state = fitter.model.predict_state(free_params)
    return float(_extra_term(params, state))


def test_extra_log_prior_changes_loss_fn_by_exactly_the_extra_term(_fitters):
    """RULING R10: the standardized-space objective (MAP/VI/MCMC) must see
    the same extra term as build_logprior_fn (nested sampling), with the
    OPPOSITE sign (loss_fn is a quantity to MINIMIZE)."""
    plain, hooked = _fitters
    params_unbounded = {"sfh_dpl_log_total_mass": jnp.array(0.3)}

    loss_plain = float(build_loss_fn(plain)(params_unbounded, plain._data_args))
    loss_hooked = float(build_loss_fn(hooked)(params_unbounded, hooked._data_args))

    expected_extra = _reconstruct_extra_term(hooked, params_unbounded)

    assert (loss_plain - loss_hooked) == pytest.approx(expected_extra, rel=1e-9, abs=1e-9)
    assert abs(expected_extra) > 1e-6


def test_extra_log_prior_none_is_bit_identical_on_loss_fn(synthetic_ssp):
    model_a, _obs = _build_model(synthetic_ssp)
    model_b, _ = _build_model(synthetic_ssp)
    data = jnp.ones(len(_PHOT.filters)) * _FNU
    noise = 0.1 * jnp.ones_like(data) * _FNU
    plain = Fitter(model_a, data, noise, data_type="photometry")
    explicit_none = Fitter(model_b, data, noise, data_type="photometry", extra_log_prior=None)
    params_unbounded = {"sfh_dpl_log_total_mass": jnp.array(0.3)}
    loss_plain = float(build_loss_fn(plain)(params_unbounded, plain._data_args))
    loss_none = float(build_loss_fn(explicit_none)(params_unbounded, explicit_none._data_args))
    assert loss_plain == loss_none


def test_hooked_loss_fn_is_jit_and_grad_compatible(_fitters):
    _, hooked = _fitters
    loss_fn = build_loss_fn(hooked)
    params_unbounded = {"sfh_dpl_log_total_mass": jnp.array(0.3)}
    data_args = hooked._data_args

    eager = float(loss_fn(params_unbounded, data_args))
    jitted = float(jax.jit(loss_fn)(params_unbounded, data_args))
    assert jitted == pytest.approx(eager, rel=1e-9, abs=1e-9)

    grad_val = jax.grad(lambda p: loss_fn(p, data_args))(params_unbounded)
    assert jnp.isfinite(grad_val["sfh_dpl_log_total_mass"])
    assert float(grad_val["sfh_dpl_log_total_mass"]) != 0.0


def test_map_objective_via_inference_context_honors_extra_log_prior(synthetic_ssp):
    """The literal MAP path: ``InferenceContext.neg_log_posterior_fn`` (used
    by ``inference/backends/map_dispatch.py``) delegates to
    ``Fitter._get_or_build_loss_fn()`` -- confirm the hook reaches it there,
    not just via the module-level ``build_loss_fn`` builder."""
    model_a, _obs = _build_model(synthetic_ssp)
    model_b, _ = _build_model(synthetic_ssp)
    data = jnp.ones(len(_PHOT.filters)) * _FNU
    noise = 0.1 * jnp.ones_like(data) * _FNU
    plain = Fitter(model_a, data, noise, data_type="photometry")
    hooked = Fitter(model_b, data, noise, data_type="photometry", extra_log_prior=_extra_term)

    ctx_plain = InferenceContext.from_target(plain)
    ctx_hooked = InferenceContext.from_target(hooked)

    params_unbounded = {"sfh_dpl_log_total_mass": jnp.array(0.3)}
    loss_plain = float(ctx_plain.neg_log_posterior_fn(params_unbounded, plain._data_args))
    loss_hooked = float(ctx_hooked.neg_log_posterior_fn(params_unbounded, hooked._data_args))

    expected_extra = _reconstruct_extra_term(hooked, params_unbounded)
    assert (loss_plain - loss_hooked) == pytest.approx(expected_extra, rel=1e-9, abs=1e-9)


def test_extra_log_prior_does_not_leak_across_fitters_sharing_a_model(synthetic_ssp):
    """Regression for a bug found while wiring RULING R10: the loss-fn engine
    cache is keyed on the Model OBJECT
    (``_model_cache_owner.get_or_compile_model(self.model)``), so two
    Fitters sharing one Model -- the documented, encouraged pattern for
    reusing compiled XLA programs -- would silently share whichever
    ``build_loss_fn`` closure compiled first if ``extra_log_prior`` were not
    part of ``Fitter._engine_cache_key()``: a plain Fitter built after a
    hooked one on the SAME model would run the HOOKED objective (or vice
    versa), with no error and no warning."""
    model, _obs = _build_model(synthetic_ssp)
    data = jnp.ones(len(_PHOT.filters)) * _FNU
    noise = 0.1 * jnp.ones_like(data) * _FNU

    plain = Fitter(model, data, noise, data_type="photometry")
    hooked = Fitter(model, data, noise, data_type="photometry", extra_log_prior=_extra_term)

    params_unbounded = {"sfh_dpl_log_total_mass": jnp.array(0.3)}
    loss_plain = float(plain._get_or_build_loss_fn()(params_unbounded, plain._data_args))
    loss_hooked = float(hooked._get_or_build_loss_fn()(params_unbounded, hooked._data_args))
    assert loss_plain != loss_hooked


def test_extra_log_prior_is_an_engine_ledger_row(synthetic_ssp):
    """The hook is keyed by ``ENGINE_POLICY``, as a ``content`` row (#2163 E.5).

    The hand-written key tuple that carried ``self._extra_log_prior`` by
    identity is gone; under the ledger the row is what separates the engines
    of two Fitters sharing one Model that differ only in the hook. Pinned at
    the key level (not only through the loss values above): ``None`` vs a
    hook differ, two Fitters handed the SAME function agree, and the entry is
    ``baked()``'s module-qualified name plus the baked contents of any
    captured cells (#2303), never an address. Two closures returned by one
    factory therefore share a key only when they capture equal constants,
    which the identity keying did not do; distinct hooks should be distinct
    functions or capture distinct constants.
    """
    from tengri.inference._engine_policy import ENGINE_POLICY, FINGERPRINT_POLICY

    model, _obs = _build_model(synthetic_ssp)
    data = jnp.ones(len(_PHOT.filters)) * _FNU
    noise = 0.1 * jnp.ones_like(data) * _FNU
    plain = Fitter(model, data, noise, data_type="photometry")
    hooked = Fitter(model, data, noise, data_type="photometry", extra_log_prior=_extra_term)
    hooked_again = Fitter(model, data, noise, data_type="photometry", extra_log_prior=_extra_term)

    assert ENGINE_POLICY["_extra_log_prior"][0] == "content"
    assert FINGERPRINT_POLICY["_extra_log_prior"][0] == "exclude"

    assert plain._engine_cache_key() != hooked._engine_cache_key()
    assert hooked._engine_cache_key() == hooked_again._engine_cache_key()

    entries = dict(hooked._engine_cache_key()[2])
    assert entries["_extra_log_prior"][:2] == (
        "callable",
        f"{_extra_term.__module__}.{_extra_term.__qualname__}",
    )
    assert len(entries["_extra_log_prior"]) == 4  # + code digest, defaults (#3608)
    assert dict(plain._engine_cache_key()[2])["_extra_log_prior"] is None


def _log_sed_term(_params, state):
    """log10 of the summed intrinsic SED: shifted by 30 dex if the state is in the float32 unit."""
    return jnp.log10(jnp.sum(state.sed_intrinsic))


def test_extra_log_prior_receives_the_physical_state_when_the_sed_unit_is_on(synthetic_ssp):
    """The hook gets ``predict_state``'s physical SED on both objectives (#1388).

    In float32 the chain carries ``L_nu / 2**100``. The fit kernels keep that unit, but the hook
    is user code whose documented ``state`` is ``predict_state(params)``. The unit is forced on
    here, so the check runs in float64.
    """
    data = jnp.ones(len(_PHOT.filters)) * _FNU
    noise = 0.1 * data
    name = "sfh_dpl_log_total_mass"
    unbounded = {name: jnp.array(0.3)}
    reference, _ = _build_model(synthetic_ssp)

    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        plain_model, _ = _build_model(synthetic_ssp)
        hooked_model, _ = _build_model(synthetic_ssp)
        assert hooked_model._predict_state_scaled({name: 9.3}).sed_unit_log10 == SED_UNIT_LOG10_F32
        plain = Fitter(plain_model, data, noise, data_type="photometry")
        hooked = Fitter(
            hooked_model, data, noise, data_type="photometry", extra_log_prior=_log_sed_term
        )
        logprior = float(build_logprior_fn(hooked)({name: 9.3})) - float(
            build_logprior_fn(plain)({name: 9.3})
        )
        loss_hooked, grad_hooked = jax.value_and_grad(build_loss_fn(hooked))(
            unbounded, hooked._data_args
        )
        loss_plain, grad_plain = jax.value_and_grad(build_loss_fn(plain))(
            unbounded, plain._data_args
        )

    physical = _log_sed_term(None, reference.predict_state({name: 9.3}))
    assert logprior == pytest.approx(float(physical), rel=1e-9)

    # The mass is Uniform(8, 12), so the sampled value is 8 + 4 * Phi(0.3). The SED is linear in
    # the mass, hence d log10(sum SED) / d log10(mass) = 1 and the chain rule leaves 4 * phi(0.3).
    mass = 8.0 + 4.0 * jax.scipy.stats.norm.cdf(0.3)
    physical = _log_sed_term(None, reference.predict_state({name: mass}))
    assert float(loss_plain - loss_hooked) == pytest.approx(float(physical), rel=1e-9)
    assert float(grad_plain[name] - grad_hooked[name]) == pytest.approx(
        4.0 * float(jax.scipy.stats.norm.pdf(0.3)), rel=1e-6
    )


def test_forward_model_delegates_the_scaled_state(synthetic_ssp):
    """A line-flux fit through ``ForwardModel`` reads the scaled state from the wrapper (#1388)."""
    params = {"sfh_dpl_log_total_mass": 9.3}
    with force_sed_unit_log10(SED_UNIT_LOG10_F32):
        model, obs = _build_model(synthetic_ssp)
        forward = ForwardModel.build(sed=model, observation=obs)
        wrapped = forward._predict_state_scaled(params)
        inner = model._predict_state_scaled(params)
        assert wrapped.sed_unit_log10 == SED_UNIT_LOG10_F32
        assert forward.predict_state(params).sed_unit_log10 == 0.0
    np.testing.assert_array_equal(wrapped.sed_intrinsic, inner.sed_intrinsic)
