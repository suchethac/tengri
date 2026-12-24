# SPDX-License-Identifier: BSD-3-Clause
"""#3617: ``posterior_method`` is validated by every VI runner, and a failing draw raises.

Before the fix a typo (``"jitt"``) ran the slow NIFTy sampler on the full path and the JIT
sampler on the fast path, ``"nonlinear"`` on the full NIFTy path ran the NIFTy sampler, and
``_draw_nifty_samples`` stopped at the first failing draw and returned fewer draws than
requested. These tests stop each runner at its first optimization step, so an accepted value
shows as ``_Optimizing`` and a refused one never gets there.
"""

from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import nifty8.re as jft
import numpy as np
import pytest

from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform
from tengri.config.exceptions import ParameterError
from tengri.inference._sample_utils import POSTERIOR_METHODS
from tengri.inference.backends import vi as vi_backends
from tengri.inference.backends.vi.native import run_native_vi
from tengri.inference.backends.vi.nifty import run_nifty_fast_vi, run_nifty_vi
from tengri.inference.fitter import Fitter
from tengri.observation.photometry import FilterCurve

pytestmark = pytest.mark.regression_bug

RUNNERS = {
    "run_nifty_vi": run_nifty_vi,
    "run_nifty_fast_vi": run_nifty_fast_vi,
    "run_native_vi": run_native_vi,
}
DOCUMENTED = {
    "run_nifty_vi": ("jit", "blackjax", "nifty", "linear"),
    "run_nifty_fast_vi": ("jit", "nonlinear", "blackjax", "nifty"),
    "run_native_vi": ("jit", "nonlinear", "blackjax"),
}
REFUSED = [
    ("run_nifty_vi", "nonlinear"),
    ("run_nifty_vi", "jitt"),
    ("run_nifty_fast_vi", "linear"),
    ("run_nifty_fast_vi", "jitt"),
    ("run_native_vi", "nifty"),
    ("run_native_vi", "linear"),
    ("run_native_vi", "jitt"),
]


class _Optimizing(Exception):
    """Raised by the patched optimizer entry: the runner got past validation."""


def _tophat(center, frac=0.16, n=40):
    wave = jnp.linspace(center * (1.0 - frac), center * (1.0 + frac), n)
    trans = jnp.sin(jnp.linspace(0.0, jnp.pi, n)) * 0.6
    return FilterCurve(wave=wave, trans=trans, name=f"b{int(center)}")


@pytest.fixture(scope="module")
def fitter(synthetic_ssp_wide):
    obs = Observation(
        photometry=Photometry(filters=tuple(_tophat(c) for c in (3500.0, 4800.0, 6200.0)))
    )
    model = SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=obs,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8.0, 12.0)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_bc": Uniform(0.0, 1.0),
        },
        neb={"type": "none"},
        redshift=Fixed(0.5),
    )
    rng = np.random.default_rng(0)
    truth = {"sfh_dpl_log_total_mass": 10.0, "dust_tau_bc": 0.3}
    flux = np.asarray(model.predict_photometry(truth)) * rng.normal(1.0, 0.1, size=3)
    return Fitter(model, jnp.asarray(flux), jnp.asarray(0.1 * flux), data_type="photometry")


@pytest.fixture
def stop_at_optimization(fitter, monkeypatch):
    def _stop(*args, **kwargs):
        raise _Optimizing

    monkeypatch.setattr(jft, "optimize_kl", _stop)
    monkeypatch.setattr(fitter, "_get_or_build_engine", _stop)
    monkeypatch.setattr(fitter, "_jit_sampler", None)


def _run(name, fitter, value):
    return RUNNERS[name](
        fitter, key=jax.random.PRNGKey(0), n_posterior_samples=2, posterior_method=value
    )


@pytest.mark.parametrize(("name", "value"), REFUSED)
def test_unknown_value_is_refused_before_optimizing(name, value, fitter, stop_at_optimization):
    with pytest.raises(ParameterError) as exc:
        _run(name, fitter, value)
    msg = str(exc.value)
    assert repr(value) in msg and name in msg, msg
    assert str(list(DOCUMENTED[name])) in msg, msg


@pytest.mark.parametrize(
    ("name", "value"), [(n, v) for n, values in DOCUMENTED.items() for v in values]
)
def test_documented_value_is_accepted(name, value, fitter, stop_at_optimization):
    with pytest.raises(_Optimizing):
        _run(name, fitter, value)


def test_table_covers_every_vi_runner_with_posterior_method():
    runners = {
        n
        for n in vi_backends.__all__
        if n.startswith("run_")
        and "posterior_method" in inspect.signature(getattr(vi_backends, n)).parameters
    }
    assert runners == set(RUNNERS)
    assert runners <= set(POSTERIOR_METHODS)
    for name in runners:
        assert tuple(POSTERIOR_METHODS[name]) == DOCUMENTED[name]


def test_dispatcher_refuses_unknown_value(fitter):
    with pytest.raises(ParameterError, match="Valid values"):
        fitter._draw_posterior_samples(
            None, {}, jax.random.PRNGKey(0), 2, [], method="jitt", verbose=False
        )


def _pos(fitter):
    return fitter._initialize_unbounded(jax.random.PRNGKey(0))


def test_nifty_draws_return_every_requested_sample(fitter, monkeypatch):
    pos = _pos(fitter)
    monkeypatch.setattr(
        jft, "draw_linear_residual", lambda *a, **k: ({n: 0.0 * v for n, v in pos.items()}, None)
    )
    out = fitter._draw_nifty_samples(None, pos, jax.random.PRNGKey(0), 4, [], verbose=False)
    assert len(out) == 4


@pytest.mark.parametrize("error", [TypeError, ValueError, AttributeError, KeyError, RuntimeError])
def test_failing_nifty_draw_raises_instead_of_returning_short(error, fitter, monkeypatch):
    pos = _pos(fitter)
    calls = []

    def _draw(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise error("draw failed")
        return {n: 0.0 * v for n, v in pos.items()}, None

    monkeypatch.setattr(jft, "draw_linear_residual", _draw)
    with pytest.raises(error, match="draw failed"):
        fitter._draw_posterior_samples(
            None, pos, jax.random.PRNGKey(0), 5, [], method="nifty", verbose=False
        )
