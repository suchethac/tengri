# SPDX-License-Identifier: BSD-3-Clause
"""A MAP fit and the first photometry prediction compile the forward model few times.

``Fitter.run`` pre-warms by default. The predict-surface pre-warm used to jit
``model.predict_photometry`` and ``model.predict_properties`` through
``_memoized_predict_jit``. Those wrappers are called by no later code path, and
the program each one compiles contains the forward model inline, so the fit paid
two forward-model compiles that nothing reused.

Counted from a cold ``jax.log_compiles`` capture of ``fitter.run("map")`` plus one
post-fit ``forward.predict(params).photometry()``, the forward-model programs
(``predict_photometry``, ``predict_properties``, ``_impl``) compile
``_FORWARD_COMPILES_MAX`` times at most.
"""

from __future__ import annotations

import logging
import re

import jax
import jax.numpy as jnp
import pytest

from tengri import DEFAULT, Fixed, ForwardModel, Observation, Photometry, SEDModel, Uniform
from tengri.inference.fitter import Fitter
from tengri.observation.photometry import FilterCurve

pytestmark = pytest.mark.contract

# Forward-model programs: the pre-warm's outer jits and the fused observables kernel.
_FORWARD_NAMES = re.compile(r"\b(predict_photometry|predict_properties|_impl)\b")

# Measured in this test on the same fixture: 4 before the pre-warm change
# (_impl x2, predict_photometry, predict_properties), 2 after.
_FORWARD_COMPILES_MAX = 2


class _CompileNames(logging.Handler):
    """Collects the names of every function XLA compiles while it is attached."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.names: list[str] = []

    def emit(self, record):
        match = re.match(r"Compiling (\S+)", record.getMessage())
        if match:
            self.names.append(match.group(1))


def _compiled_during(fn):
    """Run ``fn()`` and return the names of the functions compiled during it."""
    capture = _CompileNames()
    loggers = [
        logging.getLogger(n)
        for n in ("jax._src.dispatch", "jax._src.interpreters.pxla", "jax._src.compiler")
    ]
    saved = [lg.level for lg in loggers]
    for lg in loggers:
        lg.addHandler(capture)
        lg.setLevel(logging.DEBUG)
    try:
        with jax.log_compiles(True):
            fn()
    finally:
        for lg, level in zip(loggers, saved, strict=True):
            lg.removeHandler(capture)
            lg.setLevel(level)
    return capture.names


def _tophat(center, frac=0.16, n=32):
    wave = jnp.linspace(center * (1.0 - frac), center * (1.0 + frac), n)
    trans = jnp.sin(jnp.linspace(0.0, jnp.pi, n)) * 0.6
    return FilterCurve(wave=wave, trans=trans, name=f"b{int(center)}")


def test_map_fit_and_photometry_prediction_compile_forward_model_few_times(synthetic_ssp_wide):
    phot = Photometry(filters=tuple(_tophat(c) for c in (3500.0, 4800.0, 6200.0)))
    obs = Observation(photometry=phot)
    sed = SEDModel.build(
        ssp_data=synthetic_ssp_wide,
        observation=obs,
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8, 12)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
        redshift=Fixed(0.5),
    )
    forward = ForwardModel.build(sed=sed, observation=obs)
    n_filters = len(phot.filters)
    # A constant of the model's own size, not a prediction, which would compile early.
    flux = jnp.full(n_filters, 1e-32)
    fitter = Fitter(forward, flux, 0.1 * flux, data_type="photometry")
    params = fitter.spec.sample(jax.random.PRNGKey(3))

    def fit_then_predict():
        fitter.run("map", verbose=False)
        forward.predict(params).photometry()

    names = _compiled_during(fit_then_predict)
    forward_names = [name for name in names if _FORWARD_NAMES.search(name)]
    assert len(forward_names) <= _FORWARD_COMPILES_MAX, (
        f"{len(forward_names)} forward-model compiles, expected at most "
        f"{_FORWARD_COMPILES_MAX}: {forward_names}"
    )
