# SPDX-License-Identifier: BSD-3-Clause
"""``bursty_continuity`` builds, and is ``continuity`` with a wider ratio prior.

Tacchella et al. (2022, ApJ 927, 170) put a Student-t with sigma = 1.0 dex and
nu = 2 on every log-SFR ratio; the SFH shape is the Leja+2019 continuity one.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from tengri import FREE, Fixed, SEDModel
from tengri.parameters.priors import StudentT

pytestmark = pytest.mark.contract

_RATIOS = (0.4, -0.3, 0.2, 0.5, -0.1, 0.3)
_PREFIX = {"bursty_continuity": "sfh_burstcont", "continuity": "sfh_cont"}


def _build(ssp, sfh_type):
    return SEDModel.build(
        ssp_data=ssp,
        sfh={"type": sfh_type, "all_params": FREE},
        redshift=Fixed(0.05),
    )


def _sed(model, params):
    return model.predict(params).rest_sed()


def _params(model, sfh_type, ratios=_RATIOS):
    prefix = _PREFIX[sfh_type]
    values = {
        f"{prefix}_log_total_mass": 10.0,
        **{f"{prefix}_ratio_{i}": r for i, r in enumerate(ratios)},
    }
    fixed_at = model.spec.sample(jax.random.PRNGKey(0))
    return {**fixed_at, **values}


@pytest.fixture(scope="module")
def bursty(synthetic_ssp_wide):
    return _build(synthetic_ssp_wide, "bursty_continuity")


def test_there_are_six_ratios(bursty):
    names = [n for n in bursty.spec.free_params if n.startswith("sfh_burstcont_ratio_")]
    assert sorted(names) == [f"sfh_burstcont_ratio_{i}" for i in range(len(_RATIOS))]


@pytest.mark.parametrize("i", range(len(_RATIOS)))
def test_built_prior_is_the_published_student_t(bursty, i):
    prior = bursty.spec._distributions[f"sfh_burstcont_ratio_{i}"]
    assert isinstance(prior, StudentT)
    x = np.array([-1.5, -0.3, 0.0, 0.4, 2.0])
    np.testing.assert_allclose(
        [float(prior.log_prob(v)) for v in x], stats.t.logpdf(x, df=2, scale=1.0), rtol=1e-10
    )


def test_sed_equals_continuity_at_the_same_ratios(bursty, synthetic_ssp_wide):
    reference = _build(synthetic_ssp_wide, "continuity")
    got = np.asarray(_sed(bursty, _params(bursty, "bursty_continuity")))
    want = np.asarray(_sed(reference, _params(reference, "continuity")))
    flat = np.asarray(_sed(reference, _params(reference, "continuity", (0.0,) * 6)))
    np.testing.assert_allclose(got, want, rtol=1e-12)
    assert not np.allclose(flat, want, rtol=1e-3)


def test_every_ratio_has_a_finite_nonzero_gradient(bursty):
    base = _params(bursty, "bursty_continuity")

    def total(ratios):
        params = {**base, **{f"sfh_burstcont_ratio_{i}": ratios[i] for i in range(6)}}
        return jnp.log(jnp.sum(_sed(bursty, params)))

    grad = np.asarray(jax.grad(total)(jnp.array(_RATIOS)))
    assert np.all(np.isfinite(grad))
    assert np.all(grad != 0.0)
