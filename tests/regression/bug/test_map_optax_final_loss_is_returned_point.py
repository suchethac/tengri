# SPDX-License-Identifier: BSD-3-Clause
"""Optax MAP publishes the loss at the point it returns.

Bug: the loop kept ``best_params`` under early stopping but published
``losses[-1]`` (the loss before the last step) as ``final_loss``, and each recorded
loss belongs to the parameters before its update while ``best_params`` was taken
after it. With a step large enough that the loss rises after its minimum,
``final_loss`` described neither the returned point nor the best one.
"""

import jax
import pytest

from tengri import ForwardModel, Observation, Photometry, SEDModel, generate_mock, recipes
from tengri.inference.backends.map_dispatch import run_map
from tengri.inference.context import InferenceContext
from tengri.inference.fitter import Fitter

pytestmark = pytest.mark.regression_bug


@pytest.mark.parametrize("n_steps", [5, 300])
@pytest.mark.parametrize("n_restarts", [1, 4])
@pytest.mark.parametrize("learning_rate", [0.02, 1.0, 5.0])
def test_final_loss_is_the_loss_at_the_returned_point(
    ssp_data_fsps, learning_rate, n_restarts, n_steps
):
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r", "sdss_i"]))
    model = SEDModel.build(
        ssp_data=ssp_data_fsps, observation=obs, **recipes.mock_recovery_minimal()
    )
    mock = generate_mock(
        model, model.spec.sample(jax.random.PRNGKey(0)), key=jax.random.PRNGKey(1), snr=20.0
    )
    fitter = Fitter(
        ForwardModel.build(sed=model, observation=obs), mock["flux_obs"], mock["noise"]
    )
    ctx = InferenceContext.from_target(fitter)

    post = run_map(
        ctx,
        key=jax.random.PRNGKey(2),
        optimizer="adam",
        n_restarts=n_restarts,
        learning_rate=learning_rate,
        n_steps=n_steps,
        patience=100,
        verbose=False,
    )

    at_returned = float(
        ctx.neg_log_posterior_fn(ctx.unbounded_from_posterior(post), ctx.data_args)
    )
    assert float(post.diagnostics["final_loss"]) == pytest.approx(at_returned, rel=1e-6)
    if n_restarts == 1:  # a single start never returns a point worse than where it started
        start = float(post.loss_history[0])
        assert float(post.diagnostics["final_loss"]) <= start * (1 + 1e-12)
