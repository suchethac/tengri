# SPDX-License-Identifier: BSD-3-Clause
r"""Posterior.to_param_spec and validate read the posterior, not a hardcoded default (#2180).

Two methods on Posterior consulted a hardcoded default instead of self:

1. ``to_param_spec()`` copied only ``stochastic`` and ``n_grid`` from the model spec,
   so ``Parameters(**kwargs)`` re-defaulted ``mean_sfh_type=['dpl']`` and rejected the
   posterior's own ``sfh_delayed_*`` names at line 717 in parameters.py.

2. ``validate()`` forwarded ``n_steps=n_steps`` into ``self._fitter.run("mcmc_nuts", ...)``
   regardless of the method that produced the posterior, so after a MAP fit it failed on
   NUTS's signature.

The root cause is reading a fixed default where the posterior already knows the answer.
"""

import jax
import jax.numpy as jnp
import pytest

pytestmark = pytest.mark.regression_bug
_FNU = 1e-26  # erg/s/cm^2/Hz, the scale of the model


class TestPosteriorReadsItself:
    """Posterior.to_param_spec and validate must consult self, not hardcoded defaults."""

    @pytest.fixture
    def minimal_map_with_delayed_sfh(self, ssp_data_wne, simple_observation):
        """Minimal real MAP fit with delayed SFH type."""
        from tengri import DEFAULT, Fixed, SEDModel
        from tengri.inference.fitter import Fitter

        # Build a model with delayed SFH (not the default dpl)
        model = SEDModel.build(
            ssp_data=ssp_data_wne,
            observation=simple_observation,
            sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
            },
            neb={"type": "none"},
            redshift=Fixed(0.05),
        )

        # Create minimal synthetic data and run a tiny MAP fit
        # simple_observation creates 3 bands
        n_bands = 3
        photometry = jnp.ones(n_bands) * _FNU
        noise = jnp.ones(n_bands) * 0.01 * _FNU
        fitter = Fitter(model, data=photometry, noise=noise)
        post = fitter.run("map", n_steps=2)
        return post

    def test_to_param_spec_returns_correct_sfh_type(self, minimal_map_with_delayed_sfh):
        """to_param_spec() must preserve the posterior's SFH type, not default to dpl."""
        post = minimal_map_with_delayed_sfh

        # This should not raise "Unknown parameter 'sfh_delayed_log_total_mass'"
        spec = post.to_param_spec()

        # The spec's all_params must contain the delayed SFH parameters
        assert "sfh_delayed_log_total_mass" in spec.all_params
        # And the SFH type (as stored in the spec) must be 'delayed', not 'dpl'
        # Access via the spec's internal structure (through to_groups or _mean_sfh_type)
        groups = spec.to_groups()
        assert groups["sfh"]["type"] == "delayed"

    def test_validate_does_not_error_on_non_mcmc_posterior(self, minimal_map_with_delayed_sfh):
        """validate() must dispatch on self.method, not always assume mcmc_nuts."""
        post = minimal_map_with_delayed_sfh

        # The posterior was fit with MAP, so it should not error about missing samples
        # validate() internally calls run("mcmc_nuts", n_samples=n_samples, ...)
        # For a MAP fit with no samples, validate() should raise ValueError about needing samples

        # Let's check that it doesn't crash with TypeError or signature mismatch
        try:
            # MAP fits have no samples, so validate() should raise ValueError about that
            post.validate(n_samples=10)
        except ValueError as e:
            # This is OK — MAP has no samples to validate
            assert "sample" in str(e).lower()
        except TypeError as e:
            # Unexpected TypeError should still fail
            pytest.fail(f"Unexpected TypeError in validate(): {e}")

    def test_non_dpl_sfh_types_round_trip(self, ssp_data_wne, simple_observation):
        """Multiple SFH types must round-trip through to_param_spec."""
        from tengri import DEFAULT, Fixed, SEDModel
        from tengri.inference.fitter import Fitter

        for sfh_type in ["delayed", "tsnorm"]:
            model = SEDModel.build(
                ssp_data=ssp_data_wne,
                observation=simple_observation,
                sfh={"type": sfh_type, "all_params": Fixed(DEFAULT)},
                dust_attenuation={
                    "type": "two_component",
                    "law": "calzetti",
                    "all_params": Fixed(DEFAULT),
                },
                neb={"type": "none"},
                redshift=Fixed(0.05),
            )

            # Create a minimal posterior with the correct SFH prefix
            # simple_observation creates 3 bands
            n_bands = 3
            photometry = jnp.ones(n_bands) * _FNU
            noise = jnp.ones(n_bands) * 0.01 * _FNU
            fitter = Fitter(model, data=photometry, noise=noise)
            post = fitter.run("map", n_steps=2)

            # This should not raise for any SFH type
            spec = post.to_param_spec()
            groups = spec.to_groups()
            assert groups["sfh"]["type"] == sfh_type, f"SFH type mismatch for {sfh_type}"

    def test_sampling_posterior_converts_to_gaussian(self, ssp_data_wne, simple_observation):
        """Fitted samples become Gaussian priors centered on the sample mean.

        This coverage used to live in ``test_posterior_arithmetic.py`` on a
        hand-built model-less posterior; a model-less posterior now refuses to
        reconstruct a spec (#2180), so the conversion is pinned here with the
        model attached.
        """
        from tengri import DEFAULT, Fixed, SEDModel, Uniform
        from tengri.inference.fitter import Fitter
        from tengri.parameters.priors import Gaussian

        model = SEDModel.build(
            ssp_data=ssp_data_wne,
            observation=simple_observation,
            sfh={
                "type": "delayed",
                "all_params": Fixed(DEFAULT),
                "log_total_mass": Uniform(8.0, 12.0),
            },
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
            },
            neb={"type": "none"},
            redshift=Fixed(0.05),
        )
        photometry = jnp.ones(3) * _FNU
        noise = jnp.ones(3) * 0.01 * _FNU
        post = Fitter(model, data=photometry, noise=noise).run("map", n_steps=2)

        name = "sfh_delayed_log_total_mass"
        center = float(post.params[name])
        post.samples = {name: center + 0.1 * jax.random.normal(jax.random.PRNGKey(0), (200,))}

        d = post.to_param_spec().get_distribution(name)
        assert isinstance(d, Gaussian)
        assert d.mu == pytest.approx(center, abs=0.05)
