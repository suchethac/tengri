# SPDX-License-Identifier: BSD-3-Clause
"""A line-flux fit sees the shock lines through the actual fit objective (#3924).

``tests/contract/test_shock_line_fluxes.py`` takes the gradient of
``predict_line_fluxes`` on an exact-path model. A fit reads its lines through
``inference/_prediction.py`` under ``approx="auto"``, which this file exercises:
the gradient of the fit objective in ``shock_frac`` is finite, non-zero, carried by
the line channel, and agrees with the exact path.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.contract

BANDS = ["sdss_g", "sdss_r", "sdss_i"]
WAVES = [4862.68, 5008.24, 6564.61, 6585.28]  # vacuum [Å]
NAMES = ["Hbeta", "OIII_5007", "Halpha", "NII_6584"]


def _build(obs, library="mappings"):
    from tengri import DEFAULT, Fixed, SEDModel, Uniform, load_ssp

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(
            ssp_data=load_ssp("fsps_prsc_miles_chabrier"),
            observation=obs,
            sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
            dust_attenuation={
                "type": "two_component",
                "law": "power_law",
                "all_params": Fixed(DEFAULT),
            },
            neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
            shock={"type": library, "frac": Uniform(0.0, 0.9), "all_params": Fixed(DEFAULT)},
            redshift=Fixed(0.1),
        )


@pytest.fixture(scope="module", params=["mappings", "flury2025"])
def setup(request):
    from tengri import Observation, Photometry
    from tengri.observation.line_flux_data import LineFluxData

    phot_only = _build(Observation(photometry=Photometry.from_names(BANDS)), request.param)
    truth = {"shock_frac": jnp.float64(0.3)}
    phot = np.asarray(phot_only.predict_photometry(truth))
    lines = np.asarray(phot_only.predict_line_fluxes(truth, target_wavelengths=WAVES))
    lfd = LineFluxData(names=NAMES, fluxes=lines, errors=0.05 * lines, wavelengths=np.array(WAVES))
    with_lines = _build(
        Observation(photometry=Photometry.from_names(BANDS), line_fluxes=lfd), request.param
    )
    return phot_only, with_lines, phot


def _objective_grad(model, phot, approx):
    from tengri import Fitter
    from tengri.inference.context import InferenceContext

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitter = Fitter(model, data=phot, noise=0.05 * np.abs(phot), approx=approx)
    ctx = InferenceContext.from_target(fitter)
    nlp, data_args = ctx.neg_log_posterior_fn, ctx.data_args
    x0 = ctx.initial_params(jax.random.PRNGKey(1))
    return float(jax.grad(lambda p: nlp(p, data_args))(x0)["shock_frac"])


@pytest.mark.gradient
def test_fit_objective_gradient_in_shock_frac_comes_from_the_lines(setup):
    """approx='auto' fit objective: d NLP / d shock_frac is finite, non-zero, and the
    line channel carries it (measured 89.4 with lines against 0.33 photometry-only)."""
    phot_only, with_lines, phot = setup
    g_lines = _objective_grad(with_lines, phot, "auto")
    g_phot = _objective_grad(phot_only, phot, "auto")
    assert np.isfinite(g_lines), "non-finite fit-objective gradient in shock_frac"
    assert g_lines != 0.0, "the fit objective does not respond to shock_frac"
    assert abs(g_lines) > 10.0 * abs(g_phot), (g_lines, g_phot)


@pytest.mark.regression_bug
def test_auto_and_exact_fit_objectives_agree_in_shock_frac(setup):
    """The approx='auto' and exact fit objectives give the same shock_frac gradient
    (measured 89.4448 against 89.4443)."""
    _, with_lines, phot = setup
    np.testing.assert_allclose(
        _objective_grad(with_lines, phot, "auto"),
        _objective_grad(with_lines, phot, None),
        rtol=1e-4,
    )


@pytest.mark.regression_bug
def test_unreddened_line_fluxes_include_the_shock(setup):
    """redden=False reads the intrinsic catalog, which carries the shock part too."""
    phot_only, _, _ = setup
    ha = [
        float(
            phot_only.predict_line_fluxes(
                {"shock_frac": jnp.float64(f)}, target_wavelengths=[WAVES[2]], redden=False
            )[0]
        )
        for f in (0.0, 0.5)
    ]
    assert ha[1] > ha[0], ha
