# SPDX-License-Identifier: BSD-3-Clause
"""Contract: massmap_box refuses a falling metallicity history at build.

A closed box cannot lower its metallicity, so ``SEDModel.build`` refuses a
``massmap_box`` model whose priors allow ``met_logzsol_final <
met_logzsol_start``. ``met_logzsol_start`` defaults to ``Fixed(-2.0)``, the
bottom of the range of ``met_logzsol_final``, so freeing the final value alone
builds.
"""

import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fixed, Gaussian, SEDModel, Uniform
from tengri.config.exceptions import ParameterError
from tengri.inference.fitter import Fitter
from tengri.observation import Observation, Photometry

pytestmark = pytest.mark.contract


def _build(ssp, met, observation=None):
    """Build a massmap_box model the way test_massmap_box_builds_via_group_dict_grammar does.

    Copies that test's SSP, dust and redshift setup.
    """
    return SEDModel.build(
        ssp_data=ssp,
        observation=observation,
        met={"type": "massmap_box", **met},
        sfh={"type": "const", "log_total_mass": Fixed(10.0), "all_params": Fixed(DEFAULT)},
        dust_attenuation={
            "law": "power_law",
            "type": "two_component",
            "tau_bc": Fixed(0.0),
            "tau_diff": Fixed(0.0),
            "all_params": Fixed(DEFAULT),
        },
        redshift=Fixed(0.0),
    )


class TestMassmapBoxRefusesFallingHistory:
    @pytest.mark.parametrize("met", [{}, {"logzsol_final": FREE}], ids=["bare", "final-free"])
    def test_default_start_is_fixed_low(self, synthetic_ssp, met):
        """The start defaults to Fixed(-2.0), with the final value pinned or free."""
        spec = _build(synthetic_ssp, met).spec
        start = spec.get_distribution("met_logzsol_start")
        assert start.is_fixed
        assert float(start.value) == -2.0
        assert spec.get_distribution("met_logzsol_final").is_fixed == (not met)

    @pytest.mark.parametrize(
        ("logzsol_start", "logzsol_final"),
        [
            pytest.param(Fixed(0.0), Fixed(-1.0), id="both-fixed-falling"),
            pytest.param(Uniform(-2.0, 0.2), Uniform(-2.0, 0.2), id="both-free-full-support"),
            pytest.param(Fixed(-0.5), Uniform(-1.0, 0.2), id="start-fixed-above-final-lo"),
            pytest.param(Uniform(-2.0, -0.9), Uniform(-1.0, 0.2), id="free-ranges-overlap"),
            pytest.param(Fixed(-2.0), Gaussian(-0.5, 0.3), id="final-unbounded-below"),
        ],
    )
    def test_refuses_falling_history(self, synthetic_ssp, logzsol_start, logzsol_final):
        """Declared supports allowing final < start raise ParameterError naming both params."""
        met = {"logzsol_start": logzsol_start, "logzsol_final": logzsol_final}
        with pytest.raises(ParameterError) as excinfo:
            _build(synthetic_ssp, met)
        message = str(excinfo.value)
        assert "met_logzsol_start" in message
        assert "met_logzsol_final" in message

    @pytest.mark.parametrize(
        ("logzsol_start", "logzsol_final"),
        [
            pytest.param(Fixed(-1.0), Uniform(-1.0, 0.2), id="start-fixed-equal-final-lo"),
            pytest.param(Fixed(-1.0), Fixed(-1.0), id="equal-fixed-values"),
            pytest.param(Fixed(-1.5), Fixed(0.0), id="final-fixed-above-start"),
            pytest.param(Uniform(-2.0, -1.0), Uniform(-1.0, 0.2), id="free-ranges-separated"),
        ],
    )
    def test_allows_flat_or_rising_history(self, synthetic_ssp, logzsol_start, logzsol_final):
        """Equal bounds and equal fixed values build (flat history allowed)."""
        model = _build(
            synthetic_ssp,
            {"logzsol_start": logzsol_start, "logzsol_final": logzsol_final},
        )
        assert model.spec.met_mode == "massmap_box"

    def test_all_params_free_is_refused(self, synthetic_ssp):
        """Freeing both on their full registry ranges lets the history fall."""
        with pytest.raises(ParameterError, match=r"'logzsol_start': Fixed\(-2\.0\)"):
            _build(synthetic_ssp, {"all_params": FREE})

    def test_fitter_refuses_an_override_that_makes_the_history_fall(self, synthetic_ssp):
        """params_override rebuilds the model, so an override below the pinned start is refused."""
        obs = Observation(photometry=Photometry.from_names(("sdss_g", "sdss_r", "sdss_i")))
        model = _build(
            synthetic_ssp,
            {"logzsol_start": Fixed(-1.0), "logzsol_final": Fixed(0.0)},
            observation=obs,
        )
        flux = np.asarray(model.predict_photometry({}))
        with pytest.raises(ParameterError, match="met_logzsol_final"):
            Fitter(model, flux, 0.1 * flux, params_override={"met_logzsol_final": -1.5})
        Fitter(model, flux, 0.1 * flux, params_override={"met_logzsol_final": -0.5})

    def test_the_spelling_the_message_gives_builds(self, synthetic_ssp):
        """The example in the refusal message is a working model."""
        spec = _build(synthetic_ssp, {"logzsol_start": Fixed(-2.0), "all_params": FREE}).spec
        assert "met_logzsol_final" in spec.free_params
