# SPDX-License-Identifier: BSD-3-Clause
"""``doctor()`` and the surface left after the ``Galaxy`` facade was removed (#3547 D2).

``Galaxy`` and ``SEDModel.fit`` were deleted: every entry point raises
``ConfigError`` pointing at ``ForwardModel.fit``, ``Galaxy`` is not part of
``tengri.__all__``, and ``Galaxy.fit`` is a plain ``AttributeError``. The fit
result surface now lives on ``Posterior``: ``plot()`` returns a two-panel
figure (SED left, SFH right) and ``summary_table()`` reports what was fit when
a model is attached.
"""

from __future__ import annotations

import platform

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure

import tengri
from tengri import ConfigError, doctor
from tengri.facade import Galaxy
from tengri.inference.posterior import Posterior
from tengri.presets import resolve_preset

pytestmark = pytest.mark.contract


# ---------------------------------------------------------------------------
# doctor()
# ---------------------------------------------------------------------------

#: (label printed by doctor, the live value it must be reporting).
_DOCTOR_FACTS = [
    ("Python", platform.python_version()),
    ("tengri", tengri.__version__),
    ("JAX", jax.__version__),
    ("JAX backend", jax.default_backend()),
]


@pytest.mark.parametrize(("label", "value"), _DOCTOR_FACTS, ids=[c[0] for c in _DOCTOR_FACTS])
def test_doctor_reports_the_live_environment(label, value):
    """Each fact is read from the running interpreter, not printed as a banner.

    The three tests this replaces asserted that the word "jax" and the word
    "Python" appeared somewhere in the output -- satisfied by a hardcoded
    header, and by the ASCII-art logo in the case-insensitive comparison. What
    matters is that the reported version is the one actually imported.
    """
    out = doctor()
    assert label in out, out
    assert value in out, f"doctor() does not report the live {label} ({value}):\n{out}"


# ---------------------------------------------------------------------------
# Removed entry points: Galaxy and SEDModel.fit
# ---------------------------------------------------------------------------


def test_galaxy_construction_raises_config_error():
    """``Galaxy()`` raises ``ConfigError`` naming ``ForwardModel.fit``.

    Revert the ``Galaxy`` removal in src/tengri/facade.py (restore the old
    facade) to make this fail.
    """
    with pytest.raises(ConfigError, match="ForwardModel"):
        Galaxy()


def test_galaxy_from_arrays_raises_config_error():
    """``Galaxy.from_arrays`` raises ``ConfigError`` naming ``ForwardModel.fit``."""
    with pytest.raises(ConfigError, match="ForwardModel"):
        Galaxy.from_arrays()


def test_galaxy_from_observation_raises_config_error():
    """``Galaxy.from_observation`` raises ``ConfigError`` naming ``ForwardModel.fit``."""
    with pytest.raises(ConfigError, match="ForwardModel"):
        Galaxy.from_observation()


def test_sedmodel_fit_raises_config_error(synthetic_ssp, simple_observation):
    """``SEDModel.fit`` raises ``ConfigError`` naming ``ForwardModel.fit``."""
    model = _build_model(synthetic_ssp, simple_observation)
    with pytest.raises(ConfigError, match="ForwardModel"):
        model.fit()


def test_galaxy_not_in_all():
    """``Galaxy`` is not part of the star-import surface."""
    assert "Galaxy" not in tengri.__all__


def test_galaxy_fit_is_a_plain_attribute_error():
    """Any attribute other than the removed constructors is a plain ``AttributeError``."""
    with pytest.raises(AttributeError):
        _ = Galaxy.fit


# ---------------------------------------------------------------------------
# Posterior result surface
# ---------------------------------------------------------------------------


@pytest.fixture
def posterior(synthetic_ssp, simple_observation):
    """A sampled ``Posterior`` carrying a model, built as the ``posteriors`` fixture
    in tests/contract/test_posterior_predictions_thread_tables.py builds it."""
    from tengri.inference.posterior import Posterior

    model = _build_model(synthetic_ssp, simple_observation)
    free = tuple(model.spec.free_params)
    n_draws = 4
    draws = [model.spec.sample(k) for k in jax.random.split(jax.random.PRNGKey(11), n_draws)]
    samples = {k: jnp.stack([jnp.asarray(d[k]) for d in draws]) for k in free}
    params = {k: samples[k][0] for k in free}
    return Posterior(
        samples=samples,
        params=params,
        method="mcmc_nuts",
        wall_time_s=1.0,
        diagnostics={},
        _model=model,
    )


def _build_model(synthetic_ssp, simple_observation):
    from tengri import Fixed, Parameters, SEDModel, Uniform

    spec = Parameters(
        sfh_dpl_log_total_mass=Uniform(7.0, 12.5),
        sfh_dpl_alpha=Fixed(2.0),
        sfh_dpl_age_gyr=Fixed(5.0),
        sfh_dpl_beta=Fixed(2.0),
        sfh_dpl_tau_gyr=Fixed(3.0),
        met_logzsol=Fixed(0.0),
        dust_tau_bc=Fixed(0.3),
        dust_tau_diff=Fixed(0.2),
        redshift=Fixed(0.1),
        mean_sfh_type="dpl",
    )
    return SEDModel(spec, synthetic_ssp, observation=simple_observation)


def test_posterior_plot_returns_two_panel_figure(posterior):
    """``Posterior.plot(figsize)`` returns a matplotlib Figure with exactly 2 axes.

    Revert the two-panel ``Posterior.plot`` in src/tengri/inference/posterior.py
    (or make it return a single-axes figure) to make this fail.
    """
    fig = posterior.plot(figsize=(10, 4))
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 2
    finally:
        plt.close(fig)


def test_summary_table_reports_fit_when_model_attached(posterior):
    """``summary_table()`` contains the fit line when ``_model`` is set."""
    table = posterior.summary_table()
    assert "Fit of" in table
    assert "free parameters" in table


def test_summary_table_has_no_fit_line_without_model(posterior):
    """``summary_table()`` has no fit line when ``_model`` is None."""
    no_model = Posterior(
        samples=None,
        params=posterior.params,
        method="map",
        wall_time_s=1.0,
        diagnostics={},
        _model=None,
    )
    table = no_model.summary_table()
    assert "Fit of" not in table


# ---------------------------------------------------------------------------
# Name-based preset resolution
# ---------------------------------------------------------------------------

#: (name, redshift, the SFH family it must select, the birth-cloud law).
#: Each preset's identity is its SFH family; the three differ, which is the
#: property `params is not None` could not see.
_PRESET_CASES = [
    ("starforming", 0.1, "dpl", "calzetti"),
    ("quiescent", 0.5, "dexp", "power_law"),
    ("high_z", 4.0, "tsnorm", "calzetti"),
]


@pytest.mark.parametrize(
    ("name", "redshift", "sfh_type", "law_bc"), _PRESET_CASES, ids=[c[0] for c in _PRESET_CASES]
)
def test_resolve_preset_selects_the_right_model(name, redshift, sfh_type, law_bc):
    """The resolved config names this preset's SFH family and dust law.

    And the redshift is fixed to the value passed, not merely fixed to
    something -- a preset that ignored the argument and pinned ``Fixed(0.0)``
    satisfies "is_fixed".
    """
    params, config = resolve_preset(name, redshift=redshift)

    assert config.sfh.mean_type == (sfh_type,)
    assert config.dust.law_bc == law_bc

    z = params._distributions.get("redshift")
    assert z is not None and z.is_fixed, f"{name} left redshift free"
    assert z.value == pytest.approx(redshift)

    # The free set is the preset's own; nothing here is a placeholder.
    assert any(p.startswith(f"sfh_{sfh_type}_") for p in params.free_params), sorted(
        params.free_params
    )


def test_the_presets_are_not_the_same_model():
    """Non-vacuity for the table above: no two presets resolve alike.

    Three separate ``is not None`` tests would have passed unchanged if every
    name resolved to one shared default.
    """
    resolved = {name: resolve_preset(name, redshift=z)[1] for name, z, _s, _law in _PRESET_CASES}
    families = {name: cfg.sfh.mean_type for name, cfg in resolved.items()}
    assert len(set(families.values())) == len(families), families


def test_resolve_preset_rejects_an_unknown_name():
    with pytest.raises(ValueError):
        resolve_preset("invalid_preset")
