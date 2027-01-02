# SPDX-License-Identifier: BSD-3-Clause
"""A PDR-sensitive line from a nebular backend warns that it covers ionized gas only (#3995).

Cue and the other backends that publish per-line luminosities model H II regions. [C II] 158 um,
[O I] 63 and 145 um, [C I] 370 and 609 um and [Si II] 35 um are also emitted by
photodissociation regions, so the returned value is a lower limit. The warning changes no
value. It fires once per build and once per explicit query, and the table builders and the
fit's own evaluation stay silent.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import FREE, FeaturePrecomp, Fixed, Observation, Photometry, SEDModel, recipes
from tengri.components.nebular._models import nebular_backend_classes
from tengri.config.exceptions import AdvisoryWarning, PDRLineWarning
from tengri.forward.properties import (
    _published_line_wavelengths_static,
    static_line_wavelengths,
    warn_if_lines_lack_pdr,
)
from tengri.observation import LineFluxData, LineList, LineRatioData
from tengri.observation.line_list import PDR_SENSITIVE_LINES

pytestmark = pytest.mark.contract

_RTOL = 1.5e-3
_HALPHA_AA = 6564.61
_OIII_5007_AA = 5008.24


def _pdr(caught):
    return [w for w in caught if issubclass(w.category, PDRLineWarning)]


def _recorded(call, *args):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call(*args)
    return result, _pdr(caught)


def _cue_catalog_wave(name: str, model) -> float:
    """The catalog wavelength [Angstrom] of the Cue line that stands for ``name``."""
    catalog = _published_line_wavelengths_static(model, model._nebular_backend)
    return float(catalog[np.argmin(np.abs(catalog / PDR_SENSITIVE_LINES[name] - 1.0))])


def _recipe():
    return dict(recipes.star_forming_photometry(), redshift=Fixed(0.1))


def _observation(waves, names):
    n = len(names)
    lines = LineFluxData(
        names=tuple(names),
        fluxes=jnp.full((n,), 1e-16),
        errors=jnp.full((n,), 1e-17),
        wavelengths=jnp.asarray(waves),
    )
    return Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"]), line_fluxes=lines)


@pytest.fixture(scope="module")
def cue_model(synthetic_ssp_wide):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(ssp_data=synthetic_ssp_wide, observation=None, **_recipe())


@pytest.fixture(scope="module")
def params(cue_model):
    return cue_model.spec.sample(jax.random.PRNGKey(3995))


def test_warning_is_an_advisory():
    assert issubclass(PDRLineWarning, AdvisoryWarning)


def test_cii_with_cue_warns_and_names_the_line(cue_model, params):
    targets = np.array([_cue_catalog_wave("CII_158", cue_model)])
    _, hits = _recorded(lambda: cue_model.predict_line_fluxes(params, target_wavelengths=targets))
    assert len(hits) == 1
    message = str(hits[0].message)
    assert "CII_158" in message
    assert "ionized gas only" in message
    assert "lower limit" in message


def test_halpha_and_oiii_do_not_warn(cue_model, params):
    targets = np.array([_HALPHA_AA, _OIII_5007_AA])
    _, hits = _recorded(lambda: cue_model.predict_line_fluxes(params, target_wavelengths=targets))
    assert hits == []


def test_no_targets_does_not_warn(cue_model, params):
    _, hits = _recorded(lambda: cue_model.predict_line_fluxes(params, target_wavelengths=None))
    assert hits == []


def test_line_ratios_with_cii_warn(cue_model, params):
    data = LineRatioData(
        numerators=("CII_158",),
        denominators=("Hbeta",),
        ratios=jnp.array([1.0]),
        errors=jnp.array([0.1]),
        numerator_waves=jnp.array([_cue_catalog_wave("CII_158", cue_model)]),
        denominator_waves=jnp.array([4862.68]),
    )
    _, hits = _recorded(lambda: cue_model.predict_line_ratios(params, data))
    assert len(hits) == 1
    assert "CII_158" in str(hits[0].message)


def test_returned_fluxes_equal_those_with_the_warning_filtered_out(cue_model, params):
    targets = np.array([_cue_catalog_wave("CII_158", cue_model), _HALPHA_AA])
    warned, hits = _recorded(
        lambda: cue_model.predict_line_fluxes(params, target_wavelengths=targets)
    )
    assert len(hits) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PDRLineWarning)
        quiet = cue_model.predict_line_fluxes(params, target_wavelengths=targets)
    assert np.all(np.isfinite(np.asarray(warned)))
    np.testing.assert_array_equal(np.asarray(warned), np.asarray(quiet))


def test_traced_targets_neither_warn_nor_raise(cue_model, params):
    targets = jnp.array([_cue_catalog_wave("CII_158", cue_model), _HALPHA_AA])
    fluxes, hits = _recorded(
        lambda: jax.jit(lambda t: cue_model.predict_line_fluxes(params, target_wavelengths=t))(
            targets
        )
    )
    assert hits == []
    assert np.all(np.isfinite(np.asarray(fluxes)))


def test_build_with_cii_warns_exactly_once(cue_model, synthetic_ssp_wide):
    waves = [_cue_catalog_wave("CII_158", cue_model), _HALPHA_AA]
    obs = _observation(waves, ["CII_158", "Halpha"])
    model, hits = _recorded(
        lambda: SEDModel.build(ssp_data=synthetic_ssp_wide, observation=obs, **_recipe())
    )
    assert len(hits) == 1
    assert "CII_158" in str(hits[0].message)
    assert "Halpha" not in str(hits[0].message)
    assert model.observation is obs


def test_build_with_a_line_table_warns_exactly_once(cue_model, synthetic_ssp_wide):
    """The table builders call ``predict_line_fluxes`` with the [C II] target and stay silent."""
    waves = np.array([_cue_catalog_wave("CII_158", cue_model), _HALPHA_AA])
    obs = _observation(waves, ["CII_158", "Halpha"])
    model, hits = _recorded(
        lambda: SEDModel.build(
            ssp_data=synthetic_ssp_wide,
            observation=obs,
            **{**_recipe(), "approx": FeaturePrecomp()},
        )
    )
    assert model._approx_config_feature is not None
    assert len(hits) == 1
    params = model.spec.sample(jax.random.PRNGKey(2))
    _, later = _recorded(lambda: model.predict_line_fluxes(params, target_wavelengths=waves))
    assert later == []


def test_build_with_cii_ratio_warns_exactly_once(cue_model, synthetic_ssp_wide):
    data = LineRatioData(
        numerators=("CII_158",),
        denominators=("Hbeta",),
        ratios=jnp.array([1.0]),
        errors=jnp.array([0.1]),
        numerator_waves=jnp.array([_cue_catalog_wave("CII_158", cue_model)]),
        denominator_waves=jnp.array([4862.68]),
    )
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"]), line_ratios=data)
    _, hits = _recorded(
        lambda: SEDModel.build(ssp_data=synthetic_ssp_wide, observation=obs, **_recipe())
    )
    assert len(hits) == 1


def test_build_without_pdr_lines_does_not_warn(cue_model, synthetic_ssp_wide):
    obs = _observation([_HALPHA_AA, _OIII_5007_AA], ["Halpha", "OIII_5007"])
    _, hits = _recorded(
        lambda: SEDModel.build(ssp_data=synthetic_ssp_wide, observation=obs, **_recipe())
    )
    assert hits == []


def test_evaluating_the_built_model_does_not_warn_again(cue_model, synthetic_ssp_wide):
    waves = np.array([_cue_catalog_wave("CII_158", cue_model), _HALPHA_AA])
    obs = _observation(waves, ["CII_158", "Halpha"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SEDModel.build(ssp_data=synthetic_ssp_wide, observation=obs, **_recipe())
        clone = model.with_approx(None)
    params = model.spec.sample(jax.random.PRNGKey(1))
    data = LineRatioData(
        numerators=("CII_158",),
        denominators=("Halpha",),
        ratios=jnp.array([1.0]),
        errors=jnp.array([0.1]),
        numerator_waves=jnp.asarray(waves[:1]),
        denominator_waves=jnp.asarray(waves[1:]),
    )

    def evaluate():
        out = []
        for m in (model, clone):
            state = m.predict_state(params)
            out.append(
                m.predict_line_fluxes(
                    params, target_wavelengths=obs.line_fluxes.wavelengths, state=state
                )
            )
            out.append(m.predict_line_ratios(params, data, state=state))
        return out

    _, hits = _recorded(evaluate)
    assert hits == []


def test_table_builder_calls_do_not_warn(cue_model, params):
    targets = np.array([_cue_catalog_wave("CII_158", cue_model)])
    _, hits = _recorded(
        lambda: cue_model.predict_line_fluxes(
            params, target_wavelengths=targets, redden=False, params_are_resolved=True
        )
    )
    assert hits == []


def test_helper_is_silent_without_a_line_publishing_backend():
    model = SimpleNamespace(_nebular_backend=SimpleNamespace())
    waves = np.array(list(PDR_SENSITIVE_LINES.values()))
    _, hits = _recorded(lambda: warn_if_lines_lack_pdr(model, waves))
    assert hits == []


def test_helper_matches_every_listed_line_within_the_velocity_window():
    backend = SimpleNamespace(predict_nebular_line_luminosities=None)
    model = SimpleNamespace(_nebular_backend=backend)
    for name, wave in PDR_SENSITIVE_LINES.items():
        _, inside = _recorded(warn_if_lines_lack_pdr, model, np.array([wave * 1.001]))
        _, outside = _recorded(warn_if_lines_lack_pdr, model, np.array([wave * 1.002]))
        assert len(inside) == 1, name
        assert name in str(inside[0].message)
        assert outside == [], name


# ── every registered backend ───────────────────────────────────────────────────────────────

#: Backends whose model builds on the FSPS grid: the sweep calls the helper on the real model.
_BUILT = {
    "cue": {"type": "cue", "ionizing_combine": "per_age"},
    "gutkin16": {"type": "gutkin16"},
    "cb19": {"type": "cb19"},
}


def _standalone_backends():
    """Backends constructed directly: their model build is refused or needs another SSP.

    ``baked_in`` needs a with-nebular-emission SSP and publishes no catalog. ``mappings``
    builds as a model only on a complete grid file, and this checkout's file is refused
    (51% NaN), so the backend is constructed without the model and the helper reads it
    through a stand-in model.
    """
    from tengri.components.nebular.baked_in import BakedInBackend
    from tengri.components.nebular.mappings_photo import MappingsPhotoStellarBackend

    return {
        "baked_in": BakedInBackend(ionizing_source_warning="suppress"),
        "mappings": MappingsPhotoStellarBackend(ionizing_source_warning="suppress"),
    }


#: Registered backends the sweep cannot read here, with the reason.
_UNREADABLE = {"cloudy_grid": "needs data/cloudy_grid_<iso>.h5, which this checkout does not ship"}


def test_sweep_accounts_for_every_registered_backend():
    assert set(nebular_backend_classes()) == set(_BUILT) | {"baked_in", "mappings"} | set(
        _UNREADABLE
    )


def test_every_backend_whose_catalog_has_a_pdr_line_warns(ssp_data_fsps):
    models = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, neb in _BUILT.items():
            models[name] = SEDModel.build(
                ssp_data=ssp_data_fsps,
                observation=Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"])),
                neb=neb,
                redshift=Fixed(0.1),
                sfh={"type": ["dpl", "field"], "all_params": FREE},
            )
        for name, backend in _standalone_backends().items():
            models[name] = SimpleNamespace(
                spec=SimpleNamespace(cue_full_catalog=True), _nebular_backend=backend
            )

    covered, silent = [], []
    for name, model in models.items():
        backend = model._nebular_backend
        if not hasattr(backend, "predict_nebular_line_luminosities"):
            every_line = np.array(list(PDR_SENSITIVE_LINES.values()))
            _, hits = _recorded(warn_if_lines_lack_pdr, model, every_line)
            assert hits == [], f"{name} publishes no lines and must not warn"
            silent.append(name)
            continue
        catalog = static_line_wavelengths(backend, True)
        held = [
            line
            for line, wave in PDR_SENSITIVE_LINES.items()
            if np.min(np.abs(catalog / wave - 1.0)) < _RTOL
        ]
        _, hits = _recorded(warn_if_lines_lack_pdr, model, catalog)
        if held:
            assert len(hits) == 1, f"{name} catalog holds {held} and did not warn"
            assert all(line in str(hits[0].message) for line in held), name
            covered.append(name)
        else:
            assert hits == [], f"{name} catalog holds no PDR line and warned"
            silent.append(name)

    assert covered, "the sweep covered no backend"
    assert "cue" in covered
    assert set(covered) | set(silent) == set(models)


def test_declaring_one_line_does_not_silence_another(cue_model, synthetic_ssp_wide):
    """A model built with [C II] still warns on an explicit [O I] 63 query, and names only it."""
    cii, oi = (_cue_catalog_wave(name, cue_model) for name in ("CII_158", "OI_63"))
    obs = _observation([cii, _HALPHA_AA], ["CII_158", "Halpha"])
    model, _ = _recorded(
        lambda: SEDModel.build(ssp_data=synthetic_ssp_wide, observation=obs, **_recipe())
    )
    params = model.spec.sample(jax.random.PRNGKey(4))
    targets = np.array([cii, oi])
    _, hits = _recorded(lambda: model.predict_line_fluxes(params, target_wavelengths=targets))
    assert len(hits) == 1
    assert "OI_63" in str(hits[0].message)
    assert "CII_158" not in str(hits[0].message)


def test_lines_declared_by_name_warn_at_build(cue_model, synthetic_ssp_wide):
    """``Observation(lines=LineList)``, whose values come later through ``Data``, warns too."""
    wave = _cue_catalog_wave("CII_158", cue_model)
    lines = LineList._from_line_tuples([("CII_158", wave, "C2", False, False, False, "fir")])
    obs = Observation(photometry=Photometry.from_names(["sdss_g", "sdss_r"]), lines=lines)
    _, hits = _recorded(
        lambda: SEDModel.build(ssp_data=synthetic_ssp_wide, observation=obs, **_recipe())
    )
    assert len(hits) == 1
    assert "CII_158" in str(hits[0].message)


def test_a_model_attribute_does_not_switch_the_warning_off(cue_model, params, monkeypatch):
    """The ``_has_pdr_lines`` escape hatch was deleted (Refs #3547): no backend set it."""
    targets = np.array([_cue_catalog_wave("CII_158", cue_model), _HALPHA_AA])
    monkeypatch.setattr(cue_model, "_has_pdr_lines", True, raising=False)
    _, hits = _recorded(lambda: cue_model.predict_line_fluxes(params, target_wavelengths=targets))
    assert len(hits) == 1
