# SPDX-License-Identifier: BSD-3-Clause
"""The one width/offset lookup for lines a model renders: ``line_kinematics_at``.

The observation's kinematic groups are the single source of an emission line's width and
velocity offset. Lines the model renders (the nebular backend's catalog, for the forward
spectrum and the band tables) take the group of the spectroscopic catalog line they are,
matched by rest wavelength at build with the one matcher; every other line, and every line of
a photometry-only observation, takes the default group. These tests pin the membership rule
on the real line catalogs, its refusals, its independence of redshift, its use under ``jit``,
the declaration of the default pair whenever lines are rendered, and its default values.
"""

from __future__ import annotations

import dataclasses
import functools
from types import SimpleNamespace
from unittest import mock

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import Fixed, LineTreatment, Observation, Photometry, Spectroscopy, Uniform
from tengri.observation.eline_marginalization import (
    _match_to_catalog,
    kinematic_membership,
    line_kinematics_at,
)
from tengri.observation.line_list import LineList
from tests._data_skip import requires_cue_weights
from tests._jit_parity import _noise_floor
from tests.contract import _line_kinematics_cases as cases

pytestmark = pytest.mark.contract

#: Rendered lines (rest vacuum, Angstrom): H-beta, [O III] 5008, H-alpha, [N II] 6585.
_RENDERED = np.array([4862.69, 5008.24, 6564.61, 6585.27])
_PARAMS = {
    "eline_sigma_kms": 80.0,
    "eline_delta_v_kms": 10.0,
    "eline_sigma_kms_broad": 1500.0,
    "eline_delta_v_kms_broad": 300.0,
}


def _observation(catalog):
    """An observation stand-in whose spectroscopy carries a real, grouped catalog."""
    return SimpleNamespace(
        spectroscopy=object(), line_treatment=SimpleNamespace(effective_catalog=catalog)
    )


def _grouped(base, groups):
    return _observation(base.with_kinematics(groups))


def _at(wave):
    return np.array([wave])


def test_photometry_only_puts_every_rendered_line_in_the_default_group():
    for observation in (None, SimpleNamespace(spectroscopy=None, line_treatment=None)):
        sigma, dv = line_kinematics_at(_PARAMS, {}, observation, _RENDERED)
        np.testing.assert_array_equal(np.asarray(sigma), np.full(4, 80.0))
        np.testing.assert_array_equal(np.asarray(dv), np.full(4, 10.0))


def test_a_rendered_line_takes_its_catalog_lines_group():
    obs = _grouped(LineList.default_optical(), {"broad": {"lines": ["Halpha"]}})
    sigma, dv = line_kinematics_at(_PARAMS, {}, obs, _RENDERED)
    np.testing.assert_array_equal(np.asarray(sigma), [80.0, 80.0, 1500.0, 80.0])
    np.testing.assert_array_equal(np.asarray(dv), [10.0, 10.0, 300.0, 10.0])


def test_fixed_values_are_read_when_not_sampled():
    obs = _grouped(LineList.default_optical(), {"broad": {"lines": ["Halpha"]}})
    sigma, _ = line_kinematics_at({}, {"eline_sigma_kms_broad": 900.0}, obs, _RENDERED)
    np.testing.assert_array_equal(np.asarray(sigma), [100.0, 100.0, 900.0, 100.0])


def test_a_name_in_neither_mapping_reads_the_declared_default():
    """A params dict without the pair reads the declared 100 km/s and 0 offset, not delta lines."""
    from tengri.components.nebular._params import ELINE_PARAMS
    from tengri.protocols.component import declared_default

    obs = _grouped(LineList.default_optical(), {"broad": {"lines": ["Halpha"]}})
    sigma, dv = line_kinematics_at({}, {}, obs, _RENDERED)
    want = declared_default(ELINE_PARAMS, "eline_sigma_kms")
    assert want == 100.0
    np.testing.assert_array_equal(np.asarray(sigma), np.full(4, want))
    np.testing.assert_array_equal(np.asarray(dv), np.zeros(4))


def test_added_components_are_never_rendered():
    """'<line>__<group>' columns are spectrum-side only: the rendered H-alpha stays default."""
    obs = _grouped(LineList.default_optical(), {"broad": {"lines": ["Halpha"], "add": True}})
    assert "Halpha__broad" in obs.line_treatment.effective_catalog.names
    np.testing.assert_array_equal(kinematic_membership(obs, _RENDERED).index, [0, 0, 0, 0])


# ---- ambiguity: the real HeI 3889 / H8 pair, 0.41 A apart ----------------------------------

_HEI, _H8 = 3889.74, 3890.15


@pytest.mark.parametrize(
    ("groups", "expected"),
    [
        ({}, [0, 0]),  # one group: not ambiguous
        ({"a": {"lines": ["HeI_3889"]}, "b": {"lines": ["H8"]}}, [1, 2]),  # the nearer wins
    ],
)
def test_the_real_near_pair_resolves_to_the_nearest_line(groups, expected):
    """The default catalog carries HeI 3889 and H8, 0.41 A apart, and Cue renders both."""
    catalog = LineList.default_optical()
    assert {"HeI_3889", "H8"} <= set(catalog.names)
    obs = _grouped(catalog, groups) if groups else _observation(catalog)
    np.testing.assert_array_equal(kinematic_membership(obs, np.array([_HEI, _H8])).index, expected)


def test_real_rendered_catalog_resolves_against_the_default_catalog():
    """The full Cue catalog (HeI 3889 and H8 both rendered) matches the real catalog."""
    waves = _cue_rendered_waves()
    assert {_HEI, _H8} <= {round(float(w), 2) for w in waves}
    obs = _grouped(
        LineList.default_optical(), {"a": {"lines": ["HeI_3889"]}, "b": {"lines": ["H8"]}}
    )
    index = kinematic_membership(obs, waves).index
    assert index[np.isclose(waves, _HEI, atol=0.01)][0] == 1
    assert index[np.isclose(waves, _H8, atol=0.01)][0] == 2


def _tie_catalog():
    catalog = LineList.from_names(["HeI_3889", "H8"])
    return dataclasses.replace(catalog, wavelengths=jnp.array([1000.0, 1001.0]))


def _declaring(obs, waves):
    """``obs`` plus a declared line-flux target list at ``waves`` (static, build-time)."""
    return SimpleNamespace(
        line_treatment=obs.line_treatment,
        line_fluxes=SimpleNamespace(wavelengths=np.asarray(waves, dtype=float)),
    )


def test_an_undeclared_exact_tie_between_two_groups_is_marked_not_refused():
    obs = _grouped(_tie_catalog(), {"a": {"lines": ["HeI_3889"]}, "b": {"lines": ["H8"]}})
    membership = kinematic_membership(obs, _at(1000.5))
    assert membership.ambiguous[0]
    assert membership.index[0] == 0
    # An exact tie inside one group is no conflict.
    same = _grouped(_tie_catalog(), {"a": {"lines": ["HeI_3889", "H8"]}})
    assert kinematic_membership(same, _at(1000.5)).index[0] == 1
    assert not kinematic_membership(same, _at(1000.5)).ambiguous[0]


def test_a_declared_target_on_an_exact_tie_is_refused_by_name():
    obs = _grouped(_tie_catalog(), {"a": {"lines": ["HeI_3889"]}, "b": {"lines": ["H8"]}})
    with pytest.raises(ValueError, match=r"1000\.50 A is equally near"):
        kinematic_membership(_declaring(obs, [1000.5]), _at(1000.5))
    # The same tie, rendered but not declared as a target, builds and predicts.
    assert kinematic_membership(_declaring(obs, [5000.0]), _at(1000.5)).ambiguous[0]


def test_an_empty_catalog_puts_every_line_in_the_default_group():
    obs = _observation(LineList.from_names([]))
    np.testing.assert_array_equal(kinematic_membership(obs, _RENDERED).index, [0, 0, 0, 0])


# ---- blended multiplets -------------------------------------------------------------------

_CIV_BLEND = 1549.48  # the blended entry of the optical catalog and of CB_19


def test_a_rendered_blend_takes_the_group_of_its_resolved_components():
    catalog = LineList.default_uv()
    obs = _grouped(catalog, {"broad": {"lines": ["CIV_1548", "CIV_1551"]}})
    index = kinematic_membership(obs, np.array([_CIV_BLEND, 1396.76, 3000.0, 1640.42])).index
    np.testing.assert_array_equal(index, [1, 0, 0, 0])
    obs = _grouped(catalog, {"broad": {"lines": ["SiIV_1394", "SiIV_1403"]}})
    assert kinematic_membership(obs, _at(1396.76)).index[0] == 1  # Si IV's blended row


def test_a_blend_across_two_groups_is_marked_and_refused_only_when_declared():
    obs = _grouped(LineList.default_uv(), {"broad": {"lines": ["CIV_1548"]}})
    assert kinematic_membership(obs, _at(_CIV_BLEND)).ambiguous[0]
    with pytest.raises(ValueError, match="multiplet"):
        kinematic_membership(_declaring(obs, [_CIV_BLEND]), _at(_CIV_BLEND))


def test_lines_beside_a_multiplet_but_outside_its_span_stay_default():
    """H14 and H13 flank [O II] 3727 but are not [O II]; only the multiplet's span counts."""
    catalog = LineList.from_names(["OII_3726", "OII_3729"])
    obs = _grouped(catalog, {"outflow": {"lines": ["OII_3726", "OII_3729"]}})
    index = kinematic_membership(obs, np.array([3723.00, 3735.43, 3728.0])).index
    np.testing.assert_array_equal(index, [0, 0, 1])


def test_a_neighbor_of_a_singlet_catalog_row_is_not_captured():
    """[Ne III] 3968 is no blend: HeI 3964.73 and H-epsilon 3971.20 keep the default group."""
    obs = _grouped(LineList.from_names(["NeIII_3968"]), {"wind": {"lines": ["NeIII_3968"]}})
    index = kinematic_membership(obs, np.array([3964.73, 3971.20, 3968.59])).index
    np.testing.assert_array_equal(index, [0, 0, 1])


def test_resolved_rendered_components_take_the_group_of_a_catalog_blend():
    """Cue renders C IV as 1548.19 and 1550.77; the optical catalog carries one 1549.48 entry."""
    waves = _cue_rendered_waves()
    civ = np.isclose(waves, 1548.19, atol=0.01) | np.isclose(waves, 1550.77, atol=0.01)
    assert civ.sum() == 2
    obs = _grouped(LineList.default_optical(), {"broad": {"lines": ["CIV_1549"]}})
    index = kinematic_membership(obs, waves).index
    np.testing.assert_array_equal(index[civ], [1, 1])
    assert index[~civ].max() == 0


# ---- jit, matcher, snap ---------------------------------------------------------------------


def test_jit_traces_only_parameter_values():
    """Under jit the membership is static; a traced wavelength array is refused."""
    obs = _grouped(LineList.default_optical(), {"broad": {"lines": ["Halpha"]}})
    fn = jax.jit(lambda p: line_kinematics_at(p, {}, obs, _RENDERED))
    sigma, _ = fn({k: jnp.asarray(v) for k, v in _PARAMS.items()})
    np.testing.assert_array_equal(np.asarray(sigma), [80.0, 80.0, 1500.0, 80.0])
    grad = jax.grad(
        lambda s: jnp.sum(
            line_kinematics_at({**_PARAMS, "eline_sigma_kms_broad": s}, {}, obs, _RENDERED)[0]
        )
    )(1500.0)
    assert float(grad) == 1.0
    with pytest.raises(jax.errors.TracerArrayConversionError):
        jax.jit(lambda w: line_kinematics_at(_PARAMS, {}, obs, w))(jnp.asarray(_RENDERED))


def test_the_line_index_lookup_runs_under_jit():
    """``_matched_line_indices`` matches traced catalog wavelengths inside a jitted function."""
    from tengri.utils.sed_quantities import _matched_line_indices

    def keep(catalog):
        return jnp.stack(_matched_line_indices(catalog, (5008.24, 4000.0))[1])

    kept = jax.jit(keep)(jnp.array([4862.69, 5008.24, 6564.61]))
    np.testing.assert_array_equal(np.asarray(kept), [True, False])


@requires_cue_weights
def test_the_nebular_catalog_snap_goes_through_the_shared_matcher():
    from tengri.forward.properties import _published_line_wavelengths_static
    from tengri.forward.sed_model import _snap_to_nebular_catalog

    model = _photometry_model()
    with mock.patch(
        "tengri.observation.eline_marginalization._match_to_catalog", wraps=_match_to_catalog
    ) as matcher:
        snapped = np.asarray(_snap_to_nebular_catalog(model, np.array([6564.5, 4000.0])))
    assert matcher.call_count == 1
    # The matcher reads the backend's published catalog; H-alpha is its entry nearest 6564.61.
    catalog = np.asarray(_published_line_wavelengths_static(model, model._nebular_backend))
    halpha = catalog[np.argmin(np.abs(catalog - 6564.61))]
    assert abs(halpha - 6564.61) < 0.01, halpha
    assert snapped[0] == halpha
    assert snapped[1] == 4000.0


# ---- real models -----------------------------------------------------------------------------


@functools.cache
def _cue_rendered_waves():
    model = cases.photometry_model_full_catalog()
    return np.asarray(model.predict_state({}).derived["line_waves"])


@functools.cache
def _photometry_model():
    return cases.photometry_model()


@requires_cue_weights
def test_membership_does_not_depend_on_the_redshift():
    """Two real models at different redshifts render the same rest lines, so the same groups."""
    memberships = []
    for z in (0.1, 1.5):
        spectroscopy = Spectroscopy(wave_obs=jnp.linspace(4500.0, 7500.0, 50), resolution=1500.0)
        model = cases.build(
            Observation(
                spectroscopy=spectroscopy,
                line_treatment=LineTreatment(
                    mode="marginalized",
                    prior_sigma=1.0e-14,
                    kinematics={"broad": {"lines": ["Halpha"]}},
                ),
            ),
            redshift=Fixed(z),
        )
        waves = np.asarray(model.predict_state({}).derived["line_waves"])
        memberships.append(kinematic_membership(model.observation, waves))
    assert memberships[0].groups == memberships[1].groups == ("", "broad")
    np.testing.assert_array_equal(memberships[0].index, memberships[1].index)
    assert memberships[0].index.max() == 1


def test_observation_cache_key_sees_group_membership():
    def key(lines):
        spectroscopy = Spectroscopy(wave_obs=jnp.linspace(4500.0, 7500.0, 50), resolution=1500.0)
        return Observation(
            spectroscopy=spectroscopy,
            line_treatment=LineTreatment(
                mode="marginalized", prior_sigma=1.0e-14, kinematics={"broad": {"lines": lines}}
            ),
        ).cache_key()

    assert key(["Halpha"]) != key(["Hbeta"])
    assert key(["Halpha"]) == key(["Halpha"])


# ---- declaration -------------------------------------------------------------------------------

_PAIR = ("eline_sigma_kms", "eline_delta_v_kms")
_RENDERING = ("cue", "cloudy", "cb19", "gutkin16", "mappings")
_NOT_RENDERING = ("ssp", "off", "none", "mappings_agn")


def _declared(mode):
    from tengri.parameters._builders import _build_param_registry

    registry, _ = _build_param_registry(["delayed"], nebular=mode)
    return set(registry)


@pytest.mark.parametrize("mode", _RENDERING)
def test_the_pair_is_declared_for_every_line_rendering_backend(mode):
    from tengri.components.nebular._models import nebular_mode_renders_lines

    assert nebular_mode_renders_lines(mode)
    declared = _declared(mode)
    assert set(_PAIR) <= declared
    assert "eline_aperture_frac" not in declared  # read only by a spectrum that fits lines


@pytest.mark.parametrize("mode", _NOT_RENDERING)
def test_the_pair_is_absent_when_no_lines_are_rendered(mode):
    from tengri.components.nebular._models import nebular_mode_renders_lines

    assert not nebular_mode_renders_lines(mode)
    assert not set(_PAIR) & _declared(mode)


@requires_cue_weights
def test_a_cue_photometry_model_declares_the_pair_fixed():
    from tengri.components.nebular._params import ELINE_PARAMS

    defaults = {d.name: float(d.prior.value) for d in ELINE_PARAMS}
    model = _photometry_model()
    fixed = dict(model.spec.get_fixed_values())
    for name in _PAIR:
        assert name not in model.spec.free_params, name
        assert float(fixed[name]) == defaults[name], name


@requires_cue_weights
def test_the_default_width_may_be_freed_on_a_photometry_model():
    """The forward model reads the pair wherever lines are rendered, so a free width is a fit."""
    observation = Observation(photometry=Photometry.from_names(["sdss_r"]))
    model = cases.build(observation, eline_sigma_kms=Uniform(0.0, 500.0))
    assert "eline_sigma_kms" in model.spec.free_params


# ---- the default pair's values ------------------------------------------------------------


@requires_cue_weights
@pytest.mark.parametrize("name", list(cases.CASES))
def test_the_default_pair_outputs_equal_the_golden(name):
    """Outputs and free parameters equal the golden captured at the default width of 100 km/s.

    Exact on the platform, jax version and CPU that captured it (a golden that records no CPU
    is compared exactly on its platform and jax version). Elsewhere the XLA build or the
    instructions it picks differ (#3632), and a full Cue forward pass (a neural-network
    emulator and a marginalized-line solve) carries accumulated last-bit differences, so the
    values are compared at rtol 1e-9 with a floor derived from the stored values.

    The spectrum golden was re-captured for #3500 (the instrument kernel on the ln-lambda
    lattice): it moved by 1.7e-2 of peak in the wing of H-alpha. Against an independent
    convolution of the nebular SED the lattice is within 1.3e-5 of the line peak and the
    earlier model-grid kernel 2.0e-2.
    """
    golden, stored = cases.load_golden(name)
    record, fresh = cases.capture(name)
    assert record["free_params"] == golden["free_params"]
    for key, want in stored.items():
        if record["environment"] == golden["environment"] and golden.get("cpu") in (
            None,
            record["cpu"],
        ):
            assert np.array_equal(fresh[key], want), key
        else:
            chex.assert_trees_all_close(fresh[key], want, rtol=1e-9, atol=_noise_floor(want))


# ---- ambiguity is recorded, and every declared-target path refuses by name -----------------


def test_an_undeclared_ambiguous_rendered_line_is_recorded_with_its_groups():
    from tengri.forward.sed_model import SEDModel

    obs = _grouped(_tie_catalog(), {"a": {"lines": ["HeI_3889"]}, "b": {"lines": ["H8"]}})
    recorded = []
    fake = SimpleNamespace(
        observation=obs,
        _nebular_backend=object(),
        record_decline=lambda name, slot, reason: recorded.append((name, slot, reason)),
    )
    with mock.patch(
        "tengri.forward.properties._published_line_wavelengths_static",
        return_value=np.array([1000.5]),
    ):
        SEDModel._record_ambiguous_kinematic_groups(fake)
    assert len(recorded) == 1
    name, slot, reason = recorded[0]
    assert (name, slot) == ("lines", "ambiguous_kinematic_group")
    assert "1000.50 A" in reason and "'a'" in reason and "'b'" in reason


def test_an_unambiguous_catalog_records_nothing():
    from tengri.forward.sed_model import SEDModel

    obs = _grouped(_tie_catalog(), {"a": {"lines": ["HeI_3889", "H8"]}})
    recorded = []
    fake = SimpleNamespace(
        observation=obs,
        _nebular_backend=object(),
        record_decline=lambda *args: recorded.append(args),
    )
    with mock.patch(
        "tengri.forward.properties._published_line_wavelengths_static",
        return_value=np.array([1000.5]),
    ):
        assert SEDModel._record_ambiguous_kinematic_groups(fake) is None
    assert recorded == []


def test_a_data_term_override_target_on_a_tie_is_refused_by_name():
    from tengri.inference.data_term import _add_observation_channels

    obs = _grouped(_tie_catalog(), {"a": {"lines": ["HeI_3889"]}, "b": {"lines": ["H8"]}})
    override = SimpleNamespace(
        fluxes=np.array([1.0]),
        errors=np.array([0.1]),
        wavelengths=np.array([1000.5]),
        limit_mask=None,
    )
    with pytest.raises(ValueError, match=r"1000\.50 A has no unique kinematic group"):
        _add_observation_channels({}, obs, None, override, None)


def test_a_mass_profile_schema_target_on_a_tie_is_refused_by_name():
    from tengri.inference.mass_profile import _line_flux_schema

    obs = _grouped(_tie_catalog(), {"a": {"lines": ["HeI_3889"]}, "b": {"lines": ["H8"]}})
    fitter = SimpleNamespace(
        model=SimpleNamespace(observation=obs),
        _fits_line_fluxes=lambda model: True,
        _resolved_line_fluxes=lambda: SimpleNamespace(wavelengths=np.array([1000.5])),
    )
    with pytest.raises(ValueError, match=r"1000\.50 A has no unique kinematic group"):
        _line_flux_schema(fitter)
