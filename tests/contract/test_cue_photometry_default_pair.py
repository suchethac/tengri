# SPDX-License-Identifier: BSD-3-Clause
"""Contract: ``approx="auto"`` photometry fits of a Cue model take the pair (#2377 follow-up).

Owner decision (2026-11-06): ``(WavePrecomp, FeaturePrecomp)`` is the default
approximation for Cue photometry fits. Without dust it already was (#1596). With
dust the resolvers checked ``fast_nebular_can_engage`` on the RAW model, where the
dust energy-balance LUT does not exist until ``WavePrecomp`` is attached, so a dusty
Cue fit silently kept ``WavePrecomp`` alone. The grid serves the dusty photometry
once the clone carries ``WavePrecomp``, measured at 60.8 MFLOP / 4.0 ms against
7.5 MFLOP / 1.4 ms for the pair on five bands.

The table pinned here, for the single-galaxy ``Fitter`` and the batch resolver:

* dusty Cue photometry, fixed or free redshift, under ``"auto"`` -> pair;
* no-dust Cue photometry -> pair (unchanged);
* a free nebular parameter the grid bakes (``gas_logn``) -> ``WavePrecomp`` only;
* a non-Cue backend (``gutkin16``) -> ``WavePrecomp`` only, although the same
  predicate on its WavePrecomp clone is True: the Cue gate is load-bearing;
* explicit ``approx=None`` -> exact, explicit ``approx=WavePrecomp()`` -> respected;
* spectroscopy and joint fits -> as before (no pair).
"""

import warnings

import numpy as np
import pytest

pytestmark = pytest.mark.contract

_BARE = "data/fsps_prsc_miles_chabrier.h5"
_BANDS = ["galex_nuv", "des_g", "des_r", "des_i", "des_z", "wise_w1"]


def _require():
    from pathlib import Path

    if not Path(_BARE).is_file():
        pytest.skip(f"missing {_BARE}")


@pytest.fixture(scope="module")
def ssp():
    _require()
    from tengri import load_ssp_data

    return load_ssp_data(_BARE)


@pytest.fixture(scope="module")
def data():
    fnu = np.array([2.0e-6, 4.0e-6, 6.0e-6, 8.0e-6, 1.0e-5, 1.5e-5])
    return fnu, 0.1 * fnu


@pytest.fixture(scope="module")
def built(ssp):
    """Memo of the default Cue model per (dust, ir, free_z, build-time WavePrecomp).

    ``approx`` is its own key for each of unset, explicit None and WavePrecomp, so an explicit
    ``approx=None`` is built with that argument rather than reusing the default's object.
    Tests that read the clone memo of their own model, or change the neb or SFH, build fresh.
    """
    from tengri import Uniform, WavePrecomp

    memo = {}

    def get(*, dust=True, ir=True, free_z=False, approx="unset"):
        if isinstance(approx, WavePrecomp):
            mode = "wave"
        elif approx is None:
            mode = "none"
        else:
            mode = "unset"
        key = (dust, ir, free_z, mode)
        if key not in memo:
            z = Uniform(0.1, 0.3) if free_z else None
            kwargs = {} if mode == "unset" else {"approx": approx}
            memo[key] = _build(ssp, _cue(), dust=dust, z=z, ir=ir, **kwargs)
        return memo[key]

    return get


def _dust_groups(dust: bool, ir: bool = True):
    from tengri import DEFAULT, Fixed, Uniform

    if not dust:
        return {"dust_attenuation": {"type": "none"}}
    groups = {
        "dust_attenuation": {
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_bc": Uniform(0.0, 2.0),
            "tau_diff": Uniform(0.0, 2.0),
        },
    }
    if ir:
        groups["dust_emission"] = {"type": "dale2014", "all_params": Fixed(DEFAULT)}
    return groups


def _build(ssp, neb, *, dust=True, z=None, approx="unset", ir=True):
    from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform

    kwargs = dict(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(_BANDS)),
        redshift=Fixed(0.15) if z is None else z,
        sfh={
            "type": "dpl",
            "all_params": Fixed(DEFAULT),
            "log_total_mass": Uniform(8, 12),
        },
        neb=neb,
        **_dust_groups(dust, ir),
    )
    if approx != "unset":
        kwargs["approx"] = approx
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(**kwargs)


def _cue(**extra):
    from tengri import DEFAULT, Fixed, Uniform

    return {
        "type": "cue",
        "ionizing_combine": "composite",
        "all_params": Fixed(DEFAULT),
        "neb_logU": Uniform(-3.5, -2.0),
        **extra,
    }


def _gutkin16():
    from tengri import DEFAULT, Fixed

    return {"type": "gutkin16", "all_params": Fixed(DEFAULT)}


def _pair(state) -> bool:
    return bool(state.wave_precomp and state.feature_precomp)


def _fitter_state(model, data, approx="auto"):
    from tengri.inference import Fitter

    fnu, sigma = data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitter = Fitter(model, data=fnu, noise=sigma, data_type="photometry", approx=approx)
    return fitter.model.approx


def _batch_state(model, data_type="photometry"):
    from tengri.inference.fitter import _resolve_batch_fit_approx

    return _resolve_batch_fit_approx(model, "auto", data_type).approx


# --- single-galaxy Fitter -------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "dust", "free_z", "ir"),
    [
        ("dusty_fixed_z", True, False, True),
        ("dusty_free_z", True, True, True),
        ("dusty_no_ir_fixed_z", True, False, False),
        ("no_dust", False, False, True),
    ],
)
def test_fitter_auto_takes_pair_for_cue_photometry(built, data, label, dust, free_z, ir):
    model = built(dust=dust, ir=ir, free_z=free_z)
    state = _fitter_state(model, data)
    if label == "dusty_free_z":
        assert state.wave_precomp and not state.feature_precomp, label
        decline = model._band_tables["approx"]["feature_precomp"]
        assert "redshift" in decline.reason
    else:
        assert _pair(state), label


def test_fitter_auto_keeps_wave_only_when_grid_bakes_a_free_parameter(ssp, data):
    from tengri import Uniform

    model = _build(ssp, _cue(gas_logn=Uniform(1.0, 3.0)), dust=True)
    state = _fitter_state(model, data)
    assert state.wave_precomp and not state.feature_precomp


def test_fitter_auto_keeps_wave_only_for_non_cue_backend(ssp, data):
    model = _build(ssp, _gutkin16(), dust=True)
    state = _fitter_state(model, data)
    assert state.wave_precomp and not state.feature_precomp


def test_fitter_explicit_none_stays_exact(built, data):
    model = built(dust=True)
    state = _fitter_state(model, data, approx=None)
    assert not state.wave_precomp and not state.feature_precomp


def test_fitter_explicit_wave_precomp_is_respected(built, data):
    from tengri import WavePrecomp

    model = built(approx=WavePrecomp())
    state = _fitter_state(model, data)
    assert state.wave_precomp
    assert _pair(state)  # the ("wave", True, True) row of the table below


# --- batch resolver (PopulationFitter / CatalogFitter / hierarchical) -----------------


def test_batch_auto_takes_pair_for_dusty_cue_photometry(built):
    assert _pair(_batch_state(built(dust=True)))


def test_batch_auto_takes_pair_for_no_dust_cue_photometry(built):
    assert _pair(_batch_state(built(dust=False)))


def test_batch_auto_takes_pair_for_dusty_no_ir_cue_photometry(built):
    assert _pair(_batch_state(built(dust=True, ir=False)))


def test_batch_auto_keeps_wave_only_when_grid_bakes_a_free_parameter(ssp):
    from tengri import Uniform

    model = _build(ssp, _cue(gas_logn=Uniform(1.0, 3.0)), dust=True)
    state = _batch_state(model)
    assert state.wave_precomp and not state.feature_precomp


def test_batch_auto_keeps_wave_only_for_non_cue_backend(ssp):
    model = _build(ssp, _gutkin16(), dust=True)
    state = _batch_state(model)
    assert state.wave_precomp and not state.feature_precomp


def test_batch_spectroscopy_is_unchanged(built):
    state = _batch_state(built(dust=True), data_type="spectroscopy")
    assert not state.feature_precomp


def test_batch_joint_is_unchanged(built):
    state = _batch_state(built(dust=True), data_type="joint")
    assert state.wave_precomp and not state.feature_precomp


def test_batch_explicit_none_stays_exact(built):
    from tengri.inference.fitter import _resolve_batch_fit_approx

    model = built(dust=True)
    resolved = _resolve_batch_fit_approx(model, None, "photometry")
    assert not resolved.approx.wave_precomp and not resolved.approx.feature_precomp


# --- cheap exits before the pair clone -----------------------------------------------
#
# The photometry predicate is answered on the (WavePrecomp, FeaturePrecomp) clone. A
# model the spec already rules out (WG00, a free attenuation-curve shape) must answer
# False without building that clone: measured ~5 s and ~400 MB extra on five bands.


def _dust_model_with(ssp, dust_attenuation, dust_emission=None):
    from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform

    kwargs = dict(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(_BANDS)),
        redshift=Fixed(0.15),
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8, 12)},
        neb=_cue(),
        dust_attenuation=dust_attenuation,
    )
    if dust_emission is not None:
        kwargs["dust_emission"] = dust_emission
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SEDModel.build(**kwargs)


def _wg00_model(ssp):
    from tengri import DEFAULT, Fixed

    return _dust_model_with(ssp, {"type": "wg00", "all_params": Fixed(DEFAULT)})


def _free_shape_model(ssp):
    from tengri import DEFAULT, Fixed, Uniform

    return _dust_model_with(
        ssp,
        {
            "type": "two_component",
            "law": "cardelli",
            "all_params": Fixed(DEFAULT),
            "tau_bc": Uniform(0.0, 2.0),
            "tau_diff": Uniform(0.0, 2.0),
            "Rv": Uniform(2.0, 5.0),
        },
        dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
    )


_EXIT_CASES = [("wg00", _wg00_model), ("free_shape", _free_shape_model)]


class _CloneSpy:
    """Records every clone request of ``fitter._memoized_approx_clone``."""

    def __init__(self, real):
        self.real = real
        self.calls = []

    def __call__(self, model, cfg):
        self.calls.append((model, cfg))
        return self.real(model, cfg)

    def pair_calls(self):
        from tengri.forward.sed_model import FeaturePrecomp

        return [
            (m, c)
            for m, c in self.calls
            if isinstance(c, tuple) and any(isinstance(x, FeaturePrecomp) for x in c)
        ]


@pytest.fixture
def clone_spy(monkeypatch):
    from tengri.inference import fitter as fitmod

    spy = _CloneSpy(fitmod._memoized_approx_clone)
    monkeypatch.setattr(fitmod, "_memoized_approx_clone", spy)
    return spy


def _photometry_fitter(model, data):
    from tengri.inference import Fitter

    fnu, sigma = data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Fitter(model, data=fnu, noise=sigma, data_type="photometry", approx="auto")


@pytest.mark.parametrize(("label", "build"), _EXIT_CASES)
def test_spec_ruled_out_photometry_builds_no_pair_clone(ssp, data, clone_spy, label, build):
    fitter = _photometry_fitter(build(ssp), data)
    assert clone_spy.pair_calls() == [], label
    # WG00 has no band table, so the fit stays exact; a free curve keeps WavePrecomp.
    assert fitter.model.approx.wave_precomp is (label != "wg00")
    assert not fitter.model.approx.feature_precomp


@pytest.mark.parametrize(("label", "build"), _EXIT_CASES)
def test_spec_ruled_out_photometry_retains_no_pair_clone(ssp, data, clone_spy, label, build):
    from tengri.inference import fitter as fitmod

    _photometry_fitter(build(ssp), data)
    for owner, _cfg in clone_spy.calls:
        bucket = fitmod._APPROX_CLONE_CACHE.get(owner, {})
        assert all("FeaturePrecomp" not in repr(key) for key in bucket), label


@pytest.mark.parametrize(("label", "build"), _EXIT_CASES)
def test_cheap_exit_agrees_with_the_clone_answer(ssp, label, build):
    from tengri.config.exceptions import PrecomputeRefusal
    from tengri.forward.sed_model import FeaturePrecomp, WavePrecomp
    from tengri.inference.fitter import _photometry_grid_engages, fast_nebular_can_engage

    model = build(ssp)
    assert _photometry_grid_engages(model) is False, label
    pair = (WavePrecomp(), FeaturePrecomp())
    if label == "wg00":
        with pytest.raises(PrecomputeRefusal, match="wg00"):
            model.with_approx(pair)
        return
    clone = model.with_approx(pair)
    assert fast_nebular_can_engage(clone) is False, label


@pytest.mark.parametrize(
    ("build_approx", "ir", "expect_pair"),
    [
        ("unset", True, True),
        ("unset", False, True),
        ("none", True, True),
        ("none", False, True),
        ("wave", True, True),
        # Observed: an explicit build-time WavePrecomp on a dusty no-IR model is
        # respected, so the auto top-up is refused there (the #3267 known gap, see
        # CLAUDE.md). This pins the observed answer, not a claim that it is right.
        ("wave", False, False),
    ],
)
def test_build_time_approx_under_auto_on_dusty_cue(built, data, build_approx, ir, expect_pair):
    from tengri import WavePrecomp

    approx = {"unset": "unset", "none": None, "wave": WavePrecomp()}[build_approx]
    model = built(dust=True, ir=ir, approx=approx)
    state = _fitter_state(model, data)
    assert _pair(state) is expect_pair
    assert state.wave_precomp


def test_negative_probe_clone_is_not_retained(ssp, monkeypatch):
    """A probe clone that answers False is dropped from the memo, not kept alive."""
    from tengri.inference import fitter as fitmod

    model = _build(ssp, _cue(), dust=True)
    monkeypatch.setattr(fitmod, "fast_nebular_can_engage", lambda _m: False)
    assert fitmod._photometry_grid_engages(model) is False
    bucket = fitmod._APPROX_CLONE_CACHE.get(model, {})
    assert all("FeaturePrecomp" not in repr(key) for key in bucket)


@pytest.mark.parametrize("data_type", ["joint", "spectroscopy"])
def test_spectroscopy_and_joint_never_reach_the_pair_predicate(
    built, data, clone_spy, monkeypatch, data_type
):
    from tengri.inference import Fitter, fitter as fitmod

    seen = []
    real = fitmod._photometry_grid_engages

    def _spy(model):
        seen.append(model)
        return real(model)

    monkeypatch.setattr(fitmod, "_photometry_grid_engages", _spy)
    model = built(dust=True)
    fnu, sigma = data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Fitter(model, data=fnu, noise=sigma, data_type=data_type, approx="auto")
    assert seen == []
    assert clone_spy.pair_calls() == []


# --- a table that refuses the model (#4505) -------------------------------------------


@pytest.mark.parametrize("data_type", ["photometry", "spectroscopy", "joint"])
@pytest.mark.parametrize("lines", [False, True], ids=["bands", "bands+lines"])
@pytest.mark.parametrize("dust", [False, True], ids=["no_dust", "dusty"])
def test_a_free_redshift_on_per_age_cue_falls_back_to_the_wave_path(ssp, dust, lines, data_type):
    """The per-age table refuses a free redshift; ``auto`` then drops the table, not the fit."""
    from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel, Uniform
    from tengri.inference import Fitter
    from tengri.observation.line_flux_data import LineFluxData

    channels = {}
    if lines:
        channels["line_fluxes"] = LineFluxData(
            names=("Halpha", "Hbeta"),
            fluxes=np.full(2, 1e-15),
            errors=np.full(2, 1e-16),
            wavelengths=np.array([6564.61, 4862.71]),
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = SEDModel.build(
            ssp_data=ssp,
            observation=Observation(
                photometry=Photometry.from_names(["des_g", "des_r"]), **channels
            ),
            redshift=Uniform(0.05, 0.2),
            sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
            neb={"type": "cue", "all_params": Fixed(DEFAULT)},
            **_dust_groups(dust, ir=False),
        )
        # Resolved directly: the Fitter defers this step until a run is long enough.
        fitter = Fitter.__new__(Fitter)
        fitter.data_type, fitter._line_flux_override = data_type, None
        resolved = fitter._resolve_fit_approx(model, "auto")

    state = resolved.approx
    assert not state.feature_precomp, "the refused table was attached"
    if data_type != "spectroscopy":
        assert state.wave_precomp, "the refusal took the photometry table away as well"
        # A dusty line fit does not ask for the table yet (#4396), so it has no refusal to record.
        if data_type == "photometry" and not (lines and dust):
            decline = resolved.band_table_decline("approx", "feature_precomp")
            assert decline is not None and "free redshift" in decline.reason
    told = [w for w in caught if "line look-up table could not be enabled" in str(w.message)]
    if lines and not dust:
        assert len(told) == 1, "a line fit that lost its table must say so once"
    elif not lines:
        assert not told, "a photometry-only fit has no line table to warn about"


@pytest.mark.parametrize("lines", [False, True], ids=["dusty_bands", "no_dust_bands+lines"])
def test_a_table_refused_for_any_reason_is_recorded_and_dropped(ssp, monkeypatch, lines):
    """The fallback catches the refusal class, not the free-redshift message."""
    from tengri import DEFAULT, Fixed, Observation, Photometry, SEDModel
    from tengri.config.exceptions import PrecomputeRefusal
    from tengri.forward.sed_model import FeaturePrecomp
    from tengri.inference import Fitter, fitter as fitmod
    from tengri.observation.line_flux_data import LineFluxData

    channels = {}
    if lines:
        channels["line_fluxes"] = LineFluxData(
            names=("Halpha",),
            fluxes=np.array([1e-15]),
            errors=np.array([1e-16]),
            wavelengths=np.array([6564.61]),
        )
    model = SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=Photometry.from_names(["des_g", "des_r"]), **channels),
        redshift=Fixed(0.1),
        sfh={"type": "delayed", "all_params": Fixed(DEFAULT)},
        neb={"type": "cue", "all_params": Fixed(DEFAULT)},
        **_dust_groups(not lines, ir=False),
    )
    clone = fitmod._memoized_approx_clone

    def refuse_the_table(model, cfg):
        if any(isinstance(c, FeaturePrecomp) for c in (cfg if isinstance(cfg, tuple) else (cfg,))):
            raise PrecomputeRefusal("some other limit")
        return clone(model, cfg)

    monkeypatch.setattr(fitmod, "_memoized_approx_clone", refuse_the_table)
    fitter = Fitter.__new__(Fitter)
    fitter.data_type, fitter._line_flux_override = "photometry", None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resolved = fitter._resolve_fit_approx(model, "auto")

    assert resolved.approx.wave_precomp and not resolved.approx.feature_precomp
    assert resolved.band_table_decline("approx", "feature_precomp").reason == "some other limit"
    told = [w for w in caught if "some other limit" in str(w.message)]
    assert len(told) == int(lines)
