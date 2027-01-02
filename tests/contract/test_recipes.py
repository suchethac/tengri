# SPDX-License-Identifier: BSD-3-Clause
"""Contract tests for tengri.recipes.

Three layers, strongest first:

1. **Frozen free-parameter lists** — the exact ``spec.free_params`` each curated
   recipe exposes after ``parse_groups``. Any recipe edit that adds, drops, or
   renames a free parameter fails here and must update the frozen list
   deliberately.
2. **Structure** — one test per recipe asserting the dict grammar it returns
   (component types, fixed values, IGM/approx switches). These document recipe
   intent in a single place per recipe.
3. **Build + predict** — recipes actually build a ``SEDModel`` against the
   session SSP fixtures and produce finite, non-negative photometry from a
   prior draw. This is the layer that catches silently-broken recipes (the
   ``radio=True`` silent-drop class, NaN-producing defaults).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import chex
import jax
import jax.numpy as jnp
import pytest

from tengri import DEFAULT, Fixed, SEDModel, load_ssp, parse_groups, recipes
from tengri.components.nebular import BakedInNebularWarning
from tengri.config.exceptions import WildcardPartialFreeWarning

pytestmark = pytest.mark.contract

ALL_RECIPES = (
    "star_forming_photometry",
    "quiescent_z0",
    "agn_panchromatic",
    "composable_agn",
    "stochastic_sfh_jwst",
    "mock_recovery_minimal",
    "unified_agn",
    "high_z",
    "photoz",
    "dust_demo",
)

#: Recipes exercised end-to-end, split by the SSP their docstrings require.
#: Named here rather than inline in ``parametrize`` so the coverage test below
#: can read them, instead of a second hand-written copy drifting from the first.
BUILD_AND_PREDICT_WNE = {"mock_recovery_minimal", "photoz", "high_z", "dust_demo"}
BUILD_AND_PREDICT_CUE = {"star_forming_photometry", "quiescent_z0", "stochastic_sfh_jwst"}

#: Recipes deliberately not built here, with the reason on the record. An
#: exemption stated in one place can be reviewed; an omission from two
#: hand-written lists cannot be told from an oversight.
BUILD_EXEMPT = {
    "agn_panchromatic": "heavy AGN template libraries; covered by the structure "
    "and frozen-free-param layers",
    "composable_agn": "heavy AGN template libraries; covered by the structure "
    "and frozen-free-param layers",
    "unified_agn": "grid-gated on data/synthesizer_grids/, absent in CI",
}


#: Public functions of ``tengri.recipes`` that are not recipes: ``recipe(name)`` looks one up.
_NOT_RECIPES = frozenset({"recipe"})


def _recipe_functions() -> set[str]:
    """Every public recipe factory this module *owns*.

    Read off the live module, so the tests below cannot be satisfied by a
    stale pinned list agreeing with itself.

    Owned means defined here **or** exported here, and neither test alone is
    enough. ``__module__`` alone would miss a recipe moved into a submodule and
    re-exported; ``__all__`` alone would miss one defined here and forgotten
    from ``__all__``, which is precisely the oversight this census exists to
    catch. Their union admits both and still excludes a helper merely imported
    into the namespace.

    The predicate used to be ``__module__.startswith("tengri")``, which was
    looser than this docstring's own word "defined": #1690 imported
    ``tengri._completion.curated_dir`` into ``tengri.recipes`` and the census
    reported it as an unpinned recipe. The ``__dir__`` override installed on
    the same line hides it from ``dir()``, but this scan reads ``vars()``.
    """
    import inspect

    exported = set(getattr(recipes, "__all__", ()) or ())
    return {
        name
        for name, obj in vars(recipes).items()
        if not name.startswith("_")
        and name not in _NOT_RECIPES
        and inspect.isfunction(obj)
        and (getattr(obj, "__module__", None) == recipes.__name__ or name in exported)
    }


# Frozen contract: the exact free-parameter set of every recipe (sorted).
# unified_agn is excluded — it is grid-gated on data/synthesizer_grids/.
# Regenerate a line ONLY for a deliberate recipe change:
#   sorted(parse_groups(**recipes.<name>()).free_params)
RECIPE_FREE_PARAMS = {
    "star_forming_photometry": [
        "dust_tau_bc",
        "dust_tau_diff",
        "met_logzsol",
        "redshift",
        "sfh_dpl_age_frac",
        "sfh_dpl_alpha",
        "sfh_dpl_beta",
        "sfh_dpl_log_total_mass",
        "sfh_dpl_tau_gyr",
    ],
    "quiescent_z0": [
        "dust_tau_bc",
        "dust_tau_diff",
        "met_logzsol",
        "sfh_dexp_log_total_mass",
        # sfh_dexp_start_frac joined the free set once the SF-onset lookback
        # gained a redshift-aware free_prior: 'all_params: FREE' now genuinely
        # frees it (capped at age_at_z(0.05) ~ 13.11 Gyr), where it used to
        # stay silently pinned at Fixed(0.0) for lack of any declared range.
        "sfh_dexp_start_frac",
        "sfh_dexp_tau_gyr",
    ],
    "agn_panchromatic": [
        "agn_a_spin",
        # agn_ebv_disc added (Task 16, item 2): a category-wide companion
        # read (compose_l_nu reddens EVERY disc block's own continuum with
        # this Prevot-SMC screen at the runner stage, #916) invisible to
        # per-type introspection/AGN_BLOCK_CONSUMES alike; this recipe's
        # disc sub-dict states no 'all_params' of its own, so it inherits
        # the top-level wildcard and is now correctly freed.
        "agn_ebv_disc",
        "agn_inc_deg",
        "agn_ir_frac",
        "agn_log_lbol",
        "agn_log_mbh",
        "agn_lum_ratio",
        "agn_nlr_cf",
        "agn_nlr_line_efficiency",
        "agn_oa_deg",
        "agn_p_skirtor",
        # agn_polar_T/beta/ebv removed (task13 fix-round-1, R22): this
        # recipe never selects atten='polar_dust' (nor did it before), it
        # only got these "for free" because skirtor_torus_block used to
        # bundle its own polar-dust graybody -- a SECOND, independent
        # mechanism removed by R22. Add atten={'type': 'polar_dust'} to this
        # recipe to opt back into polar dust explicitly.
        "agn_q_skirtor",
        # agn_radius_ratio added (Task 12's scope fix, 07c9d849d -- this
        # task's own base commit, predates all task13 work): the AGN
        # sub-block wildcard scoping fix there started freeing it under
        # this recipe's torus='skirtor' + 'all_params': FREE; the frozen
        # list here was never updated to match.
        "agn_radius_ratio",
        "agn_tau_skirtor",
        "agn_torus_frac",
        "dust_tau_bc",
        "dust_tau_diff",
        "met_logzsol",
        "redshift",
        "sfh_dpl_age_frac",
        "sfh_dpl_alpha",
        "sfh_dpl_beta",
        "sfh_dpl_log_total_mass",
        "sfh_dpl_tau_gyr",
    ],
    "composable_agn": [
        "agn_a_spin",
        "agn_blr_cf",
        "agn_blr_line_efficiency",
        # agn_ebv_disc added (Task 16, item 2): see the agn_panchromatic
        # entry above for the same note.
        "agn_ebv_disc",
        "agn_fe2_strength",
        "agn_inc_deg",
        "agn_ir_frac",
        "agn_log_lbol",
        "agn_log_mbh",
        "agn_lum_ratio",
        "agn_nlr_cf",
        "agn_nlr_line_efficiency",
        "agn_oa_deg",
        "agn_p_skirtor",
        "agn_polar_T",
        "agn_polar_beta",
        "agn_polar_ebv",
        "agn_polar_oa",
        "agn_q_skirtor",
        # agn_radius_ratio added (Task 12's scope fix, 07c9d849d -- see the
        # agn_panchromatic entry above for the same, longer-standing note).
        "agn_radius_ratio",
        "agn_tau_skirtor",
        # agn_torus_frac REMOVED (Task 16, #2189, R15): this recipe's
        # agn_ir_frac (fracAGN) is free, and AGNSEDComponent.apply()
        # overrides whatever agn_torus_frac is given whenever fracAGN is
        # active -- freeing it was a dead sampler dimension (measured: 0.0
        # relative photometry change across its whole range under this
        # exact condition). The agn.torus sub-block's own wildcard now
        # narrows it out automatically.
        "dust_tau_bc",
        "dust_tau_diff",
        "met_logzsol",
        "redshift",
        "sfh_dpl_age_frac",
        "sfh_dpl_alpha",
        "sfh_dpl_beta",
        "sfh_dpl_log_total_mass",
        "sfh_dpl_tau_gyr",
    ],
    "stochastic_sfh_jwst": [
        "dust_tau_bc",
        "dust_tau_diff",
        "met_logzsol",
        "redshift",
        "sfh_dpl_age_frac",
        "sfh_dpl_alpha",
        "sfh_dpl_beta",
        "sfh_dpl_log_total_mass",
        "sfh_dpl_tau_gyr",
        "sfh_field_psd_sigma",
        "sfh_field_psd_tau_myr",
    ],
    "mock_recovery_minimal": [
        "dust_tau_bc",
        "met_logzsol",
        "sfh_tsnorm_log_total_mass",
        "sfh_tsnorm_peak_lbt_frac",
        "sfh_tsnorm_skew",
        "sfh_tsnorm_trunc",
        "sfh_tsnorm_width_gyr",
    ],
    "high_z": [
        "dust_tau_bc",
        "dust_tau_diff",
        "met_logzsol",
        "redshift",
        "sfh_tsnorm_log_total_mass",
        "sfh_tsnorm_peak_lbt_frac",
        "sfh_tsnorm_skew",
        "sfh_tsnorm_trunc",
        "sfh_tsnorm_width_gyr",
    ],
    "photoz": [
        "dust_tau_bc",
        "dust_tau_diff",
        "met_logzsol",
        "redshift",
        "sfh_dpl_alpha",
        "sfh_dpl_beta",
        "sfh_dpl_log_total_mass",
        "sfh_dpl_tau_gyr",
    ],
    "dust_demo": [],
}


def _skip_if_no_synthesizer_grids():
    if not Path("data/synthesizer_grids").exists():
        pytest.skip("Synthesizer AGN grids not available at data/synthesizer_grids/")


#: Recipes whose nebular backend is Cue and therefore require a bare-stellar
#: SSP (a wNE grid would double-count the nebular emission already baked in).
_CUE_RECIPES = {
    "star_forming_photometry",
    "quiescent_z0",
    "stochastic_sfh_jwst",
    "agn_panchromatic",
    "composable_agn",
}

#: Warnings a shipped recipe must never emit about *its own* configuration --
#: as distinct from advisories about the user's data or the SSP choice.
_RECIPE_SELF_WARNINGS = (WildcardPartialFreeWarning, BakedInNebularWarning)


@pytest.fixture(scope="session")
def default_wne_ssp():
    """Default wNE SSP (mist_c3k_hr_chabrier_wNE), present in the checkout."""
    try:
        return load_ssp("mist_c3k_hr_chabrier_wNE")
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


class TestRecipesSurface:
    """Export surface + the frozen free-parameter contract."""

    def test_all_recipes_listed_in_module(self):
        """Every curated recipe is exported from tengri.recipes."""
        actual = {name for name in dir(recipes) if not name.startswith("_")}
        missing = set(ALL_RECIPES) - actual
        assert not missing, f"Missing recipes: {missing}"

    def test_no_recipe_exists_that_is_not_pinned(self):
        """The converse, which nothing checked.

        The assertion above is one-directional: it catches a pinned recipe that
        was deleted, never a recipe that was added and never pinned. Every other
        test in this file parametrizes over a pinned list, so an unpinned recipe
        would ship with no free-param contract, no structure test and no
        build-and-predict — silently, and green. Same asymmetry #1606 found
        between the two API-coverage directions.
        """
        actual = _recipe_functions()
        unpinned = actual - set(ALL_RECIPES)
        assert not unpinned, (
            f"recipes exist but are not in ALL_RECIPES: {sorted(unpinned)}. "
            f"Add them there and to RECIPE_FREE_PARAMS, then either give them a "
            f"build-and-predict case or list them in BUILD_EXEMPT with a reason."
        )

    def test_the_census_ignores_helpers_merely_imported_into_the_module(self):
        """A helper in the namespace is not a recipe.

        The predicate was ``__module__.startswith("tengri")``, looser than the
        word "defined" in its own docstring. #1690 imported
        ``tengri._completion.curated_dir`` into ``tengri.recipes`` and this
        census reported it as an unpinned recipe — turning a guard against
        untested recipes into a guard against importing anything.

        Narrowing it must not narrow what it catches, so both directions are
        pinned here and in
        :meth:`test_the_census_still_catches_a_recipe_defined_elsewhere`.
        """
        from tengri._completion import curated_dir

        assert curated_dir.__module__ != recipes.__name__
        assert "curated_dir" not in getattr(recipes, "__all__", ())
        assert "curated_dir" not in _recipe_functions()

    def test_the_census_skips_only_the_lookup_function(self, monkeypatch):
        """``recipe(name)`` is no recipe; an unpinned one defined here is still caught."""
        assert _NOT_RECIPES.isdisjoint(recipes.RECIPES)

        def unpinned_recipe():  # pragma: no cover - never called
            return {}

        unpinned_recipe.__module__ = recipes.__name__
        monkeypatch.setattr(recipes, "unpinned_recipe", unpinned_recipe, raising=False)
        assert _recipe_functions() - set(ALL_RECIPES) == {"unpinned_recipe"}

    def test_the_census_still_catches_a_recipe_defined_elsewhere(self, monkeypatch):
        """Owned means defined here **or** exported here.

        ``__module__`` alone would miss a recipe moved to a submodule and
        re-exported — a refactor that must not silently drop it from the
        census.
        """

        def submodule_recipe():  # pragma: no cover - never called
            return {}

        submodule_recipe.__module__ = "tengri.recipes.agn"
        monkeypatch.setattr(recipes, "submodule_recipe", submodule_recipe, raising=False)
        monkeypatch.setattr(
            recipes, "__all__", [*recipes.__all__, "submodule_recipe"], raising=False
        )
        assert "submodule_recipe" in _recipe_functions()

    def test_every_recipe_is_build_tested_or_exempt_on_the_record(self):
        """A recipe must build, or say in one place why it is not built here.

        ``TestRecipesBuildAndPredict`` parametrizes two hand-written lists. The
        three AGN recipes are absent from both on purpose — their template
        libraries are heavy and they are covered by the structure and
        frozen-free-param layers instead — but that reasoning lived in a
        docstring, where a fourth omission would have looked identical to it.
        """
        covered = BUILD_AND_PREDICT_WNE | BUILD_AND_PREDICT_CUE
        accounted = covered | set(BUILD_EXEMPT)
        unaccounted = _recipe_functions() - accounted
        assert not unaccounted, (
            f"recipes with neither a build-and-predict case nor an exemption: "
            f"{sorted(unaccounted)}"
        )
        assert not (covered & set(BUILD_EXEMPT)), (
            "a recipe is both build-tested and exempt; the exemption is stale"
        )

    @pytest.mark.parametrize("name", sorted(RECIPE_FREE_PARAMS))
    def test_recipe_free_params_frozen(self, name):
        """Surface protected: the exact free-parameter set of each recipe.

        Subsumes the old returns-dict / builds-parameters / has-free-X /
        param-count-range tests — an exact frozen list is strictly stronger
        than membership or range checks.
        """
        spec = parse_groups(**getattr(recipes, name)())
        assert sorted(spec.free_params) == RECIPE_FREE_PARAMS[name]


class TestRecipeStructure:
    """One test per recipe pinning the dict grammar it returns."""

    def test_star_forming_photometry_structure(self):
        """DPL SFH + two-component Calzetti dust + Dale2014 emission + fixed Cue."""
        r = recipes.star_forming_photometry()
        assert r["sfh"]["type"] == "dpl"
        assert r["dust_attenuation"]["type"] == "two_component"
        assert r["dust_attenuation"]["law"] == "calzetti"
        assert r["dust_emission"]["type"] == "dale2014"
        assert r["neb"]["type"] == "cue"
        assert r.get("apply_igm", True) is True

    def test_quiescent_z0_structure(self):
        """Delayed-exponential SFH, redshift pinned to z=0.05."""
        r = recipes.quiescent_z0()
        assert r["sfh"]["type"] == "dexp"
        spec = parse_groups(**r)
        assert "redshift" in spec.fixed_params
        assert spec.get_distribution("redshift") == recipes.Fixed(0.05)

    def test_agn_panchromatic_structure(self):
        """DPL SFH plus AGN disc + torus sub-blocks."""
        r = recipes.agn_panchromatic()
        assert r["sfh"]["type"] == "dpl"
        assert "disc" in r["agn"]
        assert "torus" in r["agn"]

    def test_agn_panchromatic_includes_radio_xray(self):
        """Recipe declares radio and xray via the dict grammar AND the built
        spec actually carries their parameters.

        Regression: the recipe previously used the bool form (``radio=True``),
        which the group grammar silently skipped — so the panchromatic recipe
        shipped with no radio / X-ray at all while this test (which only
        checked ``recipe_dict['radio'] is True``) stayed green. Assert the
        real thing: radio / X-ray params exist after ``parse_groups``.
        """
        recipe_dict = recipes.agn_panchromatic()
        # #1980: the recipe declares radio composably (condon92's resolution).
        # Structural rather than whole-dict: the bug this guards is the bool
        # form (``radio=True``), which raises TypeError on these subscripts,
        # while whole-dict equality would also reject an additive key such as
        # a stated ``all_params`` disposition.
        assert recipe_dict["radio"]["sf"]["type"] == "bell2003"
        assert recipe_dict["radio"]["agn"]["type"] == "powerlaw"
        assert recipe_dict["xray"]["type"] == "simple"
        spec = parse_groups(**recipe_dict)
        allp = set(spec.free_params) | set(spec.get_fixed_values())
        assert any("radio" in k for k in allp), "radio params absent from built spec"
        assert any("xray" in k for k in allp), "xray params absent from built spec"

    def test_stochastic_sfh_jwst_structure(self):
        """DPL + field SFH composition with IGM on (high-z target)."""
        r = recipes.stochastic_sfh_jwst()
        assert r["sfh"]["type"] == ["dpl", "field"]
        assert r.get("apply_igm", True) is True

    def test_mock_recovery_minimal_structure(self):
        """Top-hat (tsnorm) SFH, Calzetti dust, nebular off, z pinned to 0.05."""
        r = recipes.mock_recovery_minimal()
        assert r["sfh"]["type"] == "tsnorm"
        assert r["dust_attenuation"]["law"] == "calzetti"
        assert r["neb"]["type"] == "none"
        spec = parse_groups(**r)
        assert "redshift" in spec.fixed_params
        assert spec.get_distribution("redshift") == recipes.Fixed(0.05)

    def test_unified_agn_structure(self):
        """Kubota & Done disc, simple torus, fixed delayed SFH, zero dust, z=0."""
        r = recipes.unified_agn()
        assert r["agn"]["disc"]["type"] == "kubota_done"
        assert r["agn"]["torus"]["type"] == "simple"
        assert r["sfh"]["type"] == "delayed"
        assert r["sfh"]["all_params"] == Fixed(DEFAULT)
        assert r["dust_attenuation"]["tau_bc"] == 0.0
        assert r["dust_attenuation"]["tau_diff"] == 0.0
        assert r["redshift"] == recipes.Fixed(0.0)

    def test_unified_agn_synthesizer_line_regions(self):
        """NLR and BLR come from Synthesizer spectra grids (grid-gated)."""
        _skip_if_no_synthesizer_grids()
        r = recipes.unified_agn()
        assert r["agn"]["nlr"]["type"] == "synthesizer_spectra"
        assert r["agn"]["blr"]["type"] == "synthesizer_spectra"

    def test_composable_agn_structure(self):
        """All six AGN slots on committed data, CIGALE-joint normalization."""
        r = recipes.composable_agn()
        agn = r["agn"]
        assert agn["disc"]["type"] == "multicolor"
        assert agn["nlr"]["type"] == "analytic"
        assert agn["blr"]["type"] == "analytic"
        assert agn["feii"]["type"] == "boroson_green"
        assert agn["torus"]["type"] == "skirtor"
        assert agn["atten"]["type"] == "polar_dust"
        assert agn["norm"] == "cigale_joint"
        fracagn = agn["ir_frac"]
        assert hasattr(fracagn, "lo") and fracagn.lo > 0 and fracagn.hi < 1.0
        assert r["sfh"]["type"] == "dpl"

    def test_composable_agn_includes_radio_xray(self):
        """Recipe declares radio/xray via the dict grammar and the built spec
        carries their params (see agn_panchromatic counterpart for context)."""
        recipe_dict = recipes.composable_agn()
        # #1980: the recipe declares radio composably (condon92's resolution).
        # Structural rather than whole-dict: the bug this guards is the bool
        # form (``radio=True``), which raises TypeError on these subscripts,
        # while whole-dict equality would also reject an additive key such as
        # a stated ``all_params`` disposition.
        assert recipe_dict["radio"]["sf"]["type"] == "bell2003"
        assert recipe_dict["radio"]["agn"]["type"] == "powerlaw"
        assert recipe_dict["xray"]["type"] == "simple"
        spec = parse_groups(**recipe_dict)
        allp = set(spec.free_params) | set(spec.get_fixed_values())
        assert any("radio" in k for k in allp), "radio params absent from built spec"
        assert any("xray" in k for k in allp), "xray params absent from built spec"

    def test_high_z_structure(self):
        """tsnorm SFH, IGM mandatory, no IR emission block, exact wave path.

        No WavePrecomp: the dust Taylor projection biases rest-UV bands,
        which is exactly the regime this recipe samples (#617/#731).
        """
        r = recipes.high_z()
        assert r["sfh"]["type"] == "tsnorm"
        assert r.get("igm", {}).get("type") == "asada25"
        assert "dust_emission" not in r
        assert "approx" not in r

    def test_photoz_structure(self):
        """DPL SFH, nebular off, IGM on, exact wave path (#617/#731)."""
        r = recipes.photoz()
        assert r["sfh"]["type"] == "dpl"
        assert r["neb"]["type"] == "none"
        assert r.get("igm", {}).get("type") == "asada25"
        assert "approx" not in r


class TestGateGroupBoolRejected:
    """Additive gate groups (radio / xray / shock) are declared like every
    other component — a dict selecting the model. The bool form must raise
    (it used to be silently skipped, absenting the component)."""

    @pytest.mark.parametrize("group", ["radio", "xray", "shock"])
    def test_bool_gate_group_raises_actionable_error(self, group):
        with pytest.raises(ValueError, match=r"type"):
            parse_groups(redshift=Fixed(0.1), **{group: True, "sfh": {"type": "dpl"}})

    @pytest.mark.parametrize(
        "group,decl,extra",
        [
            ("radio", {"sf": {"type": "bell2003"}, "agn": {"type": "powerlaw"}}, {}),
            ("xray", {"type": "simple"}, {}),
            (
                "shock",
                {"type": "mappings"},
                {"neb": {"type": "cue", "ionizing_combine": "per_age"}},
            ),
        ],
    )
    def test_dict_gate_group_activates_params(self, group, decl, extra):
        """The dict form activates the component — its params appear in the
        built spec (guards the silent-drop regression from the positive side)."""
        spec = parse_groups(redshift=Fixed(0.1), sfh={"type": "dpl"}, **{group: decl}, **extra)
        allp = set(spec.free_params) | set(spec.get_fixed_values())
        assert any(group in k for k in allp), (
            f"{group}={decl} produced no {group} params — silently absent"
        )


# Recipes with a free redshift get it pinned after the prior draw so the
# synthetic top-hat bands (3500–9000 Å) stay redward of the observed Lyman
# break — otherwise a high-z draw legitimately zeroes every band.
_REDSHIFT_PIN = {
    "star_forming_photometry": 0.5,
    "stochastic_sfh_jwst": 4.0,
    "high_z": 4.0,
    "photoz": 1.0,
}


def _build_and_predict(name, ssp_data, obs):
    model = SEDModel.build(ssp_data=ssp_data, observation=obs, **getattr(recipes, name)())
    params = model.spec.sample(jax.random.PRNGKey(0))
    if name in _REDSHIFT_PIN:
        params = {**params, "redshift": jnp.asarray(_REDSHIFT_PIN[name])}
    flux = model.predict_photometry(params)
    n_bands = len(obs.photometry.filters)
    assert flux.shape == (n_bands,)
    chex.assert_tree_all_finite(flux)
    assert jnp.all(flux >= 0.0), f"{name}: negative photometry {flux}"
    assert jnp.max(flux) > 0.0, f"{name}: all-zero photometry"


class TestRecipesBuildAndPredict:
    """Recipes build a real SEDModel and predict physical photometry.

    Surface protected: the end-to-end ``SEDModel.build(**recipe)`` path —
    component resolution, prior sampling, and a forward prediction. Catches
    recipes that parse but cannot build, and NaN-producing defaults.
    """

    @pytest.mark.parametrize("name", sorted(BUILD_AND_PREDICT_WNE))
    def test_wne_compatible_recipes_build_and_predict(
        self, name, ssp_data_wne, synthetic_tophat_obs
    ):
        """Recipes whose SSP requirement is wNE or 'any' (per their docstrings)."""
        _build_and_predict(name, ssp_data_wne, synthetic_tophat_obs)

    @pytest.mark.parametrize("name", sorted(BUILD_AND_PREDICT_CUE))
    def test_cue_recipes_build_and_predict(self, name, ssp_data_bc03, synthetic_tophat_obs):
        """Cue-backed recipes need a bare-stellar SSP (skips when bc03 grid absent).

        The AGN recipes (agn_panchromatic, composable_agn, unified_agn) are
        covered by the frozen-free-params and structure layers; their heavy
        template loads live in the dedicated AGN component tests.
        """
        _build_and_predict(name, ssp_data_bc03, synthetic_tophat_obs)


class TestRecipesDoNotWarnAboutThemselves:
    """Shipped recipes must build cleanly: no warning about a choice the
    recipe author made, as distinct from an advisory about the user's data or
    the SSP.

    Regression for #3726: ``dust_attenuation`` used ``all_params: FREE``,
    which freed ``tau_bc``/``tau_diff`` but left ``dust_f_obscuration`` (no
    declared prior) pinned, emitting ``WildcardPartialFreeWarning``; and
    ``dust_demo`` omitted ``neb=``, emitting ``BakedInNebularWarning``. Both
    are fixed by stating the disposition explicitly, so each recipe's
    free-parameter set is unchanged (guarded by
    :meth:`TestRecipesSurface.test_recipe_free_params_frozen`).

    ``unified_agn`` is excluded by name: it needs the Synthesizer AGN grids,
    which are not part of the checkout and are absent in CI.
    """

    @pytest.mark.parametrize(
        "name",
        sorted(name for name in recipes.__all__ if name != "unified_agn"),
    )
    def test_no_self_warning(self, name, default_wne_ssp, ssp_data_bc03, synthetic_tophat_obs):
        ssp = ssp_data_bc03 if name in _CUE_RECIPES else default_wne_ssp
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            SEDModel.build(
                ssp_data=ssp,
                observation=synthetic_tophat_obs,
                **getattr(recipes, name)(),
            )
        for category in _RECIPE_SELF_WARNINGS:
            offending = [str(w.message) for w in caught if w.category is category]
            assert not offending, (
                f"{name}: {category.__name__} about the recipe's own config:\n"
                + "\n".join(offending)
            )
        no_effect = [str(w.message) for w in caught if "has no effect" in str(w.message)]
        assert not no_effect, (
            f"{name}: 'has no effect' warning about the recipe's own config:\n"
            + "\n".join(no_effect)
        )
