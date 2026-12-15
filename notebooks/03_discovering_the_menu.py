# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Discovering the menu
#
# Tengri is plugin-aware. The library knows which physics it ships, which inference backends are installed and compatible with a given model, which filters are on disk, and how to fetch missing stellar population synthesis grids. Asking Python is faster than reading documentation.

# %%
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

import warnings

# Keep the rendered tutorial clean: silence framework notices that do not
# change the science shown here (baked-in nebular, the WavePrecomp blue-band
# approximation, and
# recipe/parameter-provenance notices). Genuine deprecations in user-facing
# calls are fixed in the code, not hidden.
#
# WildcardPartialFreeWarning is deliberately NOT silenced. This notebook is
# about discovering what the menu offers, and that warning is the discovery:
# it names the parameters an `all_params: FREE` wildcard could not free
# because they carry only a Fixed default. Hiding it here would leave a
# reader to meet it for the first time alone, in their own code.
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")
warnings.filterwarnings("ignore", message=".*WavePrecomp.*")
warnings.filterwarnings("ignore", message=".*states no 'all_params' disposition.*")
warnings.filterwarnings("ignore", message=".*Composable AGN.*")
warnings.filterwarnings("ignore", message=".*before the Big Bang.*")
warnings.filterwarnings("ignore", category=RuntimeWarning)

import inspect
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np

from _setup import FIG_DIR
import tengri
from tengri import (
    builders,
    citations,
    DEFAULT,
    Fixed,
    Observation,
    Photometry,
    plot,
    recipes,
    SEDModel,
)

plot.setup_style()

# %% [markdown]
# ## Bird's eye

# %%
tengri.summary()

# %% [markdown]
# ## SSP catalogs
#
# Bare-stellar grids (for example, `fsps_prsc_miles_chabrier`) pair with the Cue nebular emulator. Grids labeled "wNE" carry baked-in nebular emission and pair with the `ssp` nebular backend. The function `download_ssp` fetches missing grids on demand.

# %%
tengri.list_known_ssps()

# %%
ssp = tengri.load_ssp("fsps_prsc_miles_chabrier", download=True)

# %% [markdown]
# ## Star-formation history variants
#
# Each entry from `builders.sfh.available()` is a callable function whose signature documents its parameters and default priors.

# %%
builders.sfh.available()

# %%
print(inspect.signature(builders.sfh.dpl))

# %% [markdown]
# Two SFHs at the same mass, side by side:

# %%
obs = Observation(
    photometry=Photometry.from_names(["sdss_u", "sdss_g", "sdss_r", "sdss_i", "wise_w1"])
)


def _build_sfh(sfh_factory):
    return SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh=sfh_factory(all_params=Fixed(DEFAULT)),
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
        redshift=0.05,
    )


fig, ax = plt.subplots(figsize=(7, 3.6))
for name, factory, color in [
    ("DPL", builders.sfh.dpl, "#3a76d9"),
    ("delayed-exp", builders.sfh.dexp, "#c8377d"),
    ("tsnorm burst", builders.sfh.tsnorm, "#d97a3a"),
]:
    m = _build_sfh(factory)
    p = m.spec.sample(jax.random.PRNGKey(0))
    s = m.predict_state(p)
    lbt_gyr = np.asarray(s.derived["sfh_grid_lbt_yr"]) / 1e9
    sfr = np.asarray(s.derived["sfr_history"])
    ax.plot(lbt_gyr, sfr, color=color, lw=1.4, label=name)
ax.invert_xaxis()
ax.set_xlabel("lookback time [Gyr]")
ax.set_ylabel(r"SFR  [$M_\odot$/yr]")
ax.set_yscale("log")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG_DIR / "03_sfh_variants.png", dpi=300, bbox_inches="tight")

# %% [markdown]
# ### Shapes of the parametric SFH families
#
# Each analytic SFH family at its default parameters, normalized to its own peak SFR and drawn against lookback time on a common axis. The panels show what each family can express before any parameter is varied: rising, falling, peaked, bursty or periodic histories. The non-parametric families (continuity, Dirichlet, dense basis, GP field, post-starburst flexible bins, and tabulated) are not drawn: their shape is set by the bins or data supplied, not by a default. The `burst` and `recent` episodes are also left out, because each one is added on top of a smooth history and has no shape of its own. The `periodic` panel is spiky because its events are drawn on the model's own time grid; the spikes mark where that grid samples the periodic bursts.

# %%
SFH_FAMILIES = [
    "dpl", "dexp", "exp", "const", "const_exp", "trunc_exp", "delayed",
    "delayed_bq", "dpl_lookback", "lnorm", "norm", "snorm", "tsnorm",
    "snorm_burst", "tsnorm_burst", "psb", "sfh2exp", "buat08", "periodic",
]  # fmt: skip
fig_sfh, axes = plt.subplots(4, 5, figsize=(12.0, 8.0), sharex=True, sharey=True)
for ax, family in zip(axes.flat, SFH_FAMILIES):
    m = _build_sfh(getattr(builders.sfh, family))
    p = m.spec.sample(jax.random.PRNGKey(0))
    s = m.predict_state(p)
    lbt_gyr = np.asarray(s.derived["sfh_grid_lbt_yr"]) / 1e9
    sfr = np.asarray(s.derived["sfr_history"])
    ax.plot(lbt_gyr, sfr / sfr.max(), color="#3a76d9", lw=1.3)
    ax.set_title(family, fontsize=9)
    ax.tick_params(labelsize=8)
axes.flat[-1].axis("off")
axes[0, 0].set_xlim(13.8, 0.0)
axes[0, 0].set_ylim(0.0, 1.05)
fig_sfh.supxlabel("lookback time  [Gyr]")
fig_sfh.supylabel(r"SFR / peak SFR  [dimensionless]")
fig_sfh.tight_layout()
fig_sfh.savefig(FIG_DIR / "03_sfh_shapes.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Dust laws and IR templates
#
# Attenuation laws (Calzetti, Cardelli with MW/LMC/SMC options, Prevot SMC, Li 2008, Witt & Gordon 2000, and Conroy/Charlot–Fall variants) and infrared re-emission templates (Dale 2014, Draine–Li, THEMIS, Astrodust, BOSA, Casey 2012, and modified blackbody) all live under `tengri.components.dust`.

# %%
tengri.list_dust_laws()

# %% [markdown]
# ### Attenuation curves on one axis
#
# Every attenuation law in the menu, normalized to A_λ/A_V = 1 at V (5500 Å) and drawn against inverse wavelength. The laws differ most in the far-UV rise, the strength of the 2175 Å bump and the shape of the near-IR tail. The FUV (1528 Å) and V wavelengths are marked. Laws that take extra arguments (dust slope, R_V, optical depth, redshift) are drawn at their default values.

# %%
from tengri.dust import list_laws

WAVE_AA = np.geomspace(1000.0, 10000.0, 400)
V_AA, FUV_AA = 5500.0, 1528.0
attenuation_laws = list_laws(headline=False).to_dict("fn")  # every registered law
fig_atten, ax = plt.subplots(figsize=(9.2, 5.6), constrained_layout=True)
colors = plt.get_cmap("turbo")(np.linspace(0.02, 0.98, len(attenuation_laws)))
for color, (name, law) in zip(colors, attenuation_laws.items()):
    k_wave = np.asarray(law(WAVE_AA))
    k_v = float(np.asarray(law(np.array([V_AA])))[0])
    ax.plot(1e4 / WAVE_AA, k_wave / k_v, color=color, lw=1.2, label=name)
for wave_aa, text in ((FUV_AA, "FUV 1528 Å"), (V_AA, "V 5500 Å")):
    ax.axvline(1e4 / wave_aa, color="0.4", ls=":", lw=1.0)
    ax.text(1e4 / wave_aa, 11.0, f" {text}", rotation=90, va="top", fontsize=9, color="0.3")
ax.set_yscale("log")
ax.set_ylim(0.2, 12.0)
ax.set_xlim(1.0, 10.0)
ax.set_xlabel(r"inverse wavelength  [$\mu\mathrm{m}^{-1}$]")
ax.set_ylabel(r"$A_\lambda / A_V$  [dimensionless]")
ax.legend(fontsize=7.5, ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
fig_atten.savefig(FIG_DIR / "03_attenuation_curves.png", dpi=300, bbox_inches="tight")
plt.show()

# %%
tengri.list_dust_emission_models()

# %% [markdown]
# ## Nebular backends
#
# - **`cue`**: A neural emulator trained on Cloudy 22.00 (Li+2024). Fast and smooth; requires a bare-stellar stellar population synthesis grid.
# - **`ssp`**: Baked-in nebular contribution from a wNE grid. Lightest option, locked to grid choices.
# - **`cloudy`**: Direct Cloudy evaluation. Accurate and slow.
# - **`none`**: Disable nebular emission.

# %%
tengri.list_nebular_backends()

# %% [markdown]
# ## AGN composables
#
# Active galactic nucleus (AGN) is built from six orthogonal stages: disc, narrow-line region, broad-line region, FeII, torus, and attenuation. Each stage has its own registry of swappable blocks. The composable blocks are the recommended interface for mixing and matching AGN components. `recipes.agn_panchromatic()` is one stable composition.

# %%
tengri.list_agn_models()

# %% [markdown]
# ### Composable AGN blocks: discovery and mixing
#
# The composable grammar groups blocks by pipeline stage. Use `list_agn_blocks()` to see all available options grouped by category. Each block has a citation, status, and description accessible via `describe_agn_block()`.

# %%
tengri.list_agn_blocks()

# %%
# Inspect a specific block
tengri.describe_agn_block("skirtor", category="torus")

# %% [markdown]
# ## Recipes: five curated starting points

# %%
print(list(recipes.__all__))

# %%
recipes.star_forming_photometry()

# %% [markdown]
# ## Inference backends
#
# The `status` column reports whether each backend's dependencies are importable. Compatibility with a specific model is rechecked at `Fitter.run` time.

# %%
tengri.list_inference_methods()

# %% [markdown]
#
# ## All registries at a glance
#
# `list_all()` returns the master catalog of every registry in tengri.

# %%
tengri.list_all()

# %% [markdown]
# ### Star-formation history models
#
# Thirty-five SFH variants span parametric (exponentials, delayed-τ, power-laws) and non-parametric (spline, Dirichlet, dense basis) families. **Eight are marked `status='unvalidated'`: they are registered but not yet validated against the Differentiable Stellar Population Synthesis (DSPS) forward path.** Attempting to use an unvalidated SFH raises `ValueError("SFH type '...' is registered but not yet validated against the DSPS forward path, so it is not available via the builder...")`. Use the `status` column to filter the menu.

# %%
tengri.list_sfh_models()

# %% [markdown]
# ### Metallicity modes
#
# Per-bin, continuity-aware, chemical evolution, gas regulator, and tabulated Z(t).

# %%
tengri.list_metallicity_modes()

# %% [markdown]
# ### Intergalactic absorption (IGM)

# %%
tengri.list_igm_models()

# %% [markdown]
# ### X-ray emission

# %%
tengri.list_xray_models()

# %% [markdown]
# ### Radio emission and blocks

# %%
tengri.list_radio_models()

# %%
tengri.list_radio_blocks()

# %% [markdown]
# ### Shock nebular emission

# %%
tengri.list_shock_models()

# %% [markdown]
# ### Dust emission templates

# %%
tengri.list_dust_models()

# %% [markdown]
# ### Age integration kernels
#
# Cloud-in-cell (default) and DSPS histogram kernel options for SFH→CSP composition.

# %%
tengri.list_age_kernels()

# %% [markdown]
# ### All SED components

# %%
tengri.list_components()

# %% [markdown]
# ### Initial mass functions, foreground laws and precompute adapters
#
# The IMFs the stellar population model implements, the extinction laws usable for the Milky Way foreground screen, the components with a precompute adapter (selected with `approx=`), and the spatial morphology models.

# %%
tengri.list_imfs()

# %%
tengri.list_foreground_laws()

# %%
tengri.list_approx_configs()

# %%
tengri.list_spatial_models()

# %% [markdown]
# ### Presets
#
# Named, cited parameter bundles. `describe_preset()` gives one of them in full.

# %%
tengri.list_presets()

# %% [markdown]
# ### All instruments and filters
#
# Instruments group filters by survey or facility. Four hundred twenty-four filter curves span X-ray to radio, including medium-band sets (ALHAMBRA, SHARDS, ZFOURGE/FourStar, NMBS/NEWFIRM, HST) and narrow-band sets (J-PAS, J-PLUS, HST emission-line, Subaru/HSC, VISTA NB118). Bands without published response curves (ALMA, Chandra, NuSTAR, SPT-3G, ACT, TolTEC) are served as synthetic top-hat functions; see `tengri.list_synthetic_bands()` for these. Below is a sample of available surveys:

# %%
tengri.list_instruments()

# %%
tengri.list_filters().filter(survey="SDSS")

# %% [markdown]
# ### Diagnostic and publication plots

# %%
tengri.list_plots()

# %% [markdown]
# ### Recipes: full registry

# %%
tengri.list_recipes()

# %% [markdown]
#
# ## Parameter and physics provenance
#
# Two introspection tools document the complete model: `model.spec.summary()` tags every parameter with its source (`[user]` / `[all_params FREE]` / `[all_params Fixed(DEFAULT)]` / `[default]`), and `citations.collect_citations(model)` returns the bibliography of every physics component.

# %%
example = SEDModel.build(ssp_data=ssp, observation=obs, **recipes.star_forming_photometry())
example.spec.summary()

# %%
bib = citations.collect_citations(example)
citations.print_citations(example)

# %% [markdown]
# Export to BibTeX in a single call:

# %%
bibtex = citations.citations_bibtex(example)
print(bibtex[:600], "…")

# %% [markdown]
# ## Cache and memory
#
# - **`tengri.lean`**: default mode. Drops JIT engine after each fit.
# - **`tengri.persistent`**: keeps engine for repeated same-shape fits.
# - **`tengri.gc`**: clears shared caches.
# - **`tengri.clear_shared_caches()`**: full reset.

# %% [markdown]
# ## Cross-namespace search
#
# `tengri.search("term")` queries every registry at once.

# %%
tengri.search("Calzetti")

# %% [markdown]
# ## Sub-namespaces: where to look for what
#
# - **`tengri.cosmology`**: Planck 2018 distance and time integrals (`luminosity_distance_mpc`, `age_at_z`, and others).
# - **`tengri.units`**: Conversions between F_ν, L_ν, and AB magnitude; vacuum-air wavelength; Jansky.
# - **`tengri.plot`**: Plotting functions `plot_sed_fit`, `plot_sfh`, `plot_corner_comparison`, `setup_style`, `diagnostics_table` re-exported from `tengri.analysis.plotting`.
# - **`tengri.observation`**: Data types `Photometry`, `Spectroscopy`, `Observation`, `NoiseModel`, `LineList` and filter loaders.
# - **`tengri.inference`**: `Catalog` (fit many galaxies in one call), `VIConfig`, `InferenceContext`. Single-galaxy fits go through `ForwardModel.fit`. `Fitter` is an internal engine, not a surface to call directly.
# - **`tengri.results`**: `Posterior`, `CatalogPosterior`, `PopulationPosterior`, `FitResult`, `MockData`, `Provenance`, `generate_mock`.
# - **`tengri.config`**: `SEDModelConfig`, `SFHConfig`, `DustConfig`, `NebularConfig`, `AGNConfig`.
# - **`tengri.protocols`**: Protocol shapes: `SEDComponent`, `Likelihood`, `ObservationModel`, `DerivedKey`, `ForwardState`.
# - **`tengri.builders`**: Config-dictionary factories with introspectable signatures (`builders.sfh.*`, `builders.dust.*`, `builders.neb.*`, `builders.agn.*`, `builders.igm.*`).
# - **`tengri.citations`**: `Bibliography`, `Citation`, `collect_citations`, `citations_report`, `citations_bibtex`, `print_citations`, `print_bibtex`, `paper_citation`.
#
# From here: try `tengri.help()` for topic-indexed pointers, or `dir(tengri.components.<area>)` to explore any physics sub-namespace.
