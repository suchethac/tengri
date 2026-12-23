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
import inspect
import warnings
from collections import Counter

import jax
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, NullFormatter

import tengri
from _plot_style import (
    C_POST,
    FIG_W_SINGLE,
    FIG_W_WIDE,
    plot_filter_curves,
    setup_style,
)
from _setup import FIG_DIR, quiet
from tengri import builders, citations, DEFAULT, Fixed, Observation, Photometry, recipes, SEDModel
from tengri.components.stellar.sfh.mean_sfh import periodic
from tengri import list_dust_laws

setup_style()
quiet()
warnings.filterwarnings("ignore", message=".*SSP grid's oldest template.*")

HEAD_ROWS = 6  # rows shown from a long table; the full table is one call away

# %% [markdown]
# ## Bird's eye

# %%
tengri.summary()

# %% [markdown]
# ## Registries: one table
#
# Every menu is a `list_*` call that returns a table with a `name` column. `tengri.list_all()` collects all of them in one dict. The table below counts each registry from code and shows two of its entries, so the counts and examples cannot drift from the library.

# %%
menus = tengri.list_all()
header = ("registry", "call", "entries", "first two entries")
rows = [
    (
        key,
        f"tengri.list_{key}()",
        str(len(table)),
        ", ".join(str(r["name"]) for r in list(table)[:2]),
    )
    for key, table in menus.items()
]
widths = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(3)]
print("  ".join(h.ljust(w) for h, w in zip(header[:3], widths)) + "  " + header[3])
print("  ".join("─" * w for w in widths) + "  " + "─" * 40)
for key, call, count, examples in rows:
    print(f"{key.ljust(widths[0])}  {call.ljust(widths[1])}  {count.rjust(widths[2])}  {examples}")
print(f"\n{len(menus)} menus, {sum(len(t) for t in menus.values())} entries in total.")

# %% [markdown]
# Each question about the library has one call:
#
# | Question | Call |
# | --- | --- |
# | Which physics blocks exist? | `tengri.list_components()` |
# | Which stellar population grids can I load? | `tengri.list_known_ssps()` |
# | Which star-formation histories can I build? | `builders.sfh.available()` and `tengri.list_sfh_models()` |
# | Which attenuation laws and IR templates? | `tengri.list_dust_laws()` and `tengri.list_dust_emission_models()` |
# | Which nebular backends? | `tengri.list_nebular_backends()` |
# | Which AGN blocks? | `tengri.list_agn_blocks()` |
# | Which filters and instruments? | `tengri.list_filters()` and `tengri.list_instruments()` |
# | Which inference methods? | `tengri.list_inference_methods()` |
# | Which curated starting points? | `tengri.list_recipes()` |
#
# `tengri.describe(name)` gives the parameters and citation of any entry, and `tengri.search(term)` looks for a term across every menu.

# %% [markdown]
# ## SSP catalogs
#
# Bare-stellar grids (for example, `fsps_prsc_miles_chabrier`) pair with the Cue nebular emulator. Grids labeled "wNE" carry baked-in nebular emission and pair with the `ssp` nebular backend. The function `download_ssp` fetches missing grids on demand.
#
# The bare FSPS grid used here has an oldest template of 12.6 Gyr, younger than the universe at the redshifts of these examples. The library assigns the stars that formed before that template to the oldest one and notes it at every build; the notices are filtered below so the figures stay readable.

# %%
ssps = tengri.list_known_ssps()


def _head(table, n):
    """The first ``n`` rows of a registry table, printed as a table."""
    return type(table)(list(table)[:n])


print(f"{len(ssps)} grids are registered. The first {HEAD_ROWS}:")
print(_head(ssps, HEAD_ROWS))
print("Narrow the list with `.filter(name__contains='miles')`.")

# %%
ssp = tengri.load_ssp("fsps_prsc_miles_chabrier", download=True)

# %% [markdown]
# ## Star-formation history variants
#
# Each entry from `builders.sfh.available()` is a builder function. Its signature documents the parameters and their default priors.

# %%
sfh_names = builders.sfh.available()
print(f"{len(sfh_names)} builders: {', '.join(sfh_names)}")
print()
print(inspect.signature(builders.sfh.dpl))

# %% [markdown]
# ### Shapes of the SFH families
#
# Each panel overlays related families on shared axes, normalized to each curve's own peak. The exponential panel sweeps the decline timescale, the Gaussian panel sweeps the skew, and the remaining panels show bursts and the periodic and power-law shapes. The `periodic` curve is evaluated analytically on a fine lookback grid, because its bursts are narrower than the model's own time grid.

# %%
obs = Observation(
    photometry=Photometry.from_names(["sdss_u", "sdss_g", "sdss_r", "sdss_i", "wise_w1"])
)


def _build_sfh(sfh_group):
    return SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        sfh=sfh_group,
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "none"},
        redshift=0.05,
    )


def _sfh_shape(sfh_group):
    """Lookback time [Gyr] and SFR normalized to its peak, on the model's grid."""
    model = _build_sfh(sfh_group)
    state = model.predict_state(model.spec.sample(jax.random.PRNGKey(0)))
    lbt_gyr = np.asarray(state.derived["sfh_grid_lbt_yr"]) / 1e9
    sfr = np.asarray(state.derived["sfr_history"])
    return lbt_gyr, sfr / sfr.max()


def _fixed(builder, **knobs):
    return builder(all_params=Fixed(DEFAULT), **{k: Fixed(v) for k, v in knobs.items()})


lbt_fine = np.linspace(0.0, 13.8, 6000)
periodic_sfr = periodic(
    lbt_fine * 1e9,
    log_total_mass=10.0,
    delta_bursts_yr=1.0e9,
    tau_bursts_yr=0.3e9,
    burst_type=0,
    age_yr=13.0e9,
)

PANELS = [
    (
        "exponential decline, timescale swept",
        [
            (f"dexp, tau = {tau} Gyr", *_sfh_shape(_fixed(builders.sfh.dexp, tau_gyr=tau)))
            for tau in (0.5, 2.0, 5.0)
        ],
    ),
    (
        "Gaussian peak, skew swept",
        [
            (f"snorm, skew = {skew}", *_sfh_shape(_fixed(builders.sfh.snorm, skew=skew)))
            for skew in (-3.0, 0.0, 3.0)
        ]
        + [("lnorm, default", *_sfh_shape(builders.sfh.lnorm(all_params=Fixed(DEFAULT))))],
    ),
    (
        "bursts on a smooth history",
        [
            (name, *_sfh_shape(getattr(builders.sfh, name)(all_params=Fixed(DEFAULT))))
            for name in ("sfh2exp", "psb", "snorm_burst", "tsnorm_burst")
        ],
    ),
    (
        "periodic, power law and buat08",
        [("periodic, fine grid", lbt_fine, periodic_sfr / periodic_sfr.max())]
        + [
            (name, *_sfh_shape(getattr(builders.sfh, name)(all_params=Fixed(DEFAULT))))
            for name in ("dpl", "buat08")
        ],
    ),
]

fig_sfh, axes = plt.subplots(2, 2, figsize=(FIG_W_WIDE, 6.8), sharex=True, sharey=True)
for ax, (title, curves) in zip(axes.flat, PANELS):
    colors = plt.cm.viridis(np.linspace(0.12, 0.85, len(curves)))
    for (label, lbt, shape), color in zip(curves, colors):
        ax.plot(lbt, shape, color=color, lw=1.4, label=label)
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlim(0.0, 13.8)
    ax.set_ylim(0.0, 1.05)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
fig_sfh.supxlabel("lookback time [Gyr]")
fig_sfh.supylabel("SFR / peak SFR")
fig_sfh.tight_layout()
fig_sfh.savefig(FIG_DIR / "03_sfh_shapes.png", dpi=300, bbox_inches="tight")
plt.show()

# %%
sfh_models = tengri.list_sfh_models()
status = Counter(row["status"] for row in sfh_models)
print(
    f"{len(sfh_models)} SFH families in the registry: "
    f"{status['production']} production, {status['unvalidated']} unvalidated."
)
print(
    "Unvalidated:", ", ".join(row["name"] for row in sfh_models if row["status"] == "unvalidated")
)
print(f"Builders expose {len(sfh_names)} of them.")

# %% [markdown]
# The `status` column separates the two groups: the builders expose the `production` families, and the `unvalidated` ones are listed in the registry only.

# %% [markdown]
# ## Dust laws and IR templates
#
# Attenuation laws (Calzetti, Cardelli with MW/LMC/SMC options, Prevot SMC, Li 2008, Witt & Gordon 2000, and Conroy/Charlot–Fall variants) and infrared re-emission templates (Dale 2014, Draine–Li, THEMIS, Astrodust, BOSA, Casey 2012, and modified blackbody) all live under `tengri.components.dust`. The attenuation laws are listed by `tengri.list_dust_laws()`, and the IR templates by `tengri.list_dust_emission_models()`.

# %% [markdown]
# ### Attenuation curves on one axis
#
# Every registered attenuation law, normalized to A_λ/A_V = 1 at V (5500 Å). Laws that take extra arguments are drawn at their default values; `tea` has no default curve, so it is drawn at slope $p = -1$ and bump $b_{\rm UV}/A_V = 1$. Each highlighted law has its own color, and its family is in the legend; the rest are gray. The 2175 Å bump sits at 4.6 μm⁻¹ and is shown in the right panel.

# %%
WAVE_AA = np.geomspace(1000.0, 10000.0, 400)
V_AA = 5500.0
laws = list_dust_laws().to_dict("fn")
# tea requires both of its shape parameters.
LAW_ARGS = {"tea": {"dust_tea_slope": -1.0, "dust_tea_bump": 1.0}}
curves = {
    name: np.asarray(law(WAVE_AA, **LAW_ARGS.get(name, {})))
    / float(np.asarray(law(np.array([V_AA]), **LAW_ARGS.get(name, {})))[0])
    for name, law in laws.items()
}

# Laws whose curves coincide at their default parameters are plotted once.
groups = {}
for name, k in curves.items():
    groups.setdefault(tuple(np.round(k, 6)), []).append(name)
coincident = [names for names in groups.values() if len(names) > 1]
print(f"{len(curves)} attenuation laws, {len(groups)} distinct curves at default parameters.")
for names in coincident:
    print("  identical:", ", ".join(names))

FAMILY_OF = {
    "calzetti": "starburst",
    "kriek_conroy": "starburst",
    "cardelli": "Milky Way",
    "smc": "SMC",
    "lmc": "LMC",
    "power_law": "parametric",
}
# One color per highlighted law, so the legend tells laws of the same family apart.
LAW_COLOR = {
    "calzetti": "#1f77b4",
    "kriek_conroy": "#17becf",
    "cardelli": "#ff7f0e",
    "smc": "#2ca02c",
    "lmc": "#9467bd",
    "power_law": "#d62728",
}
x_inv_um = 1e4 / WAVE_AA
fig_atten, (ax_full, ax_uv) = plt.subplots(
    1,
    2,
    figsize=(FIG_W_WIDE, 4.2),
    gridspec_kw={"width_ratios": [1.5, 1]},
    constrained_layout=True,
)
for name, k in curves.items():
    if name not in FAMILY_OF:
        ax_full.plot(x_inv_um, k, color="0.8", lw=0.8, zorder=1)
        ax_uv.plot(x_inv_um, k, color="0.8", lw=0.8, zorder=1)
for name, family in FAMILY_OF.items():
    color = LAW_COLOR[name]
    ax_full.plot(x_inv_um, curves[name], color=color, lw=1.6, label=f"{name} ({family})", zorder=3)
    ax_uv.plot(x_inv_um, curves[name], color=color, lw=1.6, zorder=3)
for ax in (ax_full, ax_uv):
    ax.axvline(4.598, color="0.3", ls=":", lw=1.0)
    ax.set_xlabel(r"inverse wavelength  [$\mu$m$^{-1}$]")
    ax.set_ylabel(r"$A_\lambda / A_V$")
ax_full.set_xlim(1.0, 10.0)
ax_full.set_ylim(0.0, 10.0)
ax_full.text(4.7, 9.3, "2175 Å bump", fontsize=8, color="0.3")
ax_full.legend(fontsize=8, frameon=False, loc="upper left")
ax_uv.set_xlim(3.0, 7.0)
ax_uv.set_ylim(0.0, 5.0)
ax_uv.set_title("UV zoom: bump at 4.6 μm$^{-1}$ (2175 Å)", fontsize=9, loc="left")
fig_atten.savefig(FIG_DIR / "03_attenuation_curves.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ### IR templates at fixed L_IR
#
# Each IR template is normalized to its own total infrared luminosity, so every curve carries the same L_IR. The shape alone is compared. The peak wavelength of each template is printed in the legend.

# %%
IR_TEMPLATES = ["dale2014", "draine_li2007", "casey2012", "modified_blackbody"]
ir_base = {
    "sfh": {"type": "tsnorm", "all_params": Fixed(DEFAULT)},
    "dust_attenuation": {"type": "two_component", "law": "calzetti", "all_params": Fixed(DEFAULT)},
    "neb": {"type": "none"},
    "redshift": Fixed(0.05),
    "igm": {"type": "none"},
}
fig_ir, ax_ir = plt.subplots(figsize=(FIG_W_WIDE, 4.2), constrained_layout=True)
ir_colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(IR_TEMPLATES)))
for template, color in zip(IR_TEMPLATES, ir_colors):
    model = SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        dust_emission={"type": template, "all_params": Fixed(DEFAULT)},
        **ir_base,
    )
    state = model.predict_state(model.spec.sample(jax.random.PRNGKey(0)))
    wave_um = np.asarray(state.wave) / 1e4
    nu = 2.99792458e18 / np.asarray(state.wave)
    l_ir = float(np.asarray(state.derived["L_ir"]))
    nu_lnu = nu * np.asarray(state.derived["sed_dust_ir"]) / l_ir
    keep = (wave_um >= 3.0) & (wave_um <= 1000.0)
    peak_um = wave_um[keep][np.argmax(nu_lnu[keep])]
    ax_ir.plot(
        wave_um[keep],
        nu_lnu[keep],
        color=color,
        lw=1.5,
        label=f"{template} (peak {peak_um:.0f} μm)",
    )
ax_ir.set_xscale("log")
ax_ir.set_yscale("log")
ax_ir.set_xlim(3.0, 1000.0)
ax_ir.set_ylim(3e-3, 1.0)
ax_ir.set_yticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
ax_ir.yaxis.set_major_formatter(FormatStrFormatter("%g"))
ax_ir.yaxis.set_minor_formatter(NullFormatter())
ax_ir.set_xlabel(r"rest wavelength  [$\mu$m]")
ax_ir.set_ylabel(r"$\nu L_\nu / L_{\rm IR}$")
ax_ir.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
fig_ir.savefig(FIG_DIR / "03_ir_templates.png", dpi=300, bbox_inches="tight")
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

# %% [markdown]
# ## AGN composables
#
# Active galactic nucleus (AGN) is built from six orthogonal stages: disc, narrow-line region, broad-line region, FeII, torus, and attenuation. Each stage has its own registry of swappable blocks. The composable blocks are the recommended interface for mixing and matching AGN components. `recipes.agn_panchromatic()` is one stable composition.

# %%
agn_blocks = tengri.list_agn_blocks()
print(f"{len(agn_blocks)} AGN blocks. The torus blocks:")
print(agn_blocks.filter(category="torus"))

# %%
tengri.describe_agn_block("skirtor", category="torus")

# %% [markdown]
# ## Recipes: curated starting points

# %%
print(f"{len(recipes.__all__)} recipes:", ", ".join(sorted(recipes.__all__)))

# %%
recipe = recipes.star_forming_photometry()
print("star_forming_photometry() groups:", ", ".join(sorted(recipe)))

# %% [markdown]
# ## Inference backends
#
# The `status` column reports whether each backend's dependencies are importable. Compatibility with a specific model is rechecked at `Fitter.run` time.

# %%
tengri.list_inference_methods()

# %% [markdown]
# ### Metallicity modes
#
# Per-bin, continuity-aware, chemical evolution, gas regulator, and tabulated Z(t). The full menu is `tengri.list_metallicity_modes()`.

# %% [markdown]
# ### Filters and instruments
#
# Instruments group filters by survey or facility, and each filter curve is on disk with its effective wavelength. Bands without published response curves (ALMA, Chandra, NuSTAR, SPT-3G, ACT, TolTEC) are served as synthetic top-hat functions; see `tengri.list_synthetic_bands()` for these.

# %%
n_filters = len(tengri.list_filters())
n_surveys = len({row["survey"] for row in tengri.list_filters()})
print(f"{n_filters} filter curves across {n_surveys} surveys.")
print(tengri.list_filters(survey="SDSS").filter(band__startswith="u"))

# %% [markdown]
# The overview below draws the optical and infrared survey sets, each curve normalized to its peak, so the coverage is easy to compare.

# %%
FILTER_SURVEYS = ["SLOAN", "GALEX", "2MASS", "WISE"]
overview_filters = [
    row["name"] for survey in FILTER_SURVEYS for row in tengri.list_filters(survey=survey)
]
fig_filt, ax_filt = plt.subplots(figsize=(FIG_W_WIDE, 4.2), constrained_layout=True)
plot_filter_curves(overview_filters, ax=ax_filt, normalize=True, label_filters=True)
ax_filt.set_xscale("log")
ax_filt.set_xlabel(r"wavelength  [$\AA$]")
ax_filt.set_ylabel("transmission, normalized to peak")
ax_filt.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
fig_filt.savefig(FIG_DIR / "03_filter_overview.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Other menus
#
# The remaining menus follow the same pattern: `tengri.list_X()` returns the table, and the compact registry table above gives each count.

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
# ## Parameter and physics provenance
#
# `model.spec.summary()` tags every parameter with its source (`[user]` / `[all_params FREE]` / `[all_params Fixed(DEFAULT)]` / `[default]`), and `citations.collect_citations(model)` returns the bibliography of every physics component.
#
# The warning below is the library naming a dust parameter that the `all_params: FREE` wildcard leaves pinned, because it has no prior. It is shown here on purpose.

# %%
example = SEDModel.build(ssp_data=ssp, observation=obs, **recipes.star_forming_photometry())
summary_lines = example.spec.summary_str().splitlines()
print("\n".join(summary_lines[:14]))
print(f"... {len(summary_lines) - 14} more lines: model.spec.summary() prints all of them.")

# %%
citations.print_citations(example)

# %% [markdown]
# Export to BibTeX in a single call:

# %%
bibtex = citations.citations_bibtex(example)
print(bibtex[:600], "…")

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
