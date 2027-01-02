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
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Building models
#
# A tengri model combines a few blocks of physics: a star-formation history, a dust
# law, a nebular backend, and optionally an AGN, along with a statement of which
# parameters are free. The nested-dict grammar (after BAGPIPES) expresses
# this one block at a time: a dict per group, with `'type'` for the
# structural choice and an `'all_params'` wildcard for free or fixed.

# %% [markdown]
# ## Setup

# %%
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

import time
import warnings

import jax
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, NullFormatter

import tengri
from _plot_style import (
    C_POST,
    C_TRUTH,
    FIG_W_SINGLE,
    FIG_W_WIDE,
    setup_style,
)
from _setup import FIG_DIR, quiet
from tengri import (
    builders,
    cosmology,
    DEFAULT,
    FREE,
    Fixed,
    Observation,
    parse_groups,
    Photometry,
    recipes,
    SEDModel,
    Uniform,
    units,
)

setup_style()
quiet()
# The bare FSPS grid's oldest template (12.6 Gyr) is younger than the universe at
# the redshifts used here. The library assigns the older stars to that template and
# notes it at every build; the same note appears in notebook 03.
warnings.filterwarnings("ignore", message=".*SSP grid's oldest template.*")

ssp = tengri.load_ssp("fsps_prsc_miles_chabrier.h5", download=True)

# Lightweight photometry (pre-downloaded, no SVO API calls)
# Span optical → IR for meaningful SED comparisons
filter_names = [
    "galex_fuv",  # Far-UV (1539 Å)
    "galex_nuv",  # Near-UV (2316 Å)
    "sdss_u",  # Optical (blue)
    "sdss_g",  # Optical (green)
    "sdss_r",  # Optical (red)
    "sdss_i",  # Optical (near-IR)
    "sdss_z",  # Optical (far-red)
    "wise_w1",  # Mid-IR (3.4 μm)
    "wise_w2",  # Mid-IR (4.6 μm)
    "wise_w3",  # Mid-IR (12 μm)
]
photometry = Photometry.from_names(filter_names)
observation = Observation(photometry=photometry)

REDSHIFT = 0.05
DUST_FREE = {
    "type": "two_component",
    "law": "calzetti",
    "all_params": FREE,
    # Stated explicitly: the wildcard leaves this parameter pinned, since it has no prior.
    "dust_f_obscuration": Fixed(DEFAULT),
}


MET_KEYS = ("logzsol", "alpha_fe")


def _with_explicit_met(groups):
    """Move the metallicity keys that ``to_groups()`` lists under sfh into a met group."""
    sfh = dict(groups["sfh"])
    met = {key: sfh.pop(key) for key in MET_KEYS if key in sfh}
    if not met:
        return groups
    return {**groups, "sfh": sfh, "met": met}


# %% [markdown]
# ## Four construction paths
#
# The nested-dict API offers four ways to build a model:
#
# 1. **Recipe** (curated template for a common scenario)
# 2. **Direct nested dict** (hand-built mapping, JSON-friendly)
# 3. **Builder factories** (`tengri.builders.sfh.dpl(...)` etc., autocomplete-friendly)
# 4. **Round-trip** (extract from existing model, tweak, rebuild)
#
# Paths 1 to 3 declare the same free parameters. Path 4 changes one of them on purpose: it pins the redshift.

# %%
# Path 1: Recipe (curated template), with the dust screen's obscuration stated
recipe_dict = recipes.star_forming_photometry()
recipe_dict["dust_attenuation"] = {
    **recipe_dict["dust_attenuation"],
    "dust_f_obscuration": Fixed(DEFAULT),
}
model1 = SEDModel.build(ssp_data=ssp, observation=observation, **recipe_dict)

# Path 2: Nested-dict direct (hand-built nested dict)
groups_dict = {
    "sfh": {"type": "dpl", "all_params": FREE},
    "dust_attenuation": dict(DUST_FREE),
    "dust_emission": {"type": "dale2014", "all_params": Fixed(DEFAULT)},
    "met": {"type": "delta", "logzsol": FREE},
    "neb": {"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
    "redshift": Uniform(0.01, 6.0),
    "igm": {"type": "inoue"},
}
model2 = SEDModel.build(ssp_data=ssp, observation=observation, **groups_dict)

# Path 3: Builder factories (IDE-friendly, return dicts under the hood)
#
# `tengri.builders.sfh.dpl(...)` carries a real signature listing the
# variant's parameters by short name, so hovering or autocompleting in an
# IDE surfaces `alpha`, `beta`, `tau_gyr`, `log_total_mass` directly. A typo
# (`beat=...`) is rejected immediately with the list of valid names, so
# you don't have to wait until SEDModel.build() runs.
factory_groups = {
    "sfh": builders.sfh.dpl(all_params=FREE, log_total_mass=Uniform(9.0, 11.0)),
    "dust_attenuation": dict(DUST_FREE),
    "dust_emission": {"type": "dale2014", "all_params": Fixed(DEFAULT)},
    "met": {"type": "delta", "logzsol": FREE},
    "neb": {"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
    "redshift": Uniform(0.01, 6.0),
    "igm": {"type": "inoue"},
}
model_factory = SEDModel.build(ssp_data=ssp, observation=observation, **factory_groups)

# Path 4: Round-trip (extract → edit → rebuild)
groups_from_model = _with_explicit_met(model1.spec.to_groups())
# Pin the redshift to a known value (e.g. a spectroscopic z) instead of fitting it.
groups_from_model["redshift"] = Fixed(2.0)
model4 = SEDModel.build(ssp_data=ssp, observation=observation, **groups_from_model)

paths = [
    ("1 recipe", model1),
    ("2 nested dict", model2),
    ("3 builder factories", model_factory),
    ("4 round-trip, z pinned", model4),
]
reference_free = set(model1.spec.free_params)
print(f"{'path':24s} {'free':>5s}  free set vs path 1")
for label, model in paths:
    free = set(model.spec.free_params)
    if free == reference_free:
        verdict = "identical"
    else:
        verdict = f"differs: {sorted(free ^ reference_free)}"
    print(f"{label:24s} {len(free):5d}  {verdict}")

# %% [markdown]
# ## Builder factories
#
# `tengri.builders.*` factories provide autocomplete and early error detection.

# %% [markdown]
# ### SFH variants

# %%
print(f"{len(builders.sfh.available())} SFH builders are available.")
print(f"Sampling: {builders.sfh.available()[:5]} ... {builders.sfh.available()[-3:]}")

# %% [markdown]
# ### Dust: two-component attenuation + nested emission
#
# The two-component group also decides which screen each emission source
# passes through: `nebular_screen` (default birth cloud), `shock_screen`
# (default diffuse), and `agn_screen` (default none).

# %% [markdown]
# ### Nebular backends
#
# `builders.neb.available()` lists the backends. The `cue` backend pairs with the bare-stellar grid used here; a wNE grid pairs with `ssp`.

# %%
print(f"Available nebular backends: {builders.neb.available()}")

# %% [markdown]
# ### IGM absorption with optional DLA
#
# `builders.igm.inoue14(log_n_hi=...)` adds a damped Lyman-α column density as a parameter. Supplying `log_n_hi` sets `dla=True`.

# %%
igm_dict = builders.igm.inoue14(log_n_hi=Uniform(20.0, 22.0))
print(f"builders.igm.inoue14(log_n_hi=...): {igm_dict}")

# %% [markdown]
# ### Composable AGN (disc, torus, NLR, FeII, attenuation)
#
# The AGN dict is assembled from six factories, one per stage. Swap any sub-block (disc, torus, nlr) to explore AGN physics.

# %%
agn_dict = builders.agn.composable(
    all_params=FREE,
    log_lbol=Uniform(9.42, 13.42),
    disc=builders.agn.disc.multicolor(all_params=FREE),
    torus=builders.agn.torus.skirtor(all_params=Fixed(DEFAULT)),
    nlr=builders.agn.nlr.analytic(),
    feii=builders.agn.feii.none(),
    atten=builders.agn.atten.smc_prevot(all_params=Fixed(DEFAULT)),
)
print(f"Composable AGN dict keys: {list(agn_dict.keys())}")

# %% [markdown]
# ## Parameter provenance and summary
#
# Use `model.spec.summary_str()` to inspect how each parameter got its value.
# The tags show the source:
#
# - `[user]`: explicitly specified in your nested dict
# - `[all_params FREE]`: matched by wildcard directive
# - `[all_params Fixed(DEFAULT)]`: matched by wildcard directive
# - `[default]`: registry default (usually fixed at median)
#
# The `neb` group below deliberately states no disposition so the summary can
# show `[default]` tags. The `DefaultFixedParametersWarning` it triggers
# is the grammar flagging exactly that: a group you engaged that yielded
# nothing free. Stating `{'all_params': Fixed(DEFAULT)}` marks the choice as intentional.

# %%
base_groups = {
    "sfh": {
        "type": "tsnorm",
        "all_params": FREE,
        "skew": Uniform(-1.0, 1.0),
    },  # skew is [user], others are [all_params FREE]
    "met": {
        "type": "delta",
        "logzsol": Fixed(-0.1),
    },  # stated explicitly: the sfh wildcard does not free metallicity
    "dust_attenuation": {
        "type": "two_component",
        "law": "calzetti",
        "all_params": Fixed(DEFAULT),  # All dust params are [all_params Fixed(DEFAULT)]
        "tau_bc": 0.5,  # Override to explicit value (still fixed)
    },
    "neb": {"type": "cue", "ionizing_combine": "per_age"},  # No wildcard → all use [default]
    "redshift": Fixed(REDSHIFT),
    "igm": {"type": "none"},
}
spec = parse_groups(**base_groups)
print("Parameter Summary with Provenance Tags:")
print(spec.summary_str())

# %% [markdown]
# ## Variants at a glance
#
# Each family above is one edit to a nested dict. The table builds one model per variant and lists the parameters it frees. The group names match the grammar, so a variant can be copied into a fit as it stands.


# %%
def _variant(**overrides):
    groups = {
        "sfh": {"type": "tsnorm", "all_params": Fixed(DEFAULT)},
        "dust_attenuation": {
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        "neb": {"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
        "redshift": Fixed(REDSHIFT),
    }
    return parse_groups(**{**groups, **overrides})


VARIANTS = [
    ("sfh", "tsnorm, skew free", _variant(sfh=builders.sfh.tsnorm(all_params=Fixed(DEFAULT), skew=Uniform(-1.0, 1.0)))),
    ("sfh", "dpl, all free", _variant(sfh=builders.sfh.dpl(all_params=FREE), met={"type": "delta", "logzsol": FREE})),
    ("dust_attenuation", "two_component, tau_bc free", _variant(dust_attenuation=builders.dust.two_component(law="calzetti", all_params=Fixed(DEFAULT), tau_bc=Uniform(0.0, 2.0)))),
    ("met", "logzsol free", _variant(met={"type": "delta", "logzsol": Uniform(-0.5, 0.0)})),
    ("igm", "inoue14, log_n_hi free", _variant(igm=builders.igm.inoue14(log_n_hi=Uniform(20.0, 22.0)))),
    ("radio", "bell2003 + powerlaw, q_ir free", _variant(radio={"sf": {"type": "bell2003"}, "agn": {"type": "powerlaw"}, "q_ir": Uniform(2.0, 2.8)})),
    ("shock", "frac normalization, frac free", _variant(shock={"type": "mappings", "norm": "frac", "frac": Uniform(0.0, 0.5)})),
    ("agn", "composable, disc and log_lbol free", _variant(agn=agn_dict)),
]  # fmt: skip

print(f"{'group':18s} {'variant':36s} {'free':>4s}  first free parameters")
for group, label, spec_v in VARIANTS:
    names = spec_v.free_params
    print(f"{group:18s} {label:36s} {len(names):4d}  {', '.join(names[:3])}")

# %% [markdown]
# ## Radio emission (SF + AGN)
#
# Radio emission combines star-formation-driven synchrotron (from the FIR–radio
# correlation) and AGN jets. The grammar uses two peer sub-blocks:
# `radio={'sf': {'type': ...}, 'agn': {'type': ...}}`, which is the canonical API.

# %%
groups_radio = {
    "sfh": {"type": "tsnorm", "all_params": Fixed(DEFAULT)},
    "dust_attenuation": {"law": "calzetti", "type": "two_component", "all_params": Fixed(DEFAULT)},
    "neb": {"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
    "radio": {
        "sf": {"type": "bell2003"},  # FIR-radio correlation (Bell 2003)
        "agn": {"type": "powerlaw"},  # AGN radio as power-law
        "q_ir": Uniform(2.0, 2.8),  # Vary FIR-radio correlation
    },
    "redshift": Fixed(REDSHIFT),
}
spec_radio = parse_groups(**groups_radio)
print("Radio free params:", [p for p in spec_radio.free_params if p.startswith("radio_")])

# %% [markdown]
# ## X-ray emission
#
# X-ray emission from hot gas, black-hole accretion, and other sources.
# The `xray` group selects the model type and parametrizes the spectrum. The `yang20`
# model gives X-rays from the X-ray binary population and the AGN corona, the corona
# scaled through the α_ox–L_2500 relation (Lusso & Risaliti 2016).

# %%
groups_xray = {
    "sfh": {"type": "tsnorm", "all_params": Fixed(DEFAULT)},
    "dust_attenuation": {"law": "calzetti", "type": "two_component", "all_params": Fixed(DEFAULT)},
    "neb": {"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
    "xray": {"type": "yang20", "all_params": Fixed(DEFAULT)},
    "redshift": Fixed(REDSHIFT),
}
spec_xray = parse_groups(**groups_xray)

# %% [markdown]
# ## Shock emission (composable with nebular)
#
# Shock-driven line emission (MAPPINGS V models) adds to photoionized nebular
# emission. The shock bucket defaults to all fixed; to free parameters, use
# explicit priors (e.g. `shock={'frac': Uniform(0, 0.9)}`). The `all_params: FREE`
# wildcard is refused for shock, so that a free parameter always has a prior.
# Shock light passes the diffuse dust screen by default (`dust_attenuation`'s
# `shock_screen`). Two normalizations are available: `'frac'` makes `shock_frac`
# the shock's share of the galaxy's total Hβ, and `'lhalpha'` sets an absolute Hα
# luminosity.

# %%
groups_shock_lha = {
    "sfh": {"type": "tsnorm", "all_params": Fixed(DEFAULT)},
    "dust_attenuation": {"law": "calzetti", "type": "two_component", "all_params": Fixed(DEFAULT)},
    "neb": {"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
    "shock": {
        "type": "mappings",
        "norm": "lhalpha",  # Absolute: direct shock Hα luminosity
        "log_lhalpha": Uniform(38.0, 42.0),  # log10(L_Hα / erg/s)
    },
    "redshift": Fixed(REDSHIFT),
}
spec_shock_lha = parse_groups(**groups_shock_lha)
print(
    "Shock (norm='lhalpha') free params:",
    [p for p in spec_shock_lha.free_params if p.startswith("shock_")],
)

# %% [markdown]
# ## Metallicity group
#
# The `met` group selects how metallicity evolves with age. `tengri.list_metallicity_modes()`
# gives the live menu: per-bin, continuity-aware, chemical evolution, gas regulator, and
# tabulated Z(t). The scalar `logzsol` used in the table above is the simplest mode, with
# constant metallicity over lookback time.

# %%
print(f"{len(tengri.list_metallicity_modes())} metallicity modes in the registry.")

# %% [markdown]
# ## Round-trip: build, extract, rebuild
#
# Build a model, extract its structure via `to_groups()`, rebuild from the extracted
# groups, and compare the free parameters. The nested-dict grammar is invertible.

# %%
groups_roundtrip = {
    "sfh": {"type": "tsnorm", "all_params": FREE, "skew": Uniform(-1.0, 1.0)},
    "met": {"type": "delta", "logzsol": Uniform(-0.5, 0.0)},
    "dust_attenuation": {
        "type": "two_component",
        "law": "calzetti",
        "all_params": Fixed(DEFAULT),
        "tau_bc": Fixed(0.5),
        "tau_diff": Fixed(0.3),
    },
    "dust_emission": {"type": "dale2014", "all_params": Fixed(DEFAULT)},
    "neb": {"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
    "igm": {"type": "inoue"},
    "redshift": Uniform(0.01, 0.1),
}
model_rt = SEDModel.build(ssp_data=ssp, observation=observation, **groups_roundtrip)
model_rebuilt = SEDModel.build(
    ssp_data=ssp, observation=observation, **_with_explicit_met(model_rt.spec.to_groups())
)
same = set(model_rt.spec.free_params) == set(model_rebuilt.spec.free_params)
print(
    f"Built: {model_rt.spec.n_free} free params. Rebuilt from to_groups(): {model_rebuilt.spec.n_free}."
)
print(f"Free sets identical: {same}")

# %% [markdown]
# ## SFH family grid
#
# One truth dict per SFH family, all with the same stellar mass. The top panel shows
# each SFR(t) on a linear lookback axis, the middle panel the observed SED of each,
# and the bottom panel the ratio of each SED to the `tsnorm` reference.

# %%
sfh_families = [
    (
        "tsnorm",
        {
            "log_total_mass": np.log10(1e10),
            "peak_lbt_gyr": 3.0,
            "width_gyr": 2.5,
            "skew": 0.2,
            "trunc": 4.0,
        },
    ),
    (
        "dpl",
        {
            "log_total_mass": np.log10(1e10),
            "alpha": 2.0,
            "beta": 1.5,
            "tau_gyr": 2.0,
        },
    ),
    (
        "dexp",
        {
            "log_total_mass": np.log10(1e10),
            "tau_gyr": 2.5,
        },
    ),
    (
        "lnorm",
        {
            "log_total_mass": np.log10(1e10),
            "peak_gyr": 3.0,
            "width_gyr": 0.6,
        },
    ),
    (
        "dirichlet",
        {
            "log_total_mass": np.log10(1e10),
            "z_0": 0.6,
            "z_1": 0.5,
            "z_2": 0.4,
            "z_3": 0.3,
            "z_4": 0.2,
            "z_5": 0.15,
        },
    ),
]
REFERENCE_FAMILY = "tsnorm"
DL_CM = float(cosmology.luminosity_distance(REDSHIFT))
FAMILY_COLORS = plt.cm.tab10(np.arange(len(sfh_families)))


def _family_model(family, truth):
    sfh = {
        "type": family,
        "all_params": Fixed(DEFAULT),
        "met_logzsol": Fixed(-0.1),
        **{name: Fixed(value) for name, value in truth.items()},
    }
    return SEDModel(
        parse_groups(
            sfh=sfh,
            dust_attenuation={
                "type": "two_component",
                "law": "calzetti",
                "all_params": Fixed(DEFAULT),
                "tau_bc": Fixed(0.5),
                "tau_diff": Fixed(0.3),
            },
            dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
            neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(REDSHIFT),
            igm={"type": "none"},
        ),
        ssp,
        observation=observation,
    )


family_rows = {}
for family, truth in sfh_families:
    model = _family_model(family, truth)
    pred = model.predict({})
    sfr_curve = model.predict_sfh({})
    family_rows[family] = {
        "lbt_gyr": np.asarray(sfr_curve["t_gyr"]),
        "sfr": np.asarray(sfr_curve["sfr_mean"]),
        "wave_um": np.asarray(pred.wave_rest) * (1.0 + REDSHIFT) / 1e4,
        "fnu": np.asarray(units.lnu_to_fnu(pred.rest_sed(), DL_CM, REDSHIFT)),
        "mass": float(pred.properties["stellar_mass"]),
    }

masses = {family: row["mass"] for family, row in family_rows.items()}
print("Stellar mass per family [Msun]:", {k: f"{v:.3e}" for k, v in masses.items()})
print(
    f"Shared stellar mass: {np.median(list(masses.values())):.3e} Msun (identical across families: {np.ptp(list(masses.values())) / np.median(list(masses.values())) < 1e-3})"
)

# %%
fig_fam, (ax_sfr, ax_sed, ax_ratio) = plt.subplots(
    3, 1, figsize=(FIG_W_SINGLE, 8.6), sharex=False, gridspec_kw={"height_ratios": [1.0, 1.2, 0.8]}
)
ref = family_rows[REFERENCE_FAMILY]
wave_mask = (ref["wave_um"] >= 0.1) & (ref["wave_um"] <= 30.0)
ratio_stack = []
for (family, _), color in zip(sfh_families, FAMILY_COLORS):
    row = family_rows[family]
    ax_sfr.plot(row["lbt_gyr"], row["sfr"], color=color, lw=1.5, label=family)
    ax_sed.loglog(
        row["wave_um"][wave_mask], row["fnu"][wave_mask], color=color, lw=1.5, label=family
    )
    ratio = row["fnu"][wave_mask] / ref["fnu"][wave_mask]
    ratio_stack.append(ratio)
    ax_ratio.semilogx(row["wave_um"][wave_mask], ratio, color=color, lw=1.3, label=family)

ax_sfr.set_xlim(0.0, 13.8)
ax_sfr.set_ylim(0.0, None)
ax_sfr.set_xlabel("lookback time  [Gyr]")
ax_sfr.set_ylabel(r"SFR  [$M_\odot$ yr$^{-1}$]")
ax_sfr.legend(frameon=False, fontsize=8)
ax_sed.set_xlim(0.1, 30.0)
ax_sed.set_xlabel(r"observed wavelength  [$\mu$m]")
ax_sed.set_ylabel(r"$F_\nu$  [erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$]")
ax_sed.legend(frameon=False, fontsize=8)
ax_ratio.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax_ratio.axhline(1.0, color=C_TRUTH, lw=0.9, ls="--")
ax_ratio.set_xlim(0.1, 30.0)
ratio_lo, ratio_hi = np.min(ratio_stack), np.max(ratio_stack)
ax_ratio.set_yscale("log")
ax_ratio.set_ylim(10 ** (np.log10(ratio_lo) - 0.1), 10 ** (np.log10(ratio_hi) + 0.1))
ax_ratio.yaxis.set_major_formatter(FormatStrFormatter("%g"))
ax_ratio.yaxis.set_minor_formatter(NullFormatter())
ax_ratio.set_xlabel(r"observed wavelength  [$\mu$m]")
ax_ratio.set_ylabel(f"ratio to {REFERENCE_FAMILY}")
fig_fam.tight_layout()
fig_fam.savefig(FIG_DIR / "04_sfh_family_grid.png", dpi=300, bbox_inches="tight")
fig_fam.savefig(FIG_DIR / "04_sfh_family_grid.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Vary the dust attenuation law
#
# SFH fixed at tsnorm, sweep the attenuation law. Only the `law` value changes between
# models. Swapping it re-declares the relevant dust parameters automatically. The figure
# and table below show what each law does to the spectrum.

# %% [markdown]
# ### Attenuation laws on the spectrum
#
# The curve each law imposes on the model SED, as A_λ = −2.5 log₁₀(F_λ,attenuated / F_λ,intrinsic), with the same SFH and screen for every law. The left panel covers the optical to near-IR, and the right panel zooms on the 2175 Å bump. At their default parameters, `calzetti` and `salim` give the same curve, so only `calzetti` is drawn.

# %%
DUST_FIGURE_LAWS = ["calzetti", "kriek_conroy", "cardelli", "smc", "lmc", "power_law"]
DUST_FIGURE_COLORS = {
    "calzetti": C_POST,
    "kriek_conroy": "#2e7ab0",
    "cardelli": "#d17a22",
    "smc": "#2a9d8f",
    "lmc": "#8e44ad",
    "power_law": "#a02c2c",
}


def _dust_model(dust_attenuation):
    """Model with a fixed tsnorm SFH and the given attenuation group, continuum only."""
    return SEDModel(
        parse_groups(
            sfh={
                "type": "tsnorm",
                "all_params": Fixed(DEFAULT),
                "met_logzsol": Fixed(-0.1),
                "log_total_mass": Fixed(np.log10(1e10)),
                "peak_lbt_gyr": Fixed(3.0),
                "width_gyr": Fixed(2.5),
                "skew": Fixed(0.2),
                "trunc": Fixed(4.0),
            },
            dust_attenuation=dust_attenuation,
            dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
            neb={"type": "none"},  # no nebular lines, so the ratio is the continuum alone
            redshift=Fixed(REDSHIFT),
            igm={"type": "none"},
        ),
        ssp,
        observation=observation,
    )


def _screen(law, tau_bc, tau_diff):
    return {
        "type": "two_component",
        "law": law,
        "all_params": Fixed(DEFAULT),
        "tau_bc": Fixed(tau_bc),
        "tau_diff": Fixed(tau_diff),
    }


LAMBDA_V_AA, LAMBDA_BUMP_AA = 5500.0, 2175.0
intrinsic_pred = _dust_model(_screen("calzetti", 0.0, 0.0)).predict({})
wave_rest_aa = np.asarray(intrinsic_pred.wave_rest)
f_intrinsic = np.asarray(intrinsic_pred.rest_sed())

attenuation_mag = {}
for law in DUST_FIGURE_LAWS:
    pred = _dust_model(_screen(law, 0.5, 0.3)).predict({})
    if not np.array_equal(np.asarray(pred.wave_rest), wave_rest_aa):
        raise ValueError(f"wavelength grid of law {law!r} differs from the intrinsic grid")
    ok = (f_intrinsic > 0) & (np.asarray(pred.rest_sed()) > 0)
    a_lambda = np.full_like(wave_rest_aa, np.nan)
    a_lambda[ok] = -2.5 * np.log10(np.asarray(pred.rest_sed())[ok] / f_intrinsic[ok])
    attenuation_mag[law] = a_lambda

print(f"{'law':14s} {'A(5500 Å)':>10s} {'A(2175 Å)':>10s}  [mag, tau_bc = 0.5, tau_diff = 0.3]")
for law, a_lambda in attenuation_mag.items():
    a_v = np.interp(LAMBDA_V_AA, wave_rest_aa, a_lambda)
    a_bump = np.interp(LAMBDA_BUMP_AA, wave_rest_aa, a_lambda)
    print(f"{law:14s} {a_v:10.3f} {a_bump:10.3f}")

# %%
fig_dust, (ax_opt, ax_uv) = plt.subplots(
    1,
    2,
    figsize=(FIG_W_WIDE, 4.2),
    gridspec_kw={"width_ratios": [1.4, 1.0]},
    constrained_layout=True,
)
wave_um = wave_rest_aa / 1e4
for law in DUST_FIGURE_LAWS:
    color = DUST_FIGURE_COLORS[law]
    for ax in (ax_opt, ax_uv):
        ax.plot(wave_um, attenuation_mag[law], color=color, lw=1.5, label=law)
ax_opt.set_xscale("log")
ax_opt.set_xlim(0.09, 2.0)
ax_opt.set_ylim(0.0, 3.0)
ax_opt.set_xlabel(r"rest wavelength  [$\mu$m]")
ax_opt.set_ylabel(r"$A_\lambda$  [mag]")
ax_opt.legend(frameon=False, fontsize=8, loc="upper right")
ax_uv.set_xlim(0.15, 0.32)
ax_uv.set_ylim(0.0, 3.5)
ax_uv.axvline(LAMBDA_BUMP_AA / 1e4, color="0.3", ls=":", lw=1.0)
ax_uv.text(LAMBDA_BUMP_AA / 1e4 + 0.002, 3.2, "2175 Å", fontsize=8, color="0.3")
ax_uv.set_xlabel(r"rest wavelength  [$\mu$m]")
ax_uv.set_ylabel(r"$A_\lambda$  [mag]")
fig_dust.savefig(FIG_DIR / "04_dust_law_grid.png", dpi=300, bbox_inches="tight")
fig_dust.savefig(FIG_DIR / "04_dust_law_grid.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Vary the dust emission model
#
# Four IR templates with different assumptions: empirical energy balance
# (Dale 2014), semi-analytic grain physics (Draine & Li 2007), an observed-SED
# fit (Casey 2012), and a parametric modified blackbody. Each is one line in
# the `dust_emission` group. Every template below is evaluated with the same SFH and screen.

# %%
DUST_EMISSIONS = ["dale2014", "draine_li2007", "casey2012", "modified_blackbody"]
emission_models = {
    name: SEDModel(
        parse_groups(
            sfh={
                "type": "tsnorm",
                "all_params": Fixed(DEFAULT),
                "met_logzsol": Fixed(-0.1),
                "log_total_mass": Fixed(np.log10(1e10)),
                "peak_lbt_gyr": Fixed(3.0),
                "width_gyr": Fixed(2.5),
                "skew": Fixed(0.2),
                "trunc": Fixed(4.0),
            },
            dust_attenuation=_screen("calzetti", 0.5, 0.3),
            dust_emission={"type": name, "all_params": Fixed(DEFAULT)},
            neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
            redshift=Fixed(REDSHIFT),
            igm={"type": "none"},
        ),
        ssp,
        observation=observation,
    )
    for name in DUST_EMISSIONS
}

# %% [markdown]
# ### Energy balance
#
# With the default `dust_eta_balance = 1`, the re-emitted IR luminosity must equal the
# luminosity absorbed by dust. The check reads both keys from the forward state.

# %%
balance = {}
for name, model in emission_models.items():
    derived = model.predict_state({}).derived
    balance[name] = (float(derived["L_ir"]), float(derived["L_absorbed"]))
ratios = {name: l_ir / l_abs for name, (l_ir, l_abs) in balance.items()}
print(
    "L_ir / L_absorbed: "
    + ", ".join(f"{name} {ratio:.4f}" for name, ratio in ratios.items())
    + f"  (largest deviation from 1: {max(abs(r - 1.0) for r in ratios.values()):.1e})"
)

# %%
fig_em, ax_em = plt.subplots(figsize=(FIG_W_SINGLE, 4.4), constrained_layout=True)
emission_colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(DUST_EMISSIONS)))
curves_em, ir_curves = {}, {}
for name in DUST_EMISSIONS:
    pred = emission_models[name].predict({})
    wave_um_em = np.asarray(pred.wave_rest) / 1e4
    nu = 2.99792458e18 / np.asarray(pred.wave_rest)
    curves_em[name] = (wave_um_em, nu * np.asarray(pred.rest_sed()))
    state = emission_models[name].predict_state({})
    nu_state = 2.99792458e18 / np.asarray(state.wave)
    ir_curves[name] = (
        np.asarray(state.wave) / 1e4,
        nu_state * np.asarray(state.derived["sed_dust_ir"]),
    )
ir_max = max(np.max(nu_ir[w_ir >= 10.0]) for w_ir, nu_ir in ir_curves.values())
all_max = max(np.max(nu_l) for _, nu_l in curves_em.values())
for (name, (w, nu_l)), color in zip(curves_em.items(), emission_colors):
    w_ir, nu_ir = ir_curves[name]
    in_ir = w_ir >= 10.0
    peak_um = w_ir[in_ir][np.argmax(nu_ir[in_ir])]
    ax_em.loglog(w, nu_l, color=color, lw=1.5, label=f"{name} (IR peak {peak_um:.0f} μm)")
ax_em.set_xlim(0.1, 1000.0)
ax_em.set_ylim(ir_max * 1e-3, all_max * 2.0)
ax_em.set_xlabel(r"rest wavelength  [$\mu$m]")
ax_em.set_ylabel(r"$\nu L_\nu$  [erg s$^{-1}$]")
ax_em.legend(frameon=False, fontsize=8, loc="lower left")
fig_em.savefig(FIG_DIR / "04_dust_emission_grid.png", dpi=300, bbox_inches="tight")
fig_em.savefig(FIG_DIR / "04_dust_emission_grid.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Free vs fixed parameters
#
# The same physical model with different parameters freed. The wildcard
# directives set the free/fixed status; `summary()` shows the result.

# %%
groups_ref = {
    "sfh": {"type": "tsnorm", "all_params": FREE},
    "met": {"type": "delta", "logzsol": Fixed(-0.1)},
    "dust_attenuation": dict(DUST_FREE),
    "dust_emission": {"type": "dale2014", "all_params": Fixed(DEFAULT)},
    "redshift": Uniform(0.01, 0.1),
    "igm": {"type": "none"},
}
spec_ref = parse_groups(**groups_ref)
print("Model Summary (using Parameters.summary_str()):")
print(spec_ref.summary_str())

# %%
spec_free_z = parse_groups(**{**groups_ref, "redshift": Uniform(0.01, 0.1)})
spec_fixed_z = parse_groups(**{**groups_ref, "redshift": Fixed(REDSHIFT)})
print(
    f"Free redshift : {len(spec_free_z.free_params):2d} free params, 'redshift' free: {'redshift' in spec_free_z.free_params}"
)
print(
    f"Fixed redshift: {len(spec_fixed_z.free_params):2d} free params, 'redshift' free: {'redshift' in spec_fixed_z.free_params}"
)

# %% [markdown]
# ## Prior-predictive fan
#
# A model's free parameters are the ones its prior covers. The fan below draws thirty
# parameter sets from the prior with `spec.sample`, and shows what those draws predict.
# Three groups are free here (SFH, metallicity, dust); the redshift and the emission and nebular blocks are fixed.
# The shaded band is the 16–84% range of the draws, and the lines are the draws themselves.

# %%
FAN_N = 30
fan_model = SEDModel(
    parse_groups(
        sfh={"type": "dpl", "all_params": FREE, "log_total_mass": Uniform(9.5, 10.5)},
        met={"type": "delta", "logzsol": FREE},
        dust_attenuation=dict(DUST_FREE),
        dust_emission={"type": "dale2014", "all_params": Fixed(DEFAULT)},
        neb={"type": "cue", "ionizing_combine": "per_age", "all_params": Fixed(DEFAULT)},
        redshift=Fixed(REDSHIFT),
        igm={"type": "none"},
    ),
    ssp,
    observation=observation,
)
print(f"{len(fan_model.spec.free_params)} free parameters: {fan_model.spec.free_params}")
draws = [fan_model.spec.sample(key) for key in jax.random.split(jax.random.PRNGKey(7), FAN_N)]

sfh_lines, sed_lines = [], []
for params in draws:
    curve = fan_model.predict_sfh(params)
    sfh_lines.append((np.asarray(curve["t_gyr"]), np.asarray(curve["sfr_mean"])))
    pred = fan_model.predict(params)
    sed_lines.append(np.asarray(units.lnu_to_fnu(pred.rest_sed(), DL_CM, REDSHIFT)))
sed_wave_um = np.asarray(pred.wave_rest) * (1.0 + REDSHIFT) / 1e4
sed_stack = np.vstack(sed_lines)
sed_lo, sed_hi = np.percentile(sed_stack, [16, 84], axis=0)

fig_fan, (ax_f_sfr, ax_f_sed) = plt.subplots(
    1, 2, figsize=(FIG_W_WIDE, 4.2), constrained_layout=True
)
for t_gyr, sfr in sfh_lines:
    ax_f_sfr.plot(t_gyr, sfr, color=C_POST, lw=0.8, alpha=0.35)
ax_f_sfr.set_xlim(0.0, 13.8)
ax_f_sfr.set_yscale("log")
peaks = [float(np.max(sfr)) for _, sfr in sfh_lines]
ax_f_sfr.set_ylim(1e-3 * np.median(peaks), 2.0 * np.max(peaks))
ax_f_sfr.set_xlabel("lookback time  [Gyr]")
ax_f_sfr.set_ylabel(r"SFR  [$M_\odot$ yr$^{-1}$]")
ax_f_sfr.text(
    0.03, 0.97, f"{FAN_N} prior draws", transform=ax_f_sfr.transAxes, va="top", fontsize=9
)

mask_fan = (sed_wave_um >= 0.1) & (sed_wave_um <= 30.0)
ax_f_sed.fill_between(
    sed_wave_um[mask_fan],
    sed_lo[mask_fan],
    sed_hi[mask_fan],
    color=C_POST,
    alpha=0.25,
    lw=0,
    label="16–84%",
)
for line in sed_lines:
    ax_f_sed.loglog(sed_wave_um[mask_fan], line[mask_fan], color=C_POST, lw=0.7, alpha=0.3)
ax_f_sed.set_xlim(0.1, 30.0)
ax_f_sed.set_ylim(
    float(np.percentile(sed_lo[mask_fan], 2)),
    10.0 * float(np.max(sed_hi[mask_fan])),
)
ax_f_sed.set_xlabel(r"observed wavelength  [$\mu$m]")
ax_f_sed.set_ylabel(r"$F_\nu$  [erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$]")
ax_f_sed.legend(frameon=False, fontsize=8, loc="lower left")
fig_fan.savefig(FIG_DIR / "04_prior_predictive_fan.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Forward-model timing
#
# The first call compiles the forward model, and later calls reuse the compiled program.
# The timings below separate the two, and every call is synchronized before the clock stops.

# %%
groups_perf = {
    "sfh": {
        "type": "tsnorm",
        "met_logzsol": Fixed(-0.1),
        "log_total_mass": Fixed(np.log10(1e10)),
        "peak_lbt_gyr": Fixed(3.0),
        "width_gyr": Fixed(2.5),
        "skew": Fixed(0.2),
        "trunc": Fixed(4.0),
    },
    "dust_attenuation": {
        "type": "two_component",
        "law": "calzetti",
        "all_params": Fixed(DEFAULT),  # deliberately all-fixed for this demo
        "tau_bc": FREE,
        "tau_diff": Fixed(0.3),
    },
    "dust_emission": {"type": "dale2014", "all_params": Fixed(DEFAULT)},
    "redshift": Fixed(REDSHIFT),
    "igm": {"type": "none"},
}
model_perf = SEDModel(parse_groups(**groups_perf), ssp, observation=observation)


def _predict(tau_bc):
    return jax.block_until_ready(model_perf.predict_photometry({"dust_tau_bc": tau_bc}))


t0 = time.perf_counter()
_predict(0.5)
t_compile = time.perf_counter() - t0

for tau in (0.5, 0.51, 0.52):  # warm up the call path before timing
    _predict(tau)
warm_times = []
for tau in np.linspace(0.4, 0.6, 9):
    t0 = time.perf_counter()
    _predict(float(tau))
    warm_times.append(time.perf_counter() - t0)
t_warm = float(np.median(warm_times))

n_iter = 50
t0 = time.perf_counter()
for i in range(n_iter):
    _predict(0.5 + 0.01 * np.sin(i / 10.0))
t_loop = (time.perf_counter() - t0) / n_iter

print("Forward-model timing (CPU)")
print(f"  first call (includes compile): {t_compile * 1e3:8.1f} ms")
print(f"  warm call, median of 9:        {t_warm * 1e3:8.2f} ms")
print(f"  warm call, mean of {n_iter} in a loop: {t_loop * 1e3:8.2f} ms")
print(f"  compile cost in warm calls:    {t_compile / t_warm:8.0f}x")

# %% [markdown]
# A `vmap` over parameters evaluates a whole batch of parameter sets in one compiled call, which is the faster route for a sensitivity study or a prior-predictive sweep.

# %% [markdown]
# ## Where to go next
#
# Key methods and entry points worth remembering:
#
# - `recipes.*()`: curated starting points
# - `SEDModel.build(..., filters=...)`: build and evaluate in one line
# - `model.spec.to_groups()`: pull the structure back out to edit
# - `model.spec.summary_str()`: where each parameter value came from
#
# From here, the [`quickstart`](00_quickstart.py)
# runs a real fit and reads its posterior;
# [`06_fitting_spectroscopy`](06_fitting_spectroscopy.py) breaks age, dust,
# and metallicity degeneracies with a spectrum. Stochastic SFHs live
# under `sfh={'type': ['dpl', 'field'], ...}`; AGN under
# `agn={'disc': ..., 'torus': ...}`. Build your own component, register it,
# and the parameter tracking and forward model pick it up unchanged.
