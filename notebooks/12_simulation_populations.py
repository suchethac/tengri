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
# # Forward modeling galaxy populations
#
# ## What you will do
# Compute broadband photometry and emission-line fluxes for a simulated galaxy population from star-formation and metallicity histories. Each galaxy's histories are given as arrays (not fitted parameters), and you will generate observables for the whole population in one vectorized pass.
#
# ## What you need
# An SSP grid with baked-in nebular emission (wNE), simulated or tabular star-formation and metallicity histories for N galaxies, and a filter set, without priors or fitting.
#
# ## What you will have
# Photometry and emission-line fluxes for the population, derived physical properties (stellar mass, SFR), the main sequence and color-mass diagram of the mock, and a measured account of how batch width, the nebular backend, the wavelength lookup table and precision change the cost.
#
# ---
#
# A simulation provides star-formation and metallicity histories as arrays for each galaxy, not fitted parameters. The goal is broadband photometry and emission-line fluxes for all of them, as fast as the hardware allows. There is no fitting: the tables are the model. The working code occupies the first three sections; section 4 shows how to vectorize the call yourself, and section 5 measures the four choices that set the speed. Every throughput figure below is measured on the machine that ran this page. A GPU or a larger machine will give different numbers, and this page does not measure one.

# %%
from _plot_style import C_DATA, C_POST, C_TRUTH, FIG_W_SINGLE, FIG_W_WIDE, machine_label, readable_log
from _setup import FIG_DIR, effective_wavelengths_um, quiet

quiet()

import gc
import resource
import sys
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np

import jax
import jax.numpy as jnp

import tengri
from tengri import (
    Catalog,
    DEFAULT,
    Fixed,
    FREE,
    ForwardModel,
    Observation,
    Photometry,
    plot,
    SEDModel,
    WavePrecomp,
)
from tengri.utils.cosmology import age_at_z, luminosity_distance
from tengri.utils.magnitudes import fnu_to_ab_mag
from tengri.utils.physics_constants import LOG10_ZSUN

plot.setup_style()
print(f"JAX backend: {jax.devices()[0].platform}   x64: {jax.config.jax_enable_x64}")

# %% [markdown]
# ## 1. The model
#
# Four choices set the speed, and section 5 measures each one: the nebular backend (baked
# into the templates, or a live photoionization model), the wavelength treatment (the
# `WavePrecomp` lookup table or the exact wavelength grid), the batch width (how many galaxies
# go through one vectorized call), and the precision (float64 or float32).

# %%
Z_OBS = 0.1  # snapshot redshift
T_OBS = float(age_at_z(Z_OBS))  # age of the universe there [Gyr]

# wNE = "with nebular emission": lines and nebular continuum are baked into the
# SSP templates. This is the fast configuration AND the one that gives you
# emission lines from a fixed gas state.
ssp = tengri.load_ssp("prsc_miles_chabrier_wNE", download=True)

BANDS = [f"sdss_{b}" for b in "ugriz"] + [f"lsst_{b}" for b in "ugrizy"]
phot = Photometry.from_names(BANDS)
LAM_EFF_UM = np.asarray(effective_wavelengths_um(phot))

PRECOMP = WavePrecomp()  # the SSP x filter lookup table; see section 5b


def build_model(approx=PRECOMP, neb=None):
    """The forward operator. Defaults are the fast configuration.

    Pass ``approx=None`` for the exact wavelength-grid path (section 5b).
    """
    sed = SEDModel.build(
        ssp_data=ssp,
        observation=Observation(photometry=phot),
        redshift=Fixed(Z_OBS),
        sfh={"type": "table"},  # SFH arrives at runtime, as data
        met={"type": "table", "all_params": Fixed(DEFAULT)},  # so does the stellar metallicity
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        neb=neb
        or {
            "type": "ssp",
            "all_params": Fixed(DEFAULT),
        },  # baked into the SSP: zero per-galaxy cost
        approx=approx,  # SSP x filter LUT, or None for the exact path
    )
    return ForwardModel.build(sed=sed)


fwd = build_model()
print(f"{phot.n_filters} bands   free parameters: {fwd.spec.free_params}")

# %% [markdown]
# ## 2. The histories
#
# Replace `simulation_snapshot` with your reader. Only three things matter:
# the shapes, the units, and `met_unit=`: declare it, because `Z = 2e-4` is a
# legal value both as a mass fraction and as log10(Z/Z☉), and reading one as
# the other is a silent factor of ~70.
#
# The stand-in below has physical structure so that the population has a trend to show. More
# massive galaxies form earlier and their star formation declines on a shorter timescale. The
# metallicity follows a mass-metallicity relation, and the gas-phase metallicity uses the same
# relation, so that the emission-line ratios vary across the population.

# %%
N_T = 96
Z_SUN_MASS_FRAC = 10**LOG10_ZSUN  # solar metal mass fraction, the model's log10(Z/Zsun) reference
SSFR_FLOOR = 1e-13  # [1/yr]; quenched galaxies are drawn at this floor in log sSFR


def simulation_snapshot(n_galaxies, seed=11):
    """Stand-in for your snapshot reader: t [Gyr], SFR [Msun/yr], Z (mass fraction).

    Mass sets the formation time, the decay timescale and the metallicity. Massive galaxies
    form earlier, decline faster and are more metal-rich, with scatter in each relation.
    """
    rng = np.random.default_rng(seed)
    log_mass = rng.uniform(8.5, 11.5, n_galaxies)
    x = (log_mass - 8.5) / 3.0  # 0 at the low-mass edge, 1 at the high-mass edge
    t_form = np.clip(3.5 - 1.5 * x + rng.normal(0.0, 0.4, n_galaxies), 0.3, 4.0)
    tau = 10 ** (1.3 - 1.1 * x + rng.normal(0.0, 0.15, n_galaxies))  # [Gyr]

    t_gyr = np.linspace(0.05, T_OBS, N_T)
    since = np.clip(t_gyr[None, :] - t_form[:, None], 0.0, None)
    sfr = (since / tau[:, None]) * np.exp(-since / tau[:, None])
    dt_yr = np.gradient(t_gyr) * 1e9
    sfr *= (10**log_mass / (sfr * dt_yr[None, :]).sum(axis=1))[:, None]

    formed_fraction = np.cumsum(sfr * dt_yr[None, :], axis=1) / (10**log_mass)[:, None]
    log_z_final = np.clip(0.35 * (log_mass - 10.5) + rng.normal(0.0, 0.1, n_galaxies), -1.2, 0.3)
    z_final = Z_SUN_MASS_FRAC * 10**log_z_final
    met = z_final[:, None] * np.sqrt(np.clip(formed_fraction, 1e-6, 1.0))
    return dict(t_gyr=t_gyr, sfr=sfr, met=met, log_mass=log_mass)


def history_columns(sfr_t, met_t, t_gyr):
    """Table columns for the vectorized forward pass, one row per galaxy.

    The keys are the model's own history parameters. Metallicity enters as log10(Z/Z_sun),
    the convention the table parameter uses.
    """
    n = sfr_t.shape[0]
    return {
        "sfh_t_gyr": np.tile(t_gyr, (n, 1)),
        "sfh_sfr": sfr_t,
        "met_history": np.log10(met_t) - LOG10_ZSUN,
    }


snap = simulation_snapshot(500)

# Simulations go below the SSP grid's lowest metallicity node at early times.
# Off-grid values are CLIPPED inside JIT where nothing can raise, so ingest
# refuses them by default. Clip deliberately, or pass on_out_of_grid='warn'.
Z_FLOOR = 10 ** np.asarray(ssp.ssp_lgmet).min()
met = np.maximum(snap["met"], Z_FLOOR)
print(f"SFR {snap['sfr'].shape}   Z {met.shape}   floored {(snap['met'] < Z_FLOOR).mean():.0%}")

# %% [markdown]
# ## 3. Predict photometry and lines
#
# `Catalog.from_histories` validates eagerly, then `simulate` runs the population
# as one vectorized program. Photometry, emission lines, and derived properties all
# come from a single pass.
#
# With baked-in nebular, line fluxes come from `lines=(...)`. Asking for them as
# `properties=(...)` returns **NaN**: that channel needs a live photoionization
# backend (section 5a). The wNE grid fixes gas-phase metallicity and ionization
# parameter; varying either requires a live backend.

# %%
LINES = ("Halpha", "Hbeta", "OIII_5007", "NII_6584", "SII_6717")
PROPS = ("stellar_mass", "sfr_100myr", "ssfr", "mass_weighted_metallicity")

cat = Catalog.from_histories(
    fwd,
    t_gyr=snap["t_gyr"],  # (n_t,)   shared grid, broadcast
    sfr=snap["sfr"],  # (N, n_t)
    met=met,  # (N, n_t) stellar metallicity history
    met_unit="z_mass_fraction",  # declared, never guessed
)

mock = cat.simulate(lines=LINES, properties=PROPS, chunk_size=128)

flux = mock.photometry  # (N, n_bands) erg/s/cm2/Hz
props = {k: np.asarray(v) for k, v in mock.properties.items()}
lines = {k: np.asarray(v) for k, v in mock.lines.items()}

print(f"photometry {flux.shape}   lines {list(lines)}   properties {list(props)}")
print(
    f"log M* in  {snap['log_mass'].min():.2f}..{snap['log_mass'].max():.2f}   "
    f"out {np.log10(props['stellar_mass']).min():.2f}.."
    f"{np.log10(props['stellar_mass']).max():.2f}"
)
print(
    f"max |log M* recovered - input| = "
    f"{np.abs(np.log10(props['stellar_mass']) - snap['log_mass']).max():.1e} dex"
)

# %% [markdown]
# The mass round-trips to the precision printed above: two different quadratures
# of the same table, not a disagreement about what the table says.
#
# The sanity check worth doing on any mock: emission lines should follow the recent
# star formation that powers them. The right panel shows the H$\alpha$ flux from the baked-in
# grid against the 100 Myr SFR, with the Kennicutt (1998) calibration drawn as a dashed line.
# The calibration assumes a Salpeter IMF, while the mock uses Chabrier, and the observed line
# also carries dust attenuation. This page does not separate those two effects, so the points
# are compared with the line as a guide, not as a calibration test.

# %%
SFR_PER_HA_LUM = 7.9e-42  # Kennicutt (1998): SFR [Msun/yr] = 7.9e-42 L(Halpha) [erg/s]
d_l_cm = float(luminosity_distance(Z_OBS))
sfr_axis = np.geomspace(
    props["sfr_100myr"][props["sfr_100myr"] > 0].min(), props["sfr_100myr"].max(), 100
)
ha_kennicutt = sfr_axis / SFR_PER_HA_LUM / (4 * np.pi * d_l_cm**2)  # flux [erg/s/cm^2]

fig, axes = plt.subplots(1, 3, figsize=(FIG_W_WIDE, 3.8))

_order = np.argsort(snap["log_mass"])[::25]
axes[0].plot(snap["t_gyr"], snap["sfr"][_order].T, lw=1)
axes[0].set(
    xlabel="cosmic time [Gyr]",
    ylabel=r"SFR [M$_\odot$/yr]",
    yscale="log",
    ylim=(1e-3, 3e2),
    title="input: SFH",
)

axes[1].plot(snap["t_gyr"], met[_order].T, lw=1)
axes[1].axhline(Z_SUN_MASS_FRAC, color="0.3", ls=":", lw=1)
axes[1].set(
    xlabel="cosmic time [Gyr]",
    ylabel="$Z$ (mass fraction)",
    yscale="log",
    title=r"input: Z(t)   [dotted = Z$_\odot$]",
)

sc = axes[2].scatter(
    props["sfr_100myr"],
    lines["Halpha"],
    s=8,
    alpha=0.7,
    lw=0,
    c=snap["log_mass"],
    cmap="plasma",
)
axes[2].plot(sfr_axis, ha_kennicutt, color=C_TRUTH, lw=1.2, ls="--",
             label="Kennicutt (1998)")
axes[2].set(
    xscale="log",
    yscale="log",
    xlim=(sfr_axis[0], sfr_axis[-1]),
    xlabel=r"SFR$_{100\,\rm Myr}$ [M$_\odot$/yr]",
    ylabel=r"H$\alpha$ flux [erg/s/cm$^2$]",
    title=r"output: H$\alpha$ tracks SFR",
)
axes[2].legend(frameon=False, fontsize=8, loc="upper left")
fig.colorbar(sc, ax=axes[2], label=r"log M$_\star$ [M$_\odot$]")
fig.tight_layout()
fig.savefig(FIG_DIR / "12_in_out.png", dpi=140)
plt.show()

# %% [markdown]
# ### From histories to observables, for three galaxies
#
# Three galaxies picked from the population at the 90th, 50th and 5th percentiles of specific SFR.
# The legend gives each one's log sSFR and its present-to-peak SFR ratio. The left panel shows the
# input SFH. The right panel shows the predicted observed-frame SED from
# the same histories, with the band fluxes that `predict_photometry` returns for the same
# galaxy.

# %%
log_ssfr_floored = np.log10(np.maximum(props["ssfr"], SSFR_FLOOR))
n_floored = int(np.sum(props["ssfr"] < SSFR_FLOOR))
order_ssfr = np.argsort(log_ssfr_floored)
n_pop = len(order_ssfr)
# three galaxies at the 90th, 50th and 5th percentiles of sSFR, ordered high, middle, low
EX_IDX = [int(order_ssfr[int(q * n_pop)]) for q in (0.90, 0.50, 0.05)]
sfr_peak = snap["sfr"].max(axis=1)
sfr_now = snap["sfr"][:, -1]
EX_COLORS = ("#9467bd", "#ff7f0e", "#2ca02c")  # neutral qualitative trio, same in both panels
ex_cols = history_columns(snap["sfr"], met, snap["t_gyr"])


WAVE_OBS_AA = np.geomspace(3000.0, 11000.0, 300)
UJY = 1e29  # erg/s/cm^2/Hz -> μJy

fig, (a_h, a_s) = plt.subplots(1, 2, figsize=(FIG_W_WIDE, 4.4))
ex_labels = ("high sSFR", "middle sSFR", "low sSFR")
for name, i, col in zip(ex_labels, EX_IDX, EX_COLORS):
    label = (
        f"{name}: log sSFR = {log_ssfr_floored[i]:.1f}, "
        f"SFR now / peak = {sfr_now[i] / sfr_peak[i]:.2f}"
    )
    a_h.plot(snap["t_gyr"], snap["sfr"][i], color=col, lw=1.8, label=label)
    row = {k: v[i] for k, v in ex_cols.items()}
    # The photometry-only model has no spectroscopy channel, so the SED comes from the forward
    # spectrum directly. Prediction.obs_sed() is refused for table histories.
    sed = np.asarray(fwd.predict_spectrum(row, wave_obs=jnp.asarray(WAVE_OBS_AA)))
    bands = np.asarray(fwd.predict_photometry(row))
    a_s.plot(WAVE_OBS_AA / 1e4, sed * UJY, color=col, lw=1.4, label=name)
    a_s.plot(LAM_EFF_UM, bands * UJY, "o", ms=5, mec="white", mew=0.5, color=col)
a_h.set(
    xlabel="cosmic time [Gyr]",
    ylabel=r"SFR [M$_\odot$/yr]",
    yscale="log",
    title="input: SFH",
)
a_s.set(
    xscale="log",
    yscale="log",
    xlabel=r"observed wavelength [$\mu$m]",
    ylabel=r"$F_\nu$ [$\mu$Jy]",
    title=f"output: SED at z = {Z_OBS}; dots are band fluxes",
)
readable_log(a_s)
readable_log(a_s, axis="x")
handles, labels = a_h.get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, fontsize=8.5, ncol=3, loc="lower center",
           bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(FIG_DIR / "12_histories_to_observables.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ### The population on the main sequence and in color-mass
#
# The same simulated population, read as a galaxy survey would read it. Left: the
# star-forming main sequence, the relation between stellar mass and the SFR averaged over
# the last 100 Myr. The dashed line is the main-sequence relation of Speagle, Steinhardt, Capak
# & Silverman (2014, ApJS 214, 15; arXiv:1405.2041), evaluated at the age of the universe at
# this redshift. Right: the color-mass diagram, with
# the observed-frame SDSS $g - r$ color from the photometry above. Shaded bands are the 16 to
# 84 percent range in each stellar-mass bin, and the line is the median. Points are colored by
# log sSFR, floored at the value printed above.

# %%
mass = props["stellar_mass"]
sfr100 = props["sfr_100myr"]
log_m = np.log10(mass)
mag_g = np.asarray(fnu_to_ab_mag(flux[:, BANDS.index("sdss_g")]))
mag_r = np.asarray(fnu_to_ab_mag(flux[:, BANDS.index("sdss_r")]))
g_minus_r = mag_g - mag_r

ok_sfr = (sfr100 > 0) & np.isfinite(log_m)
ok_col = ok_sfr & np.isfinite(g_minus_r)
bins = np.arange(8.5, 11.76, 0.25)
centers = 0.5 * (bins[1:] + bins[:-1])


def binned_percentiles(x, y, min_count=5):
    """16/50/84 percentiles of y in bins of x; NaN where a bin holds fewer than min_count."""
    idx = np.digitize(x, bins) - 1
    out = np.full((3, len(centers)), np.nan)
    for i in range(len(centers)):
        sel = idx == i
        if sel.sum() >= min_count:
            out[:, i] = np.percentile(y[sel], [16, 50, 84])
    return out


ms_x = np.linspace(bins[0], bins[-1], 60)
ms_speagle = (0.84 - 0.026 * T_OBS) * ms_x - (6.51 - 0.11 * T_OBS)  # log SFR [Msun/yr]

fig, (a_ms, a_cm) = plt.subplots(1, 2, figsize=(FIG_W_WIDE, 4.6))
sc_ms = a_ms.scatter(
    log_m[ok_sfr], np.log10(sfr100[ok_sfr]), c=log_ssfr_floored[ok_sfr], cmap="viridis",
    s=10, lw=0, alpha=0.85,
)
ms_band = binned_percentiles(log_m[ok_sfr], np.log10(sfr100[ok_sfr]))
a_ms.fill_between(centers, ms_band[0], ms_band[2], color=C_POST, alpha=0.25, lw=0,
                  label="16-84% in mass bins")
a_ms.plot(centers, ms_band[1], "-", color=C_POST, lw=1.6, label="median")
a_ms.plot(ms_x, ms_speagle, "--", color=C_TRUTH, lw=1.2, label="Speagle+14 main sequence")
a_ms.legend(frameon=False, fontsize=8, loc="lower right")
a_ms.set(
    xlabel=r"log $M_\star$ [M$_\odot$]",
    ylabel=r"log SFR$_{100\,\rm Myr}$ [M$_\odot$/yr]",
    title="Star-forming main sequence",
)

sc_cm = a_cm.scatter(
    log_m[ok_col], g_minus_r[ok_col], c=log_ssfr_floored[ok_col], cmap="viridis", s=10, lw=0,
    alpha=0.85,
)
cm_band = binned_percentiles(log_m[ok_col], g_minus_r[ok_col])
a_cm.fill_between(centers, cm_band[0], cm_band[2], color=C_POST, alpha=0.25, lw=0,
                  label="16-84% in mass bins")
a_cm.plot(centers, cm_band[1], "-", color=C_POST, lw=1.6, label="median")
a_cm.legend(frameon=False, fontsize=8, loc="lower right")
a_cm.set(
    xlabel=r"log $M_\star$ [M$_\odot$]",
    ylabel="SDSS $g - r$ [AB mag]",
    title="Color-mass diagram",
)
fig.colorbar(sc_cm, ax=a_cm, label=r"log sSFR [yr$^{-1}$]")
fig.colorbar(sc_ms, ax=a_ms, label=r"log sSFR [yr$^{-1}$]")
fig.suptitle(f"Simulated population at z = {Z_OBS} (N = {len(mass)})", fontsize=10)
fig.tight_layout()
fig.savefig(FIG_DIR / "12_sfms_colormass.png", dpi=300, bbox_inches="tight")
plt.show()

red = ok_col & (log_ssfr_floored <= -11.0)
print(
    f"quenched (log sSFR <= -11): {int(red.sum())} galaxies, median g - r = "
    f"{np.median(g_minus_r[red]):.2f}"
)


def old_population_gr(dust_attenuation):
    """Observed-frame g - r of a population that formed until 3 Gyr and stopped, solar metallicity."""
    model_old = ForwardModel.build(
        sed=SEDModel.build(
            ssp_data=ssp,
            observation=Observation(photometry=phot),
            redshift=Fixed(Z_OBS),
            sfh={"type": "table"},
            met={"type": "table", "all_params": Fixed(DEFAULT)},
            dust_attenuation=dust_attenuation,
            neb={"type": "ssp", "all_params": Fixed(DEFAULT)},
            approx=PRECOMP,
        )
    )
    t_test = np.linspace(0.05, T_OBS, N_T)
    row = {
        "sfh_t_gyr": t_test,
        "sfh_sfr": np.where(t_test < 3.0, 1.0, 1e-4),
        "met_history": np.zeros(N_T),  # log10(Z/Z_sun) = 0
    }
    p_test = np.asarray(model_old.predict_photometry(row))
    g_mag = fnu_to_ab_mag(p_test[BANDS.index("sdss_g")])
    r_mag = fnu_to_ab_mag(p_test[BANDS.index("sdss_r")])
    return float(g_mag - r_mag)


DUST_DEFAULT = {"type": "two_component", "law": "calzetti", "all_params": Fixed(DEFAULT)}
DUST_FREE = {
    "type": "two_component",
    "law": "calzetti",
    "all_params": Fixed(DEFAULT),
    "tau_diff": Fixed(0.0),
    "tau_bc": Fixed(0.0),
}
print(f"old quenched test population, g - r: dust-free {old_population_gr(DUST_FREE):.2f}, "
      f"default dust {old_population_gr(DUST_DEFAULT):.2f}")

# %% [markdown]
# The color-mass median rises with stellar mass, as the age and metallicity trends of the mock
# require. The quenched galaxies (the lowest-sSFR tail printed above) form the red end of the
# diagram. The old-population test forms stars until 3 Gyr and stops, at solar metallicity, and
# its g - r is printed with and without the default dust. A typical SDSS red sequence at this
# redshift sits near 0.75 to 0.8 mag. The dust-free test is already close to the quenched median,
# so the offset comes from the stellar-population colors of this SSP grid rather than from the dust
# prescription. This page does not recalibrate the grid against a red-sequence sample.

# %% [markdown]
# ## 4. Vectorizing it yourself
#
# `Catalog` is convenient, but if you are wiring this into your own pipeline you
# want the `vmap` directly. **The parameter dict is a pytree, and `vmap` maps the
# leading axis of every leaf**: scalars and histories batch through the same call:
#
# ```python
# {"sfh_t_gyr": (N, n_t),      # a history
#  "sfh_sfr":   (N, n_t),      # a history
#  "met_history": (N, n_t),    # a history
#  "dust_tau_diff": (N,)}      # a per-galaxy scalar
# ```
#
# The history keys are the model's own table parameters. They are built below from the same
# snapshot, and the cell checks that the hand-built dict reproduces `Catalog.predict`.

# %%
columns = history_columns(snap["sfr"], met, snap["t_gyr"])
for k, v in columns.items():
    print(f"   {k:16s} {v.shape}")

one = {k: v[0] for k, v in columns.items()}  # a single galaxy
batch = {k: v[:256] for k, v in columns.items()}  # 256 of them
K = 256

# %% [markdown]
# Four ways to run it.

# %%


def bench(fn, arg, n, reps=7):
    """First-call seconds, and best warm ms/galaxy over `reps`."""
    t0 = time.perf_counter()
    jax.block_until_ready(fn(arg))  # compile happens here
    first = time.perf_counter() - t0
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(arg))
        ts.append(time.perf_counter() - t0)
    return first, min(ts) / n


# (a) one galaxy at a time
first_one, t_one = bench(jax.jit(fwd.predict_photometry), one, 1, reps=30)

# (b) vmap alone -- vectorized, but NOT compiled as one program
first_vmap, t_vmap = bench(jax.vmap(fwd.predict_photometry), batch, K)

# (c) jit(vmap(...)) -- this is the one you want
f_jitvmap = jax.jit(jax.vmap(fwd.predict_photometry))
first_jitvmap, t_jitvmap = bench(f_jitvmap, batch, K)

# (d) Catalog: (c) plus chunking, padding, and a cross-call compile cache
cat_k = Catalog.from_histories(
    fwd, t_gyr=snap["t_gyr"], sfr=snap["sfr"][:K], met=met[:K], met_unit="z_mass_fraction"
)
cat_k.predict(chunk_size=K)
t0 = time.perf_counter()
cat_k.predict(chunk_size=K)
t_cat = (time.perf_counter() - t0) / K

hand = np.asarray(f_jitvmap(batch))
from_catalog = np.asarray(cat_k.predict(chunk_size=K))
assert np.allclose(hand, from_catalog, rtol=1e-6, atol=0.0), "hand-built columns disagree"
print("hand-built columns reproduce Catalog.predict (rtol 1e-6)")

print(f"{'':34s}{'first call':>12s}{'ms/galaxy':>11s}{'galaxies/s':>13s}")
for label, first, t in (
    ("(a) jit, one galaxy", first_one, t_one),
    ("(b) vmap without jit", first_vmap, t_vmap),
    ("(c) jit(vmap(...))", first_jitvmap, t_jitvmap),
    ("(d) Catalog.predict", float("nan"), t_cat),
):
    fc = "  -" if first != first else f"{first:9.2f} s"
    print(f"  {label:32s}{fc:>12s}{1e3 * t:10.3f}{1 / t:13.0f}")
print(f"\n  (a) -> (c)  vectorizing wins {t_one / t_jitvmap:.1f}x on throughput")
print(f"  (b) -> (c)  jit-ing the vmap costs {first_vmap / first_jitvmap:.1f}x less on the")
print("              first call, and never costs you throughput")

# %% [markdown]
# **Every distinct batch width is its own compile.** JAX keys its cache on
# shape, so a ragged trailing chunk (128, 128, 47) compiles the program
# twice. Pad to a uniform width:

# %%
for width in (100, 99):
    sub = {k: v[:width] for k, v in columns.items()}
    t0 = time.perf_counter()
    jax.block_until_ready(f_jitvmap(sub))
    print(f"   first call at width {width:4d}: {time.perf_counter() - t0:5.2f} s  (a compile)")
print("\n   -> two widths, two compiles. Catalog.predict pads for you; if you")
print("      roll your own, pad the last chunk and discard the extra rows.")

# %% [markdown]
# ### How wide can the vmap go?
#
# $$ \text{max width} \;\approx\; \frac{\text{RAM you can spare}}{\text{MB per galaxy}} $$

# %%
_RSS_SCALE = 1.0 if sys.platform == "darwin" else 1024.0  # bytes on macOS, kB on Linux


def peak_rss_gb():
    """Peak resident set size so far, in GB. Monotonic: a high-water mark."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * _RSS_SCALE / 1024**3


def scratch_mb_per_galaxy(fn, cols, k=64):
    """Scratch memory one vmapped galaxy costs [MB], from the compiled executable.

    XLA reports the scratch it will allocate, exactly. Peak RSS is a high-water mark: a width
    that fits inside memory the process has already claimed shows no growth, so it cannot
    give a per-galaxy slope on a loaded machine.
    """
    batch_k = {key: v[:k] for key, v in cols.items()}
    exe = fn.lower(batch_k).compile()
    return exe.memory_analysis().temp_size_in_bytes / k / 1024**2


def tile_columns(cols, n):
    """The columns repeated to n rows. Only the shapes matter for a compile-time count."""
    return {k: np.take(v, np.arange(n) % len(v), axis=0) for k, v in cols.items()}


mb_per_galaxy = scratch_mb_per_galaxy(f_jitvmap, columns)
print(f"baseline peak RSS {peak_rss_gb():.2f} GB")
print(f"  -> {mb_per_galaxy:.3f} MB/galaxy   (memory_analysis, exact)")
for budget in (2, 8, 32):
    print(
        f"     {budget:2d} GB of headroom  ->  batch up to ~{int(1024 * budget / mb_per_galaxy):,}"
    )

# %% [markdown]
# The printed ceilings are the scratch memory per galaxy turned into a batch width. Section 5
# measures the live nebular backend, which needs far more memory per galaxy.
#
# **What running out looks like.** Nothing useful. The OS `SIGKILL`s the process,
# so you get no Python traceback, no `MemoryError`, no stack (just a dead
# kernel, or a shell reporting exit code `-9` (or 137). If a run dies silently,
# that is almost always this, and the fix is a smaller batch, not a bug hunt.

# %% [markdown]
# ## 5. The optimization ladder
#
# ### 5a. The nebular backend is the biggest single lever

# %%
bench_snap = simulation_snapshot(256, seed=5)
bench_met = np.maximum(bench_snap["met"], Z_FLOOR)


def throughput(model, n=256, chunk=128, reps=5, gas=False):
    """Warm ms/galaxy for a whole catalog through `model`.

    ``gas=True`` feeds the gas-phase metallicity a live backend expects; a
    baked-in one refuses it, since its nebular grid already fixed that.
    """
    c = Catalog.from_histories(
        model,
        t_gyr=bench_snap["t_gyr"],
        sfr=bench_snap["sfr"][:n],
        met=bench_met[:n],
        met_gas=bench_met[:n, -1] if gas else None,
        met_unit="z_mass_fraction",
    )
    c.predict(chunk_size=chunk)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        c.predict(chunk_size=chunk)
        ts.append(time.perf_counter() - t0)
    return min(ts) / n


# Cloudy needs a bare-stellar grid: the MIST c3k twin without nebular emission.
ssp_bare = tengri.load_ssp("mist_c3k_hr_chabrier_noNE", download=True)


def build_cloudy():
    sed = SEDModel.build(
        ssp_data=ssp_bare,
        observation=Observation(photometry=phot),
        redshift=Fixed(Z_OBS),
        sfh={"type": "table"},
        met={"type": "table", "all_params": Fixed(DEFAULT)},
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
        },
        neb={"type": "cloudy", "logZ_gas": FREE, "all_params": Fixed(DEFAULT)},
        approx=WavePrecomp(),
    )
    return ForwardModel.build(sed=sed)


BENCH_N = 128  # keep the heavy configurations small enough to be safe
CLOUDY_N = 32  # the live backend's footprint per galaxy is large; keep the batch small

t_baked = throughput(fwd, n=BENCH_N)

# RSS is a high-water mark, and Cloudy will exceed everything measured so far,
# so the growth from here is attributable to it. Build it, measure it, and drop
# it again -- two heavy models resident at once is what pushes a laptop over.
before_cloudy = peak_rss_gb()
cloudy_model = build_cloudy()
t_cloudy = throughput(cloudy_model, n=CLOUDY_N, gas=True)
cloudy_mb_per_galaxy = 1024 * (peak_rss_gb() - before_cloudy) / CLOUDY_N

print(
    f"  neb='ssp'    (baked into the SSP) {1e3 * t_baked:7.3f} ms/gal {1 / t_baked:9.0f} gal/s"
    f"   {mb_per_galaxy:6.2f} MB/gal (exact)"
)
print(
    f"  neb='cloudy' (live photoionization){1e3 * t_cloudy:6.3f} ms/gal {1 / t_cloudy:9.0f} gal/s"
    f"   {cloudy_mb_per_galaxy:6.2f} MB/gal (peak-RSS growth, approximate)"
)
print(
    f"\n  baked-in is {t_cloudy / t_baked:.0f}x faster; the live backend's footprint is "
    f"{cloudy_mb_per_galaxy / mb_per_galaxy:.0f}x larger per galaxy."
)

# %%
del cloudy_model
gc.collect()

# %% [markdown]
# ### 5b. `WavePrecomp`
#
# The exact path integrates the SSP x filter product on the full wavelength
# grid on every call. `WavePrecomp` tabulates that once at build time and
# interpolates. It costs a slower build and repays it on every evaluation.

# %%
exact_model = build_model(approx=None)
t_exact = throughput(exact_model, n=BENCH_N)
del exact_model
gc.collect()
print(f"  approx=None          (exact grid) {1e3 * t_exact:7.3f} ms/gal {1 / t_exact:9.0f} gal/s")
print(
    f"  approx=WavePrecomp() (SSP x filter LUT) {1e3 * t_baked:6.3f} ms/gal "
    f"{1 / t_baked:9.0f} gal/s"
)
print(f"\n  WavePrecomp is {t_exact / t_baked:.1f}x faster.")

# %% [markdown]
# Optimize the biggest term first, and re-measure after each change rather than assuming the
# factors multiply. The nebular backend in 5a and the lookup table here are both measured on
# the baked-in configuration.
#
# ### 5c. Batch width and scaling

# %%
SCALE_REPS = 5
CHUNKS = (16, 32, 64, 128, 256, 512)
N_POP = (256, 1024, 4096)
CHUNK_FIXED = 128


def population_catalog(n, seed):
    """A simulated population of n galaxies, ready for predict."""
    s = simulation_snapshot(n, seed=seed)
    return Catalog.from_histories(
        fwd,
        t_gyr=s["t_gyr"],
        sfr=s["sfr"],
        met=np.maximum(s["met"], Z_FLOOR),
        met_unit="z_mass_fraction",
    )


def timed_predict(catalog_obj, chunk, n):
    """First-call seconds (compile included when the shape is new), median warm seconds per galaxy."""
    t0 = time.perf_counter()
    catalog_obj.predict(chunk_size=chunk)
    first = time.perf_counter() - t0
    warm = []
    for _ in range(SCALE_REPS):
        t0 = time.perf_counter()
        catalog_obj.predict(chunk_size=chunk)
        warm.append(time.perf_counter() - t0)
    return first, float(np.median(warm)) / n


scale_cat = population_catalog(512, seed=31)
chunk_rows = []
for chunk in CHUNKS:
    first, per = timed_predict(scale_cat, chunk, 512)
    chunk_rows.append((chunk, first, per))

pop_rows = []
for n in N_POP:
    first, per = timed_predict(population_catalog(n, seed=17), CHUNK_FIXED, n)
    pop_rows.append((n, first, per))

print(f"{'chunk_size':>11s}{'first call (s)':>16s}{'ms/galaxy':>12s}{'galaxies/s':>13s}")
for chunk, first, per in chunk_rows:
    print(f"{chunk:11d}{first:16.2f}{1e3 * per:12.3f}{1 / per:13.0f}")
print()
print(f"{'N':>8s}{'first call (s)':>16s}{'ms/galaxy':>12s}{'galaxies/s':>13s}")
for n, first, per in pop_rows:
    print(f"{n:8d}{first:16.2f}{1e3 * per:12.3f}{1 / per:13.0f}")
print("\nfirst call includes the compile when its batch shape is new; it is not a steady-state time.")

# %%
chunks = np.array(CHUNKS, dtype=float)
thr_c = np.array([1 / per for _, _, per in chunk_rows])
sat_idx = int(np.argmax(thr_c >= 0.9 * thr_c.max()))
sat_chunk = chunks[sat_idx]
print(
    f"throughput first reaches 90% of its peak at chunk {int(sat_chunk)} "
    f"({thr_c[sat_idx]:.0f} galaxies/s; peak {thr_c.max():.0f})"
)
pop_n = np.array([n for n, _, _ in pop_rows], dtype=float)
thr_p = np.array([1 / per for _, _, per in pop_rows])

fig, (a_t, a_p) = plt.subplots(1, 2, figsize=(FIG_W_WIDE, 4.4))

a_t.loglog(chunks, thr_c, "o-", color=C_POST, mec="white", mew=0.9, ms=7, lw=1.6,
           label="warm median")
a_t.loglog(chunks, thr_c[0] * chunks / chunks[0], "--", color=C_TRUTH, lw=1.0,
           label=rf"ideal, linear from K={int(chunks[0])}")
a_t.axvline(sat_chunk, color="0.45", ls=":", lw=1.0,
            label=rf"90% of peak at K={int(sat_chunk)}")
a_t.set_xticks(chunks)
a_t.set_xticklabels([str(int(c)) for c in chunks])
a_t.minorticks_off()
a_t.set_ylim(thr_c.min() / 1.6, thr_c.max() * 1.6)  # the ideal line is clipped, not allowed to flatten the data
a_t.set(xlabel="chunk size  [galaxies per vmap]", ylabel="throughput  [galaxies/s]",
        title="Throughput vs chunk size")
a_t.legend(frameon=False, fontsize=8, loc="upper right")
readable_log(a_t)

a_p.plot(pop_n, thr_p, "o-", color=C_POST, mec="white", mew=0.9, ms=7, lw=1.6,
         label="warm median")
a_p.axhline(thr_p[0], color=C_TRUTH, ls="--", lw=1.0, label=rf"flat from N={int(pop_n[0])}")
a_p.set_xticks(pop_n)
a_p.set_xticklabels([str(int(n)) for n in pop_n])
a_p.set_xlim(0, pop_n[-1] * 1.08)
a_p.set_ylim(0, thr_p.max() * 1.3)
a_p.set(xlabel="population size N  [galaxies]", ylabel="throughput  [galaxies/s]",
        title=f"Throughput vs population size (chunk {CHUNK_FIXED})")
a_p.legend(frameon=False, fontsize=8, loc="lower right")

fig.suptitle(f"Scaling of Catalog.predict ({machine_label()})", fontsize=9)
fig.tight_layout()
fig.savefig(FIG_DIR / "12_batch_scaling.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# The table above gives the measured throughput at each chunk size, and the dotted line marks
# the smallest chunk that reaches 90 percent of the peak. The dashed linear reference assumes
# throughput grows in proportion to the batch. On this CPU the measured curve stays far below it:
# throughput rises only modestly with the chunk size, and the largest chunks fall back. The right
# panel holds the chunk fixed and varies the population size; on this CPU throughput does not
# rise with N. Pick the chunk from a short sweep on your own hardware, not from the reference line.

# %% [markdown]
# The per-galaxy work does not depend on the batch width. The cell below compiles the batched
# program at four widths, one of them never run, and reads the floating-point operation count
# from XLA's compiled program. XLA counts each `while` body once, so this is a compile-time count
# of the work per galaxy, not a timed measurement, and the large widths are compiled but not run.


# %%
def program_cost(fn, arg):
    """FLOPs, bytes moved, and loop/fusion structure of the compiled program.

    Deterministic, unlike wall clock: it does not depend on what else the
    machine happens to be running.
    """
    exe = fn.lower(arg).compile()
    c = exe.cost_analysis()
    if isinstance(c, list):
        c = c[0]
    hlo = exe.as_text()
    return {
        "flops": c["flops"],
        "bytes": c["bytes accessed"],
        "while": hlo.count(" while("),
        "fusion": hlo.count("fusion("),
    }


flop_rows = []
for n_rows in (256, 1024, 4096, 8192):
    cost = program_cost(f_jitvmap, tile_columns(columns, n_rows))
    flop_rows.append((n_rows, cost["flops"] / n_rows / 1e6))
print(f"{'batch width':>12s}{'MFLOP / galaxy':>17s}")
for n_rows, mflop in flop_rows:
    print(f"{n_rows:12d}{mflop:17.4f}")
per_gal = np.array([m for _, m in flop_rows])
print(f"\nspread across widths: {100 * (per_gal.max() - per_gal.min()) / per_gal.min():.2f} %")

# %% [markdown]
# ### 5d. `float32`
#
# The last lever is precision, and it is the one whose payoff is most often
# misdescribed. `tengri` turns float64 on at import because the projection to
# flux needs the dynamic range: `d_L^2` at any interesting redshift overflows
# float32 outright. What makes float32 usable anyway is that the forward model
# never *forms* `d_L^2`: `observation/redshift_kernel.py` applies
# $(1+z)/(4\pi d_L^2)$ as a log10 offset, precisely so that intermediate cannot
# overflow. The dynamic range never exists as a number, so it never has to fit.
#
# The switch is global, and it only affects arrays created after it, so it has
# to come **before** the build. A model built under float64 keeps its float64
# tables no matter what you set afterwards.
#
# Two routes set it: `JAX_ENABLE_X64=0` in the environment *before* importing
# tengri, or `jax.config.update` afterwards. In a notebook the import has
# already happened, so it is the second one (the cell below). Either way,
# **check the dtype you got rather than the dtype you asked for**; the cell
# prints it, because a precision measurement that cannot fail is not a
# measurement.
#
# Rebuilding then emits a `UserWarning` per table: *"Explicitly requested dtype
# float64 ... will be truncated to float32"*. That is JAX reporting the thing you
# just asked for, not a problem; the cell silences it so the output stays
# readable, and checks the resulting dtype instead of trusting it. The last cell of this
# section restores float64, so the notebook's final cells run at the default precision.

# %%
f64_fn = jax.jit(jax.vmap(fwd.predict_photometry))
ref64 = np.asarray(f64_fn(batch))
c64 = program_cost(f64_fn, batch)

jax.config.update("jax_enable_x64", False)  # global, and BEFORE the build

with warnings.catch_warnings():
    # The SSP tables ask for float64 explicitly; with x64 off JAX truncates them
    # and says so, once per table. Here that truncation is the entire point.
    warnings.filterwarnings("ignore", message=".*Explicitly requested dtype float64.*")
    fwd32 = build_model()
    batch32 = {k: v.astype(np.float32) for k, v in batch.items()}
    f32_fn = jax.jit(jax.vmap(fwd32.predict_photometry))
    out32 = np.asarray(f32_fn(batch32))
    c32 = program_cost(f32_fn, batch32)

dmag = np.abs(-2.5 * (np.log10(out32) - np.log10(ref64)))
print(f"  {'':18s}{'float64':>12s}{'float32':>12s}{'ratio':>10s}")
print(f"  {'output dtype':18s}{ref64.dtype!s:>12s}{out32.dtype!s:>12s}")
print(
    f"  {'FLOPs [M]':18s}{c64['flops'] / 1e6:12.1f}{c32['flops'] / 1e6:12.1f}"
    f"{c64['flops'] / c32['flops']:9.2f}x"
)
print(
    f"  {'bytes moved [MB]':18s}{c64['bytes'] / 1e6:12.1f}{c32['bytes'] / 1e6:12.1f}"
    f"{c64['bytes'] / c32['bytes']:9.2f}x"
)
print(f"  {'while loops':18s}{c64['while']:12d}{c32['while']:12d}")
print(f"  {'fusion regions':18s}{c64['fusion']:12d}{c32['fusion']:12d}")
print(f"\n  agreement with float64: median {np.median(dmag):.0e} mag, worst {dmag.max():.0e} mag")

# %% [markdown]
# Read that table carefully, because it says something more useful than
# "float32 is faster".
#
# **The FLOP count does not move.** Same arithmetic, same number of `while`
# loops, same number of fusion regions: the compiled program has the same
# shape, it is just narrower. float32 is not buying you arithmetic here.
#
# **The bytes drop.** The bytes moved and the scratch memory both fall by the factors in the
# table. This workload is bandwidth-bound rather than FLOP-bound, so bytes are the currency
# that matters: the dependable win is the **batch ceiling** from section 4, not the clock.
#
# **Whether that becomes speed depends on your machine.**
#
# Two traps:
#
# **Underflow at high redshift.** Agreement is close across the sampled redshifts. At high
# redshift the Lyman-break dropout bands are very faint, and float64 represents their fluxes
# far below the float32 range. float32 has no such numbers, so they come back as exactly `0.0`.
# Those bands are dark either way, but `0.0` turns a color or a log into `-inf`. Above z ~ 4,
# stay in float64 or mask the dropouts deliberately.
#
# float32's smallest subnormal is 1.4e-45, so any constant below that *is* zero
# there, and a zero that multiplies is not a rounding error, it is a wrong
# answer. If you write your own float32 path, reach for
# `tengri.utils.scale.representable_floor` rather than a bare literal: it lifts
# a floor to the working dtype's smallest normal and leaves float64 alone.
#
# **Grid edges stop being exact.** `Z_FLOOR` above is read off the SSP
# metallicity grid and clipped *to* it. In float32 that edge is only good to
# ~1e-7 relative, so a value clipped exactly onto it can land a hair outside,
# and `Catalog.from_histories` correctly refuses the whole catalog, since
# off-grid nodes are clipped silently inside JIT. Clip with a margin
# (`Z_FLOOR * (1 + 1e-4)`) instead of to the edge itself.
#
# Finally, scope this. Everything above measures `predict_photometry` on the
# baked-in nebular configuration from section 5a. It does not transfer for free:
# a different component brings its own small constants, and the CB19 line list
# once returned *every* line as exactly zero in pure float32 for precisely the
# reason above. Re-run this comparison after changing the component stack rather
# than assuming the result carries over. Inference is a separate question again:
# gradients, mass matrices and log-likelihood *differences* have their own
# conditioning, and nothing here measures any of it.

# %%
jax.config.update("jax_enable_x64", True)  # back to the default precision for the cells below
print(f"x64 restored: {jax.config.jax_enable_x64}")

# %% [markdown]
# ## The whole thing
#
# ```python
# import numpy as np, tengri
# from tengri import (Catalog, DEFAULT, Fixed, ForwardModel, Observation,
#                     Photometry, SEDModel, WavePrecomp)
#
# ssp = tengri.load_ssp("prsc_miles_chabrier_wNE", download=True)
# obs = Observation(photometry=Photometry.from_names(["sdss_u", "sdss_g", "sdss_r"]))
#
# fwd = ForwardModel.build(sed=SEDModel.build(
#     ssp_data=ssp, observation=obs, redshift=Fixed(0.1),
#     sfh={"type": "table"}, met={"type": "table"},
#     dust_attenuation={"type": "two_component", "law": "calzetti",
#                       "all_params": Fixed(DEFAULT)},
#     neb={"type": "ssp"}, approx=WavePrecomp(),
# ))
#
# cat = Catalog.from_histories(fwd, t_gyr=t, sfr=sfr, met=Z,
#                              met_unit="z_mass_fraction")
# mock = cat.simulate(lines=("Halpha", "OIII_5007"),
#                     properties=("stellar_mass", "sfr_100myr"), chunk_size=128)
# mock.photometry            # (N, n_bands)  erg/s/cm2/Hz
# mock.lines["Halpha"]       # (N,)          erg/s/cm2
# mock.to_table()
# ```
#
# Per-galaxy scalars ride along with `params={"dust_tau_diff": tau}`; per-galaxy
# redshifts need `redshift=` plus a `WavePrecomp(catalog_z_range=(zmin, zmax))`
# so the program still compiles once.
