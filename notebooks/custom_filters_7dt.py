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
# # 7DT medium-band photometry with supplied filter curves
#
# > ⚠️ **Experimental.** A research demonstration using experimental APIs that may change between releases.
#
# 7DT observes through 20 medium bands on a 25 nm grid, `m400`–`m875`, plus
# `g`, `r`, `i`. The curves are total system response, so detector quantum efficiency and optics
# are already in them. Photometry arrives as counts in ADU with a per-band AB
# zeropoint.
#
# This page covers registration, prediction and fitting. The first sections register a demonstration
# curve by three routes, which is the path for any instrument tengri does not carry. The 23 shipped
# `7dt_*` bands are used from the band-set section on.

# %%
from _setup import effective_wavelengths_um, quiet

quiet()

# The wNE grid states that its nebular emission is baked in; that is the intent here.
import warnings

warnings.filterwarnings("ignore", message=".*wNE.*")

import os

os.environ["TENGRI_HOST_DEVICES"] = "4"  # enable parallel chain execution on 4 devices

import tempfile
import textwrap
import warnings
from pathlib import Path
from time import perf_counter

import jax
import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri import (
    DEFAULT,
    FREE,
    Fixed,
    ForwardModel,
    Observation,
    Photometry,
    SEDModel,
    Uniform,
    WavePrecomp,
    builders,
    generate_mock,
    plot,
)
from tengri.inference.catalog_ingest import ingest_catalog
from tengri.observation.filters import load_filter
from tengri.observation.filters.custom import (
    register_filter,
    register_filter_from_file,
    unregister_filter,
)

plot.setup_style()

C_DATA, C_MODEL = "#c3372a", "#3a76d9"
WORK = Path(tempfile.mkdtemp(prefix="tengri_filters_"))

# %% [markdown]
# ## The curve files
#
# One CSV per band, `lam,trans`, wavelength in nanometers, zero-padded across
# the instrument range. Comma or whitespace, header or not, `#` comments
# stripped; the extension is not consulted.

# %%
lam_nm = np.arange(300.0, 1000.1, 0.1)
trans = 0.34 * np.exp(-0.5 * ((lam_nm - 401.0) / 10.3) ** 2)

delivered = WORK / "m400.csv"
delivered.write_text(
    "lam,trans\n" + "\n".join(f"{w:.5f},{t:.5f}" for w, t in zip(lam_nm, trans, strict=True))
)
print(delivered.read_text()[:64].replace("\n", " | "))

# %% [markdown]
# ## Registering
#
# Three routes all resolve through `load_filter`, and a registered name works
# anywhere a built-in one does, shadowing a built-in of the same name.

# %%
# From arrays.
register_filter("demo_arrays", lam_nm, trans, wave_unit="nm", overwrite=True)

# From a file.
register_filter_from_file("demo_file", delivered, wave_unit="nm", overwrite=True)

fc = load_filter("demo_arrays")
print(f"{fc.wave.min():.0f}-{fc.wave.max():.0f} AA, peak T = {fc.trans.max():.3f}")
print(f"file route identical: {np.allclose(load_filter('demo_file').wave, fc.wave)}")

# %% [markdown]
# `$TENGRI_FILTER_DIR` is a `:`-separated directory list searched by file stem with no code
# call, resolving on any machine holding the directory. In-memory routes last one process.
# Files there carry no unit metadata and are read as Angstrom.

# %%
filter_dir = WORK / "curves"
filter_dir.mkdir(exist_ok=True)
np.savetxt(filter_dir / "m400_dir.dat", np.column_stack([lam_nm * 10.0, trans]))
os.environ["TENGRI_FILTER_DIR"] = str(filter_dir)

print(f"by stem: {load_filter('m400_dir').wave.max():.0f} AA")

# %% [markdown]
# ## Units
#
# Tengri is Angstrom throughout. `wave_unit` takes `"AA"`, `"nm"`, `"um"` and
# converts on registration.
#
# When `wave_unit` is omitted, a range check warns when a curve lies entirely between 100 Å and
# 1340 Å, a span the interstellar medium blocks, so no real bandpass sits there. The check cannot
# recognize microns: an optical curve given in microns is read as values below 1 Å, and the check
# does not fire for those beyond 1340 nm. Pass `wave_unit` whenever the units are known.

# %%
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    register_filter("demo_unstated", lam_nm, trans, overwrite=True)

print(textwrap.fill(str(caught[0].message), 88) if caught else "no warning")

unstated = load_filter("demo_unstated")
print(f"\nunstated: {unstated.wave.min():.0f}-{unstated.wave.max():.0f} AA")
print(f"nm      : {fc.wave.min():.0f}-{fc.wave.max():.0f} AA")

for name in ("demo_arrays", "demo_file", "demo_unstated"):
    unregister_filter(name)
del os.environ["TENGRI_FILTER_DIR"]
unregister_filter("m400_dir")

# %% [markdown]
# ## The band set
#
# Switching to the shipped curves for the rest.

# %%
BANDS_MEDIUM = [f"7dt_m{lam}" for lam in range(400, 900, 25)]
BANDS_BROAD = ["7dt_g", "7dt_r", "7dt_i"]
FILTERS = BANDS_MEDIUM + BANDS_BROAD

fig, ax = plt.subplots(figsize=(9.0, 3.2))
for i, name in enumerate(BANDS_MEDIUM):
    curve = load_filter(name)
    ax.plot(
        np.asarray(curve.wave) / 1e4,
        np.asarray(curve.trans),
        lw=1.0,
        color=C_MODEL,
        label="medium bands (25 nm grid)" if i == 0 else None,
    )
for name, ls in zip(BANDS_BROAD, ["-", "--", ":"], strict=True):
    curve = load_filter(name)
    ax.plot(
        np.asarray(curve.wave) / 1e4,
        np.asarray(curve.trans),
        lw=1.4,
        ls=ls,
        color=C_DATA,
        label=f"{name.removeprefix('7dt_')} band",
    )
ax.set(xlabel=r"$\lambda_{\rm obs}$ [$\mu$m]", ylabel="transmission", xlim=(0.32, 0.98))
ax.legend(frameon=False, fontsize=9, loc="upper right")
fig.tight_layout()

peaks = {name: float(np.max(load_filter(name).trans)) for name in (BANDS_MEDIUM[0], BANDS_MEDIUM[-1])}
print(f"peak transmission: {peaks[BANDS_MEDIUM[0]]:.2f} at {BANDS_MEDIUM[0]}, "
      f"{peaks[BANDS_MEDIUM[-1]]:.2f} at {BANDS_MEDIUM[-1]}")

# %% [markdown]
# The peak transmission falls steadily from the blue end of the set to the red end (printed above).
# The overall level of each curve follows the total system response, quantum efficiency and optics
# included. The shape of $T$ sets the AB magnitude of a source; the level matters for absolute count
# rates, and the zeropoint is the calibration that carries it into magnitudes.

# %% [markdown]
# ## Prediction

# %%
SSP_NAME = "prsc_miles_chabrier_wNE"
ssp = tengri.load_ssp(SSP_NAME, download=True)
obs = Observation(photometry=Photometry.from_names(FILTERS))

sed_model = SEDModel.build(
    ssp_data=ssp,
    observation=obs,
    approx=WavePrecomp(),
    sfh=builders.sfh.tsnorm(all_params=FREE),
    dust_attenuation=builders.dust.two_component(
        all_params=Fixed(DEFAULT), law="calzetti", tau_diff=Uniform(0.0, 1.0)
    ),
    dust_emission=builders.dust.emission.modified_blackbody(all_params=Fixed(DEFAULT)),
    neb={"type": "ssp"},
    met={"type": "delta", "logzsol": Uniform(-1.5, 0.3)},
    redshift=Fixed(0.0062),
)
forward = ForwardModel.build(sed=sed_model)
print(f"free parameters ({sed_model.spec.n_free}): {', '.join(sed_model.spec.free_params)}")

# %% [markdown]
# `predict_photometry` returns one flux per band in the order named. This is the
# surface the likelihood calls.

# %%
key_truth, key_mock, key_fit = jax.random.split(jax.random.PRNGKey(11), 3)
truth = sed_model.spec.sample(key_truth)

fnu_pred = np.asarray(sed_model.predict_photometry(truth))
mag_pred = -2.5 * np.log10(fnu_pred) - 48.60
wave_um = effective_wavelengths_um(obs.photometry)

n_med = len(BANDS_MEDIUM)
fig, ax = plt.subplots(figsize=(8.0, 3.6))
ax.plot(wave_um[:n_med], mag_pred[:n_med], "o-", ms=4, lw=1.0, color=C_MODEL, label="medium")
ax.plot(wave_um[n_med:], mag_pred[n_med:], "s", ms=8, color=C_DATA, label="g, r, i")
ax.invert_yaxis()
ax.set(xlabel=r"$\lambda_{\rm eff}$ [$\mu$m]", ylabel="AB mag")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()

# %% [markdown]
# ## Fit
#
# ADU and a zeropoint reach an ingestible unit in one step:
#
# $$m_{\rm AB} = \mathrm{ZP}_b - 2.5\log_{10} f_{\rm ADU}, \qquad
#   \sigma_m = 1.0857\,\sigma_f / f_{\rm ADU}.$$
#
# There is no ADU `flux_unit` because a zeropoint is calibration, not a unit. The
# counts below come from the model above, so the fit can be compared to the truth.

# %%
ZP = dict.fromkeys(FILTERS, 23.89)  # per band in practice, near-identical here

mock = generate_mock(sed_model, truth, key=key_mock, snr=30.0)
fnu = np.asarray(mock["flux_obs"])
sigma = np.asarray(mock["noise"])

mag = -2.5 * np.log10(fnu) - 48.60
adu = 10.0 ** (-0.4 * (mag - np.array([ZP[b] for b in FILTERS])))
adu_err = adu * np.log(10.0) / 2.5 * (1.0857 * sigma / fnu)
print(f"ADU range: {adu.min():.0f} - {adu.max():.0f}")

# %% [markdown]
# `ingest_catalog` takes the column names as they are, and the redshift column
# explicitly.

# %%
mag_obs = np.array([ZP[b] for b in FILTERS]) - 2.5 * np.log10(adu)
mag_err = 1.0857 * adu_err / adu

table = {"redshift": np.array([0.0062])}
for j, band in enumerate(FILTERS):
    table[f"flux_{band}"] = np.array([mag_obs[j]])
    table[f"err_{band}"] = np.array([mag_err[j]])

arrays = ingest_catalog(
    table,
    photometry=obs.photometry,
    flux_unit="ab_mag",
    flux_cols=[f"flux_{b}" for b in FILTERS],
    err_cols=[f"err_{b}" for b in FILTERS],
    redshift_col="redshift",
)
print(f"round trip max |dF/F|: {np.abs(arrays.flux[0] / fnu - 1.0).max():.2e}")

# %% [markdown]
# Zeropoint uncertainty is often already inside a delivered error column, so adding
# `NoiseModel(noise_frac_cal=...)` on top counts it twice. Zeropoint uncertainty
# is also shared across every source in a band rather than drawn per source, which
# no per-fit floor represents. This matters when sources are fitted jointly or read
# as a trend.

# %%
t0 = perf_counter()
posterior = forward.fit(arrays.flux[0], arrays.noise[0], key=key_fit, verbose=False)
print(f"Posterior fit: {perf_counter() - t0:.1f} s")

print(f"\n{'parameter':<20}{'truth':>12}{'p16':>12}{'p50':>12}{'p84':>12}")
print("-" * 68)
for pname in sed_model.spec.free_params:
    samples = np.asarray(posterior.samples[pname])
    p16, p50, p84 = np.percentile(samples, [16, 50, 84])
    true_val = float(truth[pname])
    print(f"{pname:<20}{true_val:>12.3f}{p16:>12.3f}{p50:>12.3f}{p84:>12.3f}")

# %% [markdown]
# The stellar mass is recovered: its true value lies inside the 16 to 84 percent interval. The shape of the star-formation history, the metallicity and the dust optical depth stay broad. Twenty-three optical bands with no ultraviolet or infrared coverage cannot separate them. For many sources, fit them as a `Catalog` (notebook 11).
