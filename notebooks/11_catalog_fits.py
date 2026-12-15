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
# # Catalog fitting in parallel
#
# ## What you will do
# Fit a catalog of independent galaxies as one vectorized program, advancing all of them together on each sampler step. You will implement a Rubin-LSST-style photometric redshift survey with free dust and compare single-galaxy-at-a-time fitting to the vectorized catalog approach.
#
# ## What you need
# An SSP grid with baked-in nebular emission (wNE), a photometric filter set spanning optical to near-IR, and a vectorized sampler infrastructure (`Catalog` class).
#
# ## What you will have
# A posterior for every galaxy in a mock catalog, the recovered redshift, stellar mass and dust for each, and a timing measurement of how the vectorized fit scales with chunk size and catalog size on the machine that ran this page.
#
# ---
#
# Notebooks [`05`](05_fitting_photometry.py)–[`10`](10_fastspecfit_joint_fit.py) fit one galaxy at a time; Rubin LSST will deliver billions of galaxies and the DESI/Euclid value-added catalogs already hold tens of millions. A catalog of independent galaxies is embarrassingly parallel: each galaxy is its own low-dimensional posterior. The naive Python `for` loop over per-galaxy fits is correct but processes them serially, paying the JIT compilation overhead repeatedly. The `Catalog` class runs the same fits as one vectorized program: `K` galaxies advance their chains together on every sampler step, and the compiled graph is O(1) in catalog size `N`. This notebook builds a Rubin-LSST-style scenario (LSST *ugrizy* plus Euclid near-IR) with free redshift and dust, fits a mock catalog, and prints detailed timings.

# %%
from _plot_style import C_DATA, C_POST, C_TRUTH, FIG_W_SINGLE, FIG_W_WIDE, machine_label, readable_log
from _setup import FIG_DIR, effective_wavelengths_um, quiet

quiet()

# Silences the build notice that this SSP already holds nebular emission. The notice itself says
# what to avoid: a live backend (neb='cue' or a CLOUDY grid) on top double-counts the emission.
import warnings

warnings.filterwarnings("ignore", message=".*wNE.*")

import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

import tengri
from tengri import DEFAULT, Fixed, Observation, Photometry, plot, SEDModel, Uniform, WavePrecomp
from tengri import Catalog, ForwardModel
from tengri.utils.cosmology import luminosity_distance

plot.setup_style()

print(
    f"JAX backend: {jax.devices()[0].platform}   devices: {jax.device_count()}   x64: {jax.config.jax_enable_x64}"
)

# %% [markdown]
# ## The observation: LSST *ugrizy* + Euclid near-IR
#
# Rubin LSST measures six broad optical bands, *ugrizy* (0.32–1.0 μm). On its own
# that constrains a photometric redshift well below z ≈ 1, where the 4000 Å break
# still sits inside the optical. The Rubin–Euclid overlap adds the Euclid NISP
# *Y/J/H* near-IR (1.0–2.0 μm), which follows the break to higher redshift and
# pins the stellar mass (the "other bands that may be there" in a real LSST-era
# catalog). Nine bands total; the same machinery takes any set your survey has.

# %%
# A "wNE" SSP: nebular emission (lines + continuum) is baked into the templates
# at a fixed ionization parameter and escape fraction, so a broadband fit gets the
# emission-line boost in its colors with *no* per-step nebular emulator. `load_ssp`
# walks up to the repo `data/` directory to find the grid by its short alias.
ssp = tengri.load_ssp("prsc_miles_chabrier_wNE")
print(
    f"SSP: {ssp.source}\n  nebular provenance: {ssp.nebular!r}  (emission baked into the templates)"
)

LSST = ["lsst_u", "lsst_g", "lsst_r", "lsst_i", "lsst_z", "lsst_y"]  # Rubin LSST optical
EUCLID = ["euclid_y", "euclid_j", "euclid_h"]  # Euclid NISP near-IR
FILTERS = LSST + EUCLID
phot_obs = Photometry.from_names(FILTERS)
print(f"{phot_obs.n_filters} bands: {', '.join(phot_obs.names)}")

# %% [markdown]
# ## A free-redshift photometry model with dust and nebular emission
#
# The model has **three free parameters** (the redshift, the stellar mass, and
# the diffuse dust optical depth) over a **stellar + nebular + dust** continuum.
# The nebular emission is not a fitted backend: it is *baked into the SSP* at a
# fixed ionization parameter and escape fraction (the wNE grid loaded above), so
# the emission lines shift through the LSST/Euclid bands with redshift and boost
# the broadband colors at **zero per-step cost**: no nebular emulator runs inside
# the sampler. Only the SFH *shape*, the metallicity, and the nebular
# logU/escape-fraction are held fixed.
#
# This is a more honest photo-*z* posterior than a dust-fixed fit: dust reddening
# and redshift both move the optical/near-IR colors, so leaving dust free lets the
# fit **marginalize the dust–redshift degeneracy** instead of pretending the dust
# is known. It is still low-dimensional enough that per-galaxy sampling (not VI)
# is cheap and correct. A flexible SFH and a fitted nebular backend are in
# notebooks [`05`](05_fitting_photometry.py) and
# [`10`](10_fastspecfit_joint_fit.py); here we keep the forward model light,
# because a catalog of thousands rewards a cheap gradient.
#
# We build on the **`WavePrecomp` fast path**. Its lookup table is tabulated over
# a redshift grid, so a free-redshift fit just interpolates the table (nebular
# lines and all) instead of re-integrating the SSP × filter product on every
# sampler step. One `WavePrecomp()` build is shared by every galaxy in the catalog.
#
# The catalog fitter's default, `approx="auto"`, selects `WavePrecomp` for photometry fits, so
# the explicit `approx=WavePrecomp(...)` in the model build below names the same lookup table
# with its redshift grid. `approx=None` runs the exact wave-grid path for single, catalog and
# population fits alike.

# %%
Z_PRIOR = (0.05, 1.5)


def build_model():
    obs = Observation(photometry=phot_obs)
    return SEDModel.build(
        ssp_data=ssp,
        observation=obs,
        redshift=Uniform(*Z_PRIOR),  # <-- free redshift: a photo-z fit
        sfh={"type": "dpl", "all_params": Fixed(DEFAULT), "log_total_mass": Uniform(8.0, 12.0)},
        met={"logzsol": Fixed(0.0), "all_params": Fixed(DEFAULT)},
        # Free diffuse dust optical depth: marginalize the dust-redshift degeneracy.
        dust_attenuation={
            "type": "two_component",
            "law": "calzetti",
            "all_params": Fixed(DEFAULT),
            "tau_diff": Uniform(0.0, 2.0),
        },
        neb={"type": "ssp"},  # nebular emission is baked into the wNE SSP (fixed logU/fesc)
        approx=WavePrecomp(n_z=120, z_min=0.0, z_max=1.6),
    )


t0 = time.perf_counter()
model = build_model()
build_wall = time.perf_counter() - t0
print(f"Free parameters ({model.spec.n_free}): {', '.join(model.spec.free_params)}")
print(f"WavePrecomp LUT built in {build_wall:.1f} s (one-time; content-hash-cached on re-runs)")

# %% [markdown]
# ## A mock catalog
#
# `N` galaxies spread across redshift and stellar mass, each a noisy realization
# of its own truth at a fixed depth (S/N 20). The catalog is a list of
# `{"flux_obs", "noise"}` dicts, stacked into the table `Catalog` ingests. Truths are
# drawn once so we can score the recovery at the end.

# %%
N_GAL = 12
_rng = np.random.default_rng(1)
PHOT_SNR = 20.0

z_true = _rng.uniform(0.2, 1.0, N_GAL)
logm_true = _rng.uniform(9.5, 11.0, N_GAL)
tau_true = _rng.uniform(0.05, 1.0, N_GAL)  # per-galaxy diffuse dust optical depth

galaxies = []
for z, lm, tau in zip(z_true, logm_true, tau_true):
    truth = {
        "redshift": jnp.asarray(z),
        "sfh_dpl_log_total_mass": jnp.asarray(lm),
        "dust_tau_diff": jnp.asarray(tau),
    }
    p = np.asarray(model.predict_photometry(truth))
    n = np.abs(p) / PHOT_SNR
    f = p + _rng.normal(size=p.shape) * n
    galaxies.append({"flux_obs": jnp.asarray(f), "noise": jnp.asarray(n)})

print(
    f"Mock catalog: {N_GAL} galaxies, {phot_obs.n_filters} bands, SNR {PHOT_SNR:.0f}\n"
    f"  z      in [{z_true.min():.2f}, {z_true.max():.2f}]\n"
    f"  logM   in [{logm_true.min():.2f}, {logm_true.max():.2f}]\n"
    f"  tau_d  in [{tau_true.min():.2f}, {tau_true.max():.2f}]"
)

# %% [markdown]
# ## Fit the catalog in parallel: timed in detail
#
# One call fits the whole catalog. `Catalog.fit(method="mcmc_hmc",
# forward_chunk_size=K)` builds a **single** JIT'd program and streams the `N`
# galaxies through the sampler: `K` galaxies advance their chains together on
# every step, and the compiled graph is `O(1)` in catalog size `N`. We choose
# **HMC** here because its fixed-length trajectories keep per-galaxy cost
# predictable: NUTS can spend a whole step building a deep tree on the photo-z
# posterior, which adds up. We set `K = N` (fit all at once), a diagonal mass
# matrix, and one chain per galaxy. `K = N` suits a model this light. On heavier
# models (nonparametric SFHs, many bands, line channels) leave `forward_chunk_size`
# at its `"auto"` default, which sizes `K` from a memory budget.
#
# We time a single forward evaluation first, then the full catalog. The timings below
# come from one machine and show the shape of the cost, not a benchmark.

# %%
FIT_KW = dict(
    method="mcmc_hmc",
    n_warmup=100,
    n_samples=100,
    n_burnin=20,
    n_leapfrog_steps=20,  # longer trajectories mix the dust-redshift degeneracy
    target_accept_rate=0.85,
    dense_mass_matrix=False,
    verbose=False,
)


# The Catalog noun takes a table of named columns; stack the per-galaxy dicts.
forward = ForwardModel.build(sed=model)
band_names = list(forward.observation.photometry.names)
flux_arr = np.stack([np.asarray(g["flux_obs"]) for g in galaxies])  # (N, n_bands)
noise_arr = np.stack([np.asarray(g["noise"]) for g in galaxies])
table = {}
for j, b in enumerate(band_names):
    table[b] = flux_arr[:, j]
    table[f"{b}_err"] = noise_arr[:, j]
cat = Catalog(forward, table, flux_unit="cgs_fnu")  # free redshift -> no redshift_col


def fit_catalog(K):
    """Fit the whole catalog with chunk size K; return (wall seconds, CatalogPosterior)."""
    t0 = time.perf_counter()
    cp = cat.fit(key=jax.random.PRNGKey(0), forward_chunk_size=K, **FIT_KW)
    jax.block_until_ready(cp.posteriors[0].samples["redshift"])
    return time.perf_counter() - t0, cp


# One forward photometry evaluation: the inner cost the sampler pays per leapfrog.
_probe = {
    "redshift": jnp.asarray(0.5),
    "sfh_dpl_log_total_mass": jnp.asarray(10.0),
    "dust_tau_diff": jnp.asarray(0.3),
}
jax.block_until_ready(model.predict_photometry(_probe))  # warm the trace
t0 = time.perf_counter()
for _ in range(100):
    jax.block_until_ready(model.predict_photometry(_probe))
fwd_ms = (time.perf_counter() - t0) / 100 * 1e3

fit_wall, catalog = fit_catalog(N_GAL)
n_div = catalog.diagnostics["n_divergent_total"]
print(
    f"fit {N_GAL} galaxies ({model.spec.n_free}-D each) in {fit_wall:.1f} s "
    f"= {fit_wall / N_GAL:.2f} s per posterior; {n_div} divergences"
)

# %% [markdown]
# ## The timing, in detail
#
# The whole catalog is one compiled program, `O(1)` in catalog size `N`: the compile
# is paid once (and the persistent JAX cache elides it on re-runs).
#
# **Whether batching helps depends on the hardware.** Advancing `K` galaxy-chains together
# changes the size of each computation step. The scaling sweep below measures the direction
# on the machine that ran this page.

# %%
backend = jax.devices()[0].platform.upper()
per_gal = fit_wall / N_GAL
N_GRAD = (FIT_KW["n_warmup"] + FIT_KW["n_samples"]) * FIT_KW["n_leapfrog_steps"]
print(f"{'quantity':<42}{'value':>15}")
print("-" * 57)
print(f"{'backend':<42}{backend:>15}")
print(f"{'catalog size N':<42}{N_GAL:>15d}")
print(f"{'free parameters per galaxy':<42}{model.spec.n_free:>15d}")
print(f"{'WavePrecomp LUT build (one-time)':<42}{build_wall:>13.1f} s")
print(f"{'one forward photometry eval':<42}{fwd_ms:>12.2f} ms")
print(f"{'catalog fit wall (K = N)':<42}{fit_wall:>13.1f} s")
print(f"{'  time per posterior':<42}{per_gal:>13.2f} s")
print(f"{'  throughput (posteriors / s)':<42}{N_GAL / fit_wall:>15.2f}")
print("-" * 57)
print(
    f"Each posterior runs {FIT_KW['n_warmup'] + FIT_KW['n_samples']} HMC iterations x "
    f"{FIT_KW['n_leapfrog_steps']} leapfrog steps = {N_GRAD} forward-model gradient\n"
    f"evaluations ({fwd_ms:.2f} ms each). That count, not the {model.spec.n_free} free\n"
    "parameters, sets the cost. Batching K chains changes the per-step overhead: the\n"
    "scaling sweep below measures how the per-galaxy time depends on K on this machine."
)

# %% [markdown]
# ## The parallel speedup: scaling with chunk size and catalog size
#
# `forward_chunk_size=K` sets how many galaxy-chains advance *together* per sampler
# step. The first sweep refits the mock catalog at several chunk sizes, with `K = 1`
# (one chain at a time) as the serial baseline. The second refits catalogs of growing
# size at a fixed chunk size. Each setting is timed once after its compile, and the
# first call, which includes the compile, is reported separately. The sweep uses a
# shorter sampler budget than the science fit above, so the page runs quickly; the
# absolute seconds are not comparable to the fit above.

# %%
SCALE_KW = dict(FIT_KW, n_warmup=10, n_samples=10, n_burnin=2, n_leapfrog_steps=10)
K_SWEEP = [1, 4, 12]
N_SWEEP = [12, 24, 48]
K_FIXED = 12
print(
    f"K sweep: K in {K_SWEEP} on {N_GAL} galaxies.   N sweep: N in {N_SWEEP} at K = {K_FIXED}.\n"
    f"Sweep budget: {SCALE_KW['n_warmup'] + SCALE_KW['n_samples']} HMC iterations x "
    f"{SCALE_KW['n_leapfrog_steps']} leapfrog steps. One warm run per setting after its compile."
)


def mock_catalog(n, seed):
    """A mock catalog of n galaxies drawn like the one above, from its own seed."""
    rng = np.random.default_rng(seed)
    flux, noise = [], []
    for _ in range(n):
        truth = {
            "redshift": jnp.asarray(rng.uniform(0.2, 1.0)),
            "sfh_dpl_log_total_mass": jnp.asarray(rng.uniform(9.5, 11.0)),
            "dust_tau_diff": jnp.asarray(rng.uniform(0.05, 1.0)),
        }
        p = np.asarray(model.predict_photometry(truth))
        err = np.abs(p) / PHOT_SNR
        flux.append(p + rng.normal(size=p.shape) * err)
        noise.append(err)
    flux_arr_n, noise_arr_n = np.stack(flux), np.stack(noise)
    table_n = {}
    for j, b in enumerate(band_names):
        table_n[b] = flux_arr_n[:, j]
        table_n[f"{b}_err"] = noise_arr_n[:, j]
    return Catalog(forward, table_n, flux_unit="cgs_fnu")


def timed_fit(catalog_obj, K):
    """First-call wall time (includes the JIT compile) and one warm wall time [s]."""

    def run():
        t0 = time.perf_counter()
        cp = catalog_obj.fit(key=jax.random.PRNGKey(0), forward_chunk_size=K, **SCALE_KW)
        jax.block_until_ready(cp.posteriors[0].samples["redshift"])
        return time.perf_counter() - t0

    first = run()
    return first, run()


k_rows = []
for K in K_SWEEP:
    first, warm = timed_fit(cat, K)
    k_rows.append((K, first, warm))
    print(f"K={K:2d}  first call {first:7.1f} s   warm {warm:7.1f} s")

n_rows = []
for n in N_SWEEP:
    if n == N_GAL:  # same catalog and chunk as the K-sweep row, so reuse it
        row = next(r for r in k_rows if r[0] == K_FIXED)
        first, warm = row[1], row[2]
    else:
        first, warm = timed_fit(mock_catalog(n, seed=100 + n), K_FIXED)
    n_rows.append((n, first, warm))
    print(f"N={n:3d}  first call {first:7.1f} s   warm {warm:7.1f} s   (K={K_FIXED})")

serial_per_gal = k_rows[0][2] / N_GAL
print(f"\n{'chunk K':>8}{'first call (s)':>16}{'warm (s)':>11}{'s / galaxy':>13}{'speedup':>10}")
print("-" * 58)
for K, first, warm in k_rows:
    per = warm / N_GAL
    print(f"{K:>8d}{first:16.1f}{warm:11.1f}{per:13.3f}{serial_per_gal / per:9.2f}x")
print(f"\n{'catalog N':>10}{'first call (s)':>16}{'warm (s)':>11}{'s / galaxy':>13}")
print("-" * 50)
for n, first, warm in n_rows:
    print(f"{n:>10d}{first:16.1f}{warm:11.1f}{warm / n:13.3f}")

# %%
Ks = np.array([r[0] for r in k_rows], dtype=float)
f_k = np.array([r[1] for r in k_rows])
w_k = np.array([r[2] for r in k_rows])
Ns = np.array([r[0] for r in n_rows], dtype=float)
f_n = np.array([r[1] for r in n_rows])
w_n = np.array([r[2] for r in n_rows])
per_k = w_k / N_GAL

fig, (ax_p, ax_n) = plt.subplots(1, 2, figsize=(FIG_W_WIDE, 4.2))

ax_p.loglog(Ks, per_k, "o-", color=C_POST, mec="white", mew=0.9, ms=7, lw=1.6, label="warm run")
ax_p.set_xticks(Ks)
ax_p.set_xticklabels([str(int(k)) for k in Ks])
ax_p.minorticks_off()
ax_p.set_ylim(per_k.min() / 1.6, per_k.max() * 1.6)
ax_p.set(
    xlabel="chunk size K  [galaxy-chains per step]",
    ylabel=f"wall time per galaxy, N = {N_GAL} [s]",
    title="Time per galaxy vs chunk size",
)
ax_p.legend(frameon=False, fontsize=8, loc="upper left")

ax_n.loglog(Ns, w_n, "o-", color=C_POST, mec="white", mew=0.9, ms=7, lw=1.6, label="warm run")
ax_n.loglog(Ns, f_n, "o", mfc="none", color=C_TRUTH, ms=6, label="first call (includes compile)")
ax_n.loglog(Ns, w_n[0] * Ns / Ns[0], "--", color=C_TRUTH, lw=1.0, label=r"ideal, $\propto N$")
ax_n.set_xticks(Ns)
ax_n.set_xticklabels([str(int(n)) for n in Ns])
ax_n.minorticks_off()
ax_n.set_ylim(min(w_n.min(), f_n.min()) / 1.6, max(w_n.max(), f_n.max()) * 1.6)
ax_n.set(
    xlabel="catalog size N  [galaxies]",
    ylabel="wall time [s]",
    title=f"Wall time vs catalog size (K = {K_FIXED})",
)
ax_n.legend(frameon=False, fontsize=8, loc="upper left")

readable_log(ax_p)
readable_log(ax_n)
fig.suptitle(f"Catalog fit scaling ({machine_label()})", fontsize=9)
fig.tight_layout()
fig.savefig(FIG_DIR / "11_catalog_scaling.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# The table above gives the measured times, and the figure title names the machine. The left
# panel shows time per galaxy against chunk size. The right panel shows wall time against
# catalog size at a fixed chunk. Each point is a single warm run after its compile, so expect
# run-to-run scatter. In this run the time per galaxy rose with the chunk size: on this CPU,
# larger chunks did not pay off, and the chunk size should be chosen by timing a short sweep
# like this one on the hardware you will use. For a GPU, measure throughput with
# `bench/scripts/benchmark_catalog_throughput.py`, which sweeps `forward_chunk_size` and reports
# convergence alongside each rate.

# %% [markdown]
# ## Did the parallel fit recover the truth?
#
# Each galaxy in the `CatalogPosterior` is a full `Posterior` (`catalog.posteriors[i]`),
# carrying its own chain in `.samples`. The three free parameters are stacked over the
# galaxy axis, 16/50/84 percentiles computed per galaxy, and compared to the injected
# truth.
#
# The dust fit (rather than fixed) marginalizes the redshift–dust degeneracy,
# so the intervals are more honest than a dust-fixed model would report. They remain
# *conditional* on the fixed SFH shape, metallicity, and the SSP's baked-in nebular
# logU/escape-fraction. A fully flexible SFH and a *fitted* nebular backend are in
# notebooks [`05`](05_fitting_photometry.py) and
# [`10`](10_fastspecfit_joint_fit.py); this notebook is the parallel machinery and throughput.


# %%
def stack_samples(name):
    """Per-galaxy posterior draws of a free parameter, shape (N, n_samples)."""
    return np.stack([np.asarray(p.samples[name]) for p in catalog.posteriors])


z_samp = stack_samples("redshift")  # (N, n_samples)
m_samp = stack_samples("sfh_dpl_log_total_mass")  # (N, n_samples)
t_samp = stack_samples("dust_tau_diff")  # (N, n_samples)
z_lo, z_med, z_hi = np.percentile(z_samp, [16, 50, 84], axis=1)
m_lo, m_med, m_hi = np.percentile(m_samp, [16, 50, 84], axis=1)
t_lo, t_med, t_hi = np.percentile(t_samp, [16, 50, 84], axis=1)

z_cov = int(np.sum((z_lo <= z_true) & (z_true <= z_hi)))
m_cov = int(np.sum((m_lo <= logm_true) & (logm_true <= m_hi)))
t_cov = int(np.sum((t_lo <= tau_true) & (tau_true <= t_hi)))
dz = (z_med - z_true) / (1.0 + z_true)  # standard photo-z residual
sig_nmad = 1.4826 * np.median(np.abs(dz - np.median(dz)))
dlogm = float(np.median(np.abs(m_med - logm_true)))
dtau = float(np.median(np.abs(t_med - tau_true)))
print(f"Photo-z:   sigma_NMAD(dz/(1+z)) = {sig_nmad:.3f}   (68% interval covers {z_cov}/{N_GAL})")
print(f"log M*:    median |Δ| = {dlogm:.3f} dex             (68% interval covers {m_cov}/{N_GAL})")
print(f"dust tau:  median |Δ| = {dtau:.3f}                 (68% interval covers {t_cov}/{N_GAL})")

# %%
fig, (axz, axm, axt) = plt.subplots(1, 3, figsize=(FIG_W_WIDE, 4.2))

_ebar = dict(fmt="o", ms=5, color=C_POST, mec="white", mew=0.6, elinewidth=1.0, capsize=2)

axz.errorbar(z_true, z_med, yerr=[z_med - z_lo, z_hi - z_med], label="posterior 16/50/84", **_ebar)
_zline = np.array(Z_PRIOR)
axz.plot(_zline, _zline, color=C_TRUTH, lw=1.0, ls="--", label="1:1")
axz.set_xlim(0.15, 1.05)
axz.set_ylim(0.15, 1.05)
axz.set_xlabel("true redshift")
axz.set_ylabel("recovered redshift")
axz.set_title(rf"Photo-z  ($\sigma_{{\rm NMAD}}$ = {sig_nmad:.3f})")
axz.legend(frameon=False, fontsize=8.5, loc="upper left")

axm.errorbar(logm_true, m_med, yerr=[m_med - m_lo, m_hi - m_med], **_ebar)
_mline = np.array([9.3, 11.2])
axm.plot(_mline, _mline, color=C_TRUTH, lw=1.0, ls="--")
axm.set_xlabel(r"true $\log M_\star$ [M$_\odot$]")
axm.set_ylabel(r"recovered $\log M_\star$ [M$_\odot$]")
axm.set_title(rf"$\log M_\star$  ($|\Delta|$ = {dlogm:.3f} dex)")

axt.errorbar(tau_true, t_med, yerr=[t_med - t_lo, t_hi - t_med], **_ebar)
_tline = np.array([0.0, 1.05])
axt.plot(_tline, _tline, color=C_TRUTH, lw=1.0, ls="--")
axt.set_xlim(0.0, 1.05)
_t_lo_all = min(t_lo.min(), tau_true.min())
_t_hi_all = max(t_hi.max(), tau_true.max())
_t_pad = 0.05 * (_t_hi_all - _t_lo_all)
axt.set_ylim(_t_lo_all - _t_pad, _t_hi_all + _t_pad)
axt.set_xlabel(r"true dust $\tau_{\rm diff}$")
axt.set_ylabel(r"recovered dust $\tau_{\rm diff}$")
axt.set_title(rf"Dust $\tau_{{\rm diff}}$  ($|\Delta|$ = {dtau:.3f})")

fig.suptitle(
    f"Catalog of {N_GAL} galaxies fit in parallel (K = {N_GAL}). The mock is drawn from the "
    "fitted model, so this is a best case.",
    fontsize=10,
)
fig.tight_layout()
fig.savefig(FIG_DIR / "11_catalog_recovery.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## What the fit looks like, galaxy by galaxy
#
# Three galaxies from the catalog, at the lowest, middle and highest redshift. Each panel
# shows the mock photometry at the effective band wavelengths, and the posterior SED as its
# median and central 68% band, drawn from the galaxy's own posterior samples. The
# right-hand figure takes the middle galaxy and shows its joint posterior of redshift and
# dust optical depth. Dust and redshift both move the optical and near-IR colors, so the
# contours show how far the fit has to marginalize over that trade-off.

# %%
EX_IDX = [int(np.argmin(z_true)), int(np.argsort(z_true)[N_GAL // 2]), int(np.argmax(z_true))]
WAVE_OBS_AA = np.geomspace(3000.0, 22000.0, 300)  # observed-frame wavelengths [Å]
WAVE_OBS_UM = WAVE_OBS_AA / 1e4
UJY = 1e29  # erg/s/cm^2/Hz -> μJy
PARAM_NAMES = ("redshift", "sfh_dpl_log_total_mass", "dust_tau_diff")

SED_DRAWS = 40  # posterior draws per galaxy used for the SED band (a plotting subsample)


def observed_fnu(pred, z, wave_aa):
    """Observed F_nu [erg/s/cm^2/Hz] from the rest-to-observed L_nu of a prediction.

    ``obs_sed`` returns L_nu; the cosmological projection (1 + z) / (4 pi d_L^2) is applied here.
    """
    d_l = luminosity_distance(z)
    return np.asarray(pred.obs_sed(wave_aa)) * (1.0 + z) / (4.0 * np.pi * d_l**2)


def posterior_sed_band(i):
    """16/50/84 percentiles of the observed F_nu [erg/s/cm^2/Hz] over the galaxy's draws."""
    draws = catalog.posteriors[i].samples
    seds = []
    for k in range(SED_DRAWS):
        p = {name: jnp.asarray(np.asarray(draws[name])[k]) for name in PARAM_NAMES}
        z_k = float(np.asarray(draws["redshift"])[k])
        seds.append(observed_fnu(model.predict(p), z_k, WAVE_OBS_AA))
    return np.percentile(np.stack(seds), [16, 50, 84], axis=0)


lam_eff_um = np.asarray(effective_wavelengths_um(phot_obs))
fig, axes = plt.subplots(1, 3, figsize=(FIG_W_WIDE, 3.9))
for ax, i in zip(axes, EX_IDX):
    lo, med, hi = posterior_sed_band(i)
    ax.fill_between(WAVE_OBS_UM, lo * UJY, hi * UJY, color=C_POST, alpha=0.25, lw=0,
                    label="68% band")
    ax.plot(WAVE_OBS_UM, med * UJY, color=C_POST, lw=1.4, label="posterior median")
    ax.errorbar(lam_eff_um, flux_arr[i] * UJY, yerr=noise_arr[i] * UJY, fmt="o", ms=4,
                color=C_DATA, mec="white", mew=0.5, elinewidth=1.0, capsize=1.5,
                label="mock photometry")
    ax.set_xlim(WAVE_OBS_UM[0], WAVE_OBS_UM[-1])
    ax.set(xscale="log", yscale="log", xlabel=r"observed wavelength [$\mu$m]",
           title=f"z = {z_true[i]:.2f},  log M$_\\star$ = {logm_true[i]:.2f}")
    readable_log(ax, axis="x")
    readable_log(ax)
axes[0].set_ylabel(r"$F_\nu$ [$\mu$Jy]")
axes[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIG_DIR / "11_catalog_examples.png", dpi=300, bbox_inches="tight")
plt.show()

# %%
i_mid = EX_IDX[1]
z_s = np.asarray(catalog.posteriors[i_mid].samples["redshift"])
t_s = np.asarray(catalog.posteriors[i_mid].samples["dust_tau_diff"])
kde = gaussian_kde(np.vstack([z_s, t_s]))
z_grid = np.linspace(z_s.min() - 0.05, z_s.max() + 0.05, 120)
t_grid = np.linspace(max(0.0, t_s.min() - 0.1), t_s.max() + 0.1, 120)
zz, tt = np.meshgrid(z_grid, t_grid)
dens_grid = kde(np.vstack([zz.ravel(), tt.ravel()])).reshape(zz.shape)
# Contour levels that enclose 68% and 95% of the posterior mass on the grid.
dens_sorted = np.sort(dens_grid.ravel())[::-1]
cdf = np.cumsum(dens_sorted) / dens_sorted.sum()
levels = sorted(dens_sorted[np.searchsorted(cdf, p)] for p in (0.95, 0.68))

fig, ax = plt.subplots(figsize=(FIG_W_SINGLE, 4.0))
ax.scatter(z_s, t_s, s=6, color=C_POST, alpha=0.35, lw=0, label="posterior draws")
ax.contour(zz, tt, dens_grid, levels=levels, colors=[C_POST], linewidths=[1.0, 1.6])
ax.plot([], [], color=C_POST, lw=1.6, label="68% and 95% contours")
ax.plot(z_true[i_mid], tau_true[i_mid], "*", ms=13, color=C_TRUTH, mec="white", label="truth")
ax.set(
    xlabel="redshift",
    ylabel=r"dust $\tau_{\rm diff}$",
    title=f"Joint posterior, galaxy with z = {z_true[i_mid]:.2f}",
)
ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(FIG_DIR / "11_catalog_posterior_zt.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Are the intervals calibrated?
#
# If the posteriors are right, each true value should sit inside its per-galaxy posterior
# at the rate the posterior claims. The **pull**, $(\text{median} - \text{truth})/\sigma$,
# tests that against a unit Gaussian. The left panel pools the pulls of all three parameters.
# The **coverage** panel asks the same question at every interval width: the fraction of
# galaxies whose truth falls inside the central $X\%$ interval, plotted against $X$. A
# calibrated posterior follows the diagonal. With a catalog this small, the pulls and the
# coverage steps are coarse, so read the printed pull mean and width against the unit
# Gaussian values (0 and 1) as a check, not as a test.

# %%
PARAMS = [
    ("redshift", z_samp, z_true, r"redshift $z$"),
    ("sfh_dpl_log_total_mass", m_samp, logm_true, r"$\log M_\star$"),
    ("dust_tau_diff", t_samp, tau_true, r"dust $\tau_{\rm diff}$"),
]
LEVELS = np.linspace(0.05, 0.95, 19)

pulls = []
for name, samp, truth, _ in PARAMS:
    pull = (np.median(samp, axis=1) - truth) / samp.std(axis=1)
    pulls.append(pull)
    print(f"pull {name:24s} mean {pull.mean():+.2f}   std {pull.std():.2f}   (unit Gaussian: 0, 1)")
pooled = np.concatenate(pulls)
print(f"pooled ({pooled.size} pulls):            mean {pooled.mean():+.2f}   std {pooled.std():.2f}")

coverage = {}
for name, samp, truth, _ in PARAMS:
    frac = []
    for lev in LEVELS:
        lo, hi = np.percentile(samp, [50 - 50 * lev, 50 + 50 * lev], axis=1)
        frac.append(np.mean((lo <= truth) & (truth <= hi)))
    coverage[name] = np.array(frac)

fig, (ax_h, ax_c) = plt.subplots(1, 2, figsize=(FIG_W_WIDE, 4.0))
x_gauss = np.linspace(-4.0, 4.0, 300)
ax_h.hist(
    pooled,
    bins=np.linspace(-4, 4, 17),
    density=True,
    color=C_POST,
    alpha=0.8,
    ec="white",
    label=f"{pooled.size} pulls, {N_GAL} galaxies x 3 parameters",
)
ax_h.plot(x_gauss, np.exp(-0.5 * x_gauss**2) / np.sqrt(2 * np.pi), color=C_TRUTH, lw=1.2,
          label="unit Gaussian")
ax_h.set(
    xlabel=r"pull $(\mathrm{median} - \mathrm{truth}) / \sigma$",
    ylabel="probability density",
    xlim=(-4, 4),
    title="Pulls, all parameters pooled",
)
ax_h.legend(frameon=False, fontsize=8, loc="upper left")

ax_c.plot([0, 1], [0, 1], "--", color=C_TRUTH, lw=1.0, label="calibrated")
for (name, _, _, label), mk in zip(PARAMS, ("o", "s", "^")):
    ax_c.plot(LEVELS, coverage[name], mk, ms=4.5, mec="white", mew=0.5, label=label)
ax_c.set(
    xlim=(0, 1),
    ylim=(0, 1),
    xlabel="nominal central interval",
    ylabel="fraction of galaxies inside",
    title="Coverage of central intervals",
)
ax_c.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIG_DIR / "11_catalog_calibration.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Summary
#
# - A catalog of independent galaxies is **embarrassingly parallel**, and each
#   galaxy is a cheap low-dimensional posterior. This notebook fits them with
#   per-galaxy HMC (`mcmc_hmc`; `mcmc_nuts` vectorizes too). `Catalog.fit`
#   defaults to MAP; we choose HMC here because its fixed-length trajectories keep
#   per-posterior cost predictable.
# - **`Catalog.fit(method="mcmc_hmc", forward_chunk_size=K)`** fits the catalog as one
#   compiled program: `K` galaxies advance per sampler step, and the compiled graph is
#   `O(1)` in catalog size. `K` sets how the work is grouped, so it is a throughput choice
#   to make by timing, as in the sweep above.
# - **The per-posterior cost is the sampler, not the dimensionality.** The number of
#   forward-model gradient evaluations per posterior is printed in the timing cell. The
#   3 free parameters are cheap; the SED evaluations are the cost.
# - **Free redshift rides `WavePrecomp`**: the LUT is tabulated over redshift, so
#   a photo-z fit interpolates the table instead of re-integrating per step. The
#   wNE SSP (baked nebular emission) keeps the line-boosted colors at zero
#   per-step cost.
# - The vectorized fit **returns photo-z, stellar mass, and dust** across the
#   catalog, even with the dust–redshift degeneracy left free.
# - **For a GPU or a large catalog**, the chunk size is a hardware question. Measure it
#   with `bench/scripts/benchmark_catalog_throughput.py` on the device you will use. For
#   cluster-scale catalogs see `scripts/slurm/`.
