"""
Full galaxy SED with IGM absorption applied at multiple redshifts
==================================================================

A young Lyman-break galaxy SED is built at each of a sequence of redshifts
(``z = 1, 3, 5, 7``) with the Inoue et al. 2014 IGM transmission applied on the
observed-frame axis. The characteristic spectral signatures move with redshift:

- 1216 Å Lyα → (1+z) × 1216 Å in the observed frame
- The 912 Å Lyman limit moves redward, to 912 (1+z) Å (dotted lines)
- Cumulative Lyman forest absorption strengthens with z

The curves are the observed-frame ν L_ν from ``obs_sed``, which includes the
IGM. They are luminosities, so the cosmological distance dimming is not
applied and the curves can be compared in shape only.

A band drops out once its blue side falls on the Lyman limit: the u band
(3543 Å) at z ≳ 2.9, g (4770 Å) at z ≳ 4.2, and r (6231 Å) at z ≳ 5.8. This is
the principle behind Lyman-break (dropout) selection (Steidel et al. 1996).

References:

- Inoue et al. 2014, MNRAS, 442, 1805
- Steidel et al. 1996, AJ, 112, 352 (LBG dropout origins)

"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress XLA/PjRt C++ INFO+WARNING logs

import warnings

import jax
import matplotlib.pyplot as plt
import numpy as np

import tengri
from tengri.plot import setup_style

setup_style()
warnings.filterwarnings("ignore", message=".*BakedInBackend.*")

REDSHIFTS = [1.0, 3.0, 5.0, 7.0]
COLORS = plt.cm.viridis(np.linspace(0.1, 0.85, len(REDSHIFTS)))

C_AA_PER_S = 2.998e18
SFH = {
    "type": "dpl",
    "all_params": tengri.Fixed(tengri.DEFAULT),
    "tau_gyr": 0.3,
    "log_total_mass": 10.0,
    "alpha": 3.0,
    "beta": 2.0,
}
DUST = {
    "law": "power_law",
    "type": "two_component",
    "all_params": tengri.Fixed(tengri.DEFAULT),
    "tau_diff": 0.1,
    "tau_bc": 0.1,
}
LYMAN_LIMIT_REST = 912.0  # Angstrom
BANDS = {
    "u": 3543,
    "g": 4770,
    "r": 6231,
    "i": 7625,
    "z": 9134,
    "Y": 10200,
    "J": 12300,
    "H": 16400,
}

# Observed-frame grid, shared by every redshift
wave_obs = np.geomspace(500.0, 2.0e4, 3000)

fig, ax = plt.subplots(figsize=(7.4, 4.8))
curves = []
for z, color in zip(REDSHIFTS, COLORS):
    model = tengri.SEDModel.build(
        tengri.load_ssp("fsps_prsc_miles_chabrier"),
        sfh=SFH,
        dust_attenuation=DUST,
        igm={"type": "inoue14"},
        redshift=tengri.Fixed(z),
    )
    p = dict(model.spec.sample(jax.random.PRNGKey(0)))
    out = model.predict(p)
    # obs_sed: L_nu on the observed axis, with the IGM of the model applied
    nu_lnu = C_AA_PER_S / wave_obs * np.asarray(out.obs_sed(wave_obs))
    curves.append(nu_lnu)
    ax.loglog(wave_obs, nu_lnu, color=color, lw=1.5, label=f"$z={z:g}$")

for z, color in zip(REDSHIFTS, COLORS):
    ax.axvline(LYMAN_LIMIT_REST * (1.0 + z), color=color, lw=0.6, ls=":", alpha=0.8)
ax.text(
    0.97,
    0.04,
    "dotted: Lyman limit 912 (1+z) Å",
    transform=ax.transAxes,
    fontsize=8,
    color="0.4",
    ha="right",
)

for name, lam in BANDS.items():
    ax.axvline(lam, color="0.85", lw=0.4, alpha=0.4)
    ax.text(
        lam,
        0.97,
        name,
        fontsize=7,
        color="0.5",
        ha="center",
        va="top",
        transform=ax.get_xaxis_transform(),
    )

top = max(np.max(c) for c in curves)
ax.set(
    xlim=(500, 2e4),
    ylim=(top * 1e-5, top * 3.0),
    xlabel=r"Observed wavelength $\lambda$ [$\mathrm{\AA}$]",
    ylabel=r"$\nu L_\nu$  [erg s$^{-1}$]  (no distance dimming)",
)
ax.legend(frameon=False, fontsize=8, loc="upper left")

fig.tight_layout()
plt.savefig("plot_sed_with_igm.png", dpi=150, bbox_inches="tight")
