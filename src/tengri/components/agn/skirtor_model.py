# SPDX-License-Identifier: BSD-3-Clause
"""SKIRTOR clumpy torus (Stalevski et al. 2012, 2016) SEDModelComponent.

Implements the SKIRTOR clumpy torus model on the SEDModelComponent contract,
enabling use of radiative-transfer templates in the model-building API.

This is an opt-in adapter, the existing AGNSEDComponent continues to
support SKIRTOR through the unified AGN registry.

References
----------
.. [1] M. Stalevski et al., "3D radiative transfer modelling of the dusty
   tori around active galactic nuclei as a clumpy two-phase medium," MNRAS, 420, 2756 (2012).
   arXiv:1109.1286. https://doi.org/10.1111/j.1365-2966.2011.19775.x
.. [2] M. Stalevski, C. Ricci, Y. Ueda, P. Lira, J. Fritz, and M. Baes,
   "The dust covering factor in active galactic nuclei," MNRAS, 458,
   2288 (2016). arXiv:1602.06954. bibcode:2016MNRAS.458.2288S.
   https://doi.org/10.1093/mnras/stw444
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from tengri.components.agn._lbol_reference import reference_evaluation, rescale
from tengri.components.agn._params import PARAMS as _AGN_PARAMS
from tengri.components.agn._publication import (
    INCLINATION_GL_ORDER,
    inclination_quadrature,
    with_lsun_outputs,
    with_lsun_siblings,
)
from tengri.components.agn._template_grid import native_bolometric_nu
from tengri.components.agn.disc_cigale import (
    adaf_disk_limits,
    adaf_disk_parts,
    schartmann2005_disk_limits,
    skirtor_disk_limits,
)
from tengri.components.sed_model_component import SEDModelComponent
from tengri.config.exceptions import ConfigError
from tengri.parameters.priors import Uniform
from tengri.protocols.component import SEDComponentConfig, SEDComponentState, declared_prior
from tengri.utils.physics_constants import C_AA
from tengri.utils.scale import log10_magnitude

__all__ = ["SKIRTORTorus"]

#: Single source of truth for EVERY class-level declared parameter's bounds
#: and default: the corresponding canonical ``agn_*`` declaration in
#: ``_params.py``. Read once at class-definition time so no class attribute
#: below can drift from it the way ``oa_skirtor`` did (this class restated a
#: stale ``Uniform(20.0, 60.0, default=40.0)`` while the canonical declaration
#: -- and this class's own vendored grid, ``data/skirtor_templates_v3.h5``,
#: ``grid/opening_angle`` = [10, 80] -- had moved to ``[10, 80]``; Task 1 fix
#: round 1, finding 2) and the way ``polar_beta`` restated a stale
#: ``Uniform(1.0, 2.5)`` against the canonical ``[1.0, 2.0]`` (Task 14 fix
#: round 1). Task 14 fix round 2: a re-review found the SAME drift class
#: twice more (``polar_ebv`` default 0.1 vs canonical 0.03; ``log_lbol``
#: default 11.0 vs canonical 10.0) after the round-1 fix had already derived
#: ten of the twelve -- so ALL twelve are now derived, with none left as a
#: literal a future reviewer would have to notice by hand.
_LOG_LBOL_PRIOR = declared_prior(_AGN_PARAMS, "agn_log_lbol")
_OA_SKIRTOR_PRIOR = declared_prior(_AGN_PARAMS, "agn_oa_skirtor")
_TAU_SKIRTOR_PRIOR = declared_prior(_AGN_PARAMS, "agn_tau_skirtor")
_P_SKIRTOR_PRIOR = declared_prior(_AGN_PARAMS, "agn_p_skirtor")
_Q_SKIRTOR_PRIOR = declared_prior(_AGN_PARAMS, "agn_q_skirtor")
_COS_INC_PRIOR = declared_prior(_AGN_PARAMS, "agn_cos_inc")
_RADIUS_RATIO_PRIOR = declared_prior(_AGN_PARAMS, "agn_radius_ratio")
_POLAR_EBV_PRIOR = declared_prior(_AGN_PARAMS, "agn_polar_ebv")
_POLAR_T_PRIOR = declared_prior(_AGN_PARAMS, "agn_polar_T")
_POLAR_BETA_PRIOR = declared_prior(_AGN_PARAMS, "agn_polar_beta")
#: R17 (Task 16): renamed from ``_BAND_FRAC_PRIOR``/``agn_band_frac``. This
#: class's covering-fraction attribute and the composable ``skirtor_torus_block``
#: (and six OTHER composable torus blocks) always meant the same physical
#: quantity under two different declared names -- ``_params.py``'s own
#: deprecation note had it backwards (called agn_torus_frac deprecated in
#: FAVOR of agn_band_frac, the name with exactly one consumer: this class).
_TORUS_FRAC_PRIOR = declared_prior(_AGN_PARAMS, "agn_torus_frac")
_DELTA_PRIOR = declared_prior(_AGN_PARAMS, "agn_delta")

#: The SKIRTOR disc is a piecewise power law that is exactly zero outside [8 nm, 1e6 nm]
#: (the limits of ``disc_cigale.skirtor_disk_spectrum``). The lower edge (80 A) is a jump of the
#: emitted disc, so it carries a node pair one part in 1e9 either side, and the trapezoid does
#: not straddle it. The upper edge (1e7 A) needs none: the tabulated disc is already zero at
#: that template node, and a node inside the last template interval would break its
#: interpolation (linear in flux toward the zero node) into a wrong power law. [Angstrom]
_NM_TO_AA = 10.0
#: The SKIRTOR disc's own piecewise breakpoints [Angstrom]. They are nodes for every
#: ``disk_type``: the re-tilt divides by the SKIRTOR disc, and its support gates the disc.
_DISC_BREAKPOINTS_AA = tuple(float(x) * _NM_TO_AA for x in skirtor_disk_limits())


def _selected_disc_breaks_aa(disk_type: int, delta):
    """Breakpoints [Angstrom] of the selected disc, from the limits ``disc_cigale`` uses.

    Returns a host array for ``disk_type`` 0 and 1 (constants), and a JAX array for the ADAF
    disc (2), whose thin-disc limits move with the traced blend weight ``delta``.
    """
    # The limits are constants built with ``jnp``; under ``jit`` an eager ``np.asarray`` of
    # them sees a tracer, so they are read at compile time.
    if disk_type == 0:
        with jax.ensure_compile_time_eval():
            return np.asarray(skirtor_disk_limits()) * _NM_TO_AA
    if disk_type == 1:
        with jax.ensure_compile_time_eval():
            return np.asarray(schartmann2005_disk_limits()) * _NM_TO_AA
    if disk_type == 2:
        return adaf_disk_limits(delta) * _NM_TO_AA
    raise ValueError(
        f"disk_type must be 0 (SKIRTOR), 1 (Schartmann2005), or 2 (ADAF/Lopez24); "
        f"got {disk_type!r}."
    )


#: Polar-integrand breakpoints [Angstrom] besides the template nodes: the SMC extinction curve
#: switches from cubic to linear at x = 1000 / nm = 3.69 (lambda = 1000 / 3.69 nm) and the cubic
#: crosses zero (the max(., 0) clamp) at the root of its polynomial in x.
_SMC_CUBIC_LINEAR_AA = 10.0 * 1000.0 / 3.69
_SMC_ZERO_CROSSING_AA = (
    10.0
    * 1000.0
    / float(
        max(
            (
                r.real
                for r in np.roots([0.0296, -0.3774, 1.5848, -0.8175])
                if abs(r.imag) < 1e-12 and r.real > 0
            ),
        )
    )
)
_POLAR_BREAKPOINTS_AA = (
    80.0,
    100.0,
    1.0e3,
    _SMC_CUBIC_LINEAR_AA,
    _SMC_ZERO_CROSSING_AA,
    5.0e4,
    1.0e7,
)
#: Gauss-Legendre nodes per polar segment (smallest order at 1e-8; see the ``_polar_quadrature``).
_POLAR_GL_ORDER: int = 4


def _polar_quadrature(native_wave, disc_breaks_aa, dtype):
    """Gauss-Legendre nodes and weights in ln(lambda) for the polar absorbed power.

    Segments run between every template node, every polar breakpoint and every breakpoint
    of the selected disc in [80 A, 1e7 A], where the disc is nonzero. Returned weights include
    the ln(lambda) measure, so ``sum(w * L_nu * c / lambda)`` is the bolometric integral.

    Parameters
    ----------
    native_wave : array_like, shape (n_native,)
        The SKIRTOR template's own wavelength nodes [Angstrom].
    disc_breaks_aa : array_like
        Breakpoints of the selected disc [Angstrom]; a traced array for the ADAF disc, whose
        limits depend on ``delta`` (zero-width segments then carry zero weight).
    dtype : dtype
        Floating dtype of the returned arrays.

    Returns
    -------
    lam : ndarray, shape (n_segment * n_gl,)
        Quadrature wavelengths [Angstrom].
    weight : ndarray, shape (n_segment * n_gl,)
        Weights in d(ln lambda) [dimensionless].
    """
    x, w = np.polynomial.legendre.leggauss(_POLAR_GL_ORDER)
    static = np.concatenate(
        [np.asarray(native_wave, dtype=np.float64), np.asarray(_POLAR_BREAKPOINTS_AA)]
    )
    if isinstance(disc_breaks_aa, np.ndarray):
        brk = np.unique(np.concatenate([static, disc_breaks_aa]))
        brk = jnp.asarray(brk[(brk >= 80.0) & (brk <= 1.0e7)], dtype=dtype)
    else:
        both = jnp.concatenate([jnp.asarray(static, dtype=dtype), disc_breaks_aa.astype(dtype)])
        brk = jnp.clip(jnp.sort(both), 80.0, 1.0e7)
    la, lb = jnp.log(brk[:-1]), jnp.log(brk[1:])
    lam = jnp.exp(la[:, None] + 0.5 * (x[None, :] + 1.0) * (lb - la)[:, None])
    weight = 0.5 * (lb - la)[:, None] * w[None, :]
    return lam.ravel().astype(dtype), weight.ravel().astype(dtype)


def _native_publication_wave(native_wave, disc_breaks_aa, dtype) -> jnp.ndarray:
    """Template nodes, disc breakpoints and edges, and the diagnostic wavelengths, ascending.

    A constant under ``jit`` and ``grad`` for ``disk_type`` 0 and 1; for the ADAF disc the
    moving limits are sorted into the node set as traced values.
    """
    # The disc steps from zero to its value at the lower edge; the two neighbors of the edge
    # node bracket that step so no segment of the closed-form integral straddles it. They sit
    # a few ulp from the edge: 1e-13 in float64, which leaves a chord across the pair of under
    # 1e-12 of the disc power, and 4e-7 in float32, where a smaller gap collapses onto the edge
    # and leaves a chord across the preceding template segment (a 3e-4 error in the disc power).
    edge_gap = 1.0e-13 if np.dtype(dtype).itemsize >= 8 else 4.0e-7
    static = np.unique(
        np.concatenate(
            [
                np.asarray(native_wave, dtype=np.float64),
                np.asarray(_DISC_BREAKPOINTS_AA),
                np.asarray(
                    [
                        x
                        for e in _DISC_EDGE_AA
                        for x in (e * (1.0 - edge_gap), e, e * (1.0 + edge_gap))
                    ]
                ),
                np.asarray(_DIAGNOSTIC_AA),
            ]
        )
    )
    if isinstance(disc_breaks_aa, np.ndarray):
        return jnp.asarray(np.unique(np.concatenate([static, disc_breaks_aa])), dtype=dtype)
    return jnp.sort(
        jnp.concatenate([jnp.asarray(static, dtype=dtype), disc_breaks_aa.astype(dtype)])
    )


#: Wavelengths where the analytic SKIRTOR disc steps from zero [Angstrom].
_DISC_EDGE_AA = (80.0,)
#: 2500 A, 6 um and 12 um: the diagnostic nodes [Angstrom].
_DIAGNOSTIC_AA = (2500.0, 6.0e4, 1.2e5)


@dataclass(frozen=True)
class SKIRTORTorusConfig(SEDComponentConfig):
    """Configuration for SKIRTOR torus templates.

    Parameters
    ----------
    grid_path : str or None
        Path to SKIRTOR template grid (.npz or .h5). If None, templates
        are not pre-loaded (deferred to first use in predict).
    disk_type : int
        Disc spectrum model selector (CIGALE ``skirtor2016.py`` ``disk_type``).
        Options:

        - 0: SKIRTOR intrinsic disc (Stalevski et al. 2012)
        - 1: Schartmann et al. (2005) disc
        - 2: ADAF -> thin-disc blend (Lopez et al. 2024)

        Default: 0. tengri's SKIRTOR template grid bundles the SKIRTOR
        *intrinsic* disc, so ``disk_type=0`` with ``delta=0`` reproduces the
        tabulated disc bit-for-bit. ``disk_type`` re-tilts the disc spectral
        shape relative to that intrinsic disc (CIGALE's module default is 1
        (Schartmann); set ``disk_type=1`` to match it).
    """

    grid_path: str | None = None
    disk_type: int = 0  # 0 reproduces the SKIRTOR-intrinsic template disc bit-exactly


@dataclass(frozen=True)
class SKIRTORTorusState(SEDComponentState):
    """Cached SKIRTOR template data.

    Attributes
    ----------
    name : str
        Component identifier.
    skirtor_fn : callable or None
        Compiled interpolation function from create_skirtor_from_grid,
        or None if templates are not available.
    """

    name: str = "skirtor"
    skirtor_fn: Any | None = None


@dataclass(frozen=True)
class SKIRTORTorus(SEDModelComponent):
    r"""Clumpy torus SED from SKIRTOR radiative-transfer models.

    A pure-JAX implementation with C1 gradients via node-exact monotone cubic
    (PCHIP) interpolation along every axis of the library (tau, p, q, opening
    angle, radius ratio, cos inclination). Publishes separate disc and torus contributions, with
    polar dust wire-in for Type 1 sightlines.

    Attributes
    ----------
    name : str
        Component registry key: ``"skirtor"``.
    parameter_prefix : str
        Parameter namespace: ``"agn_"``.
    config : SKIRTORTorusConfig
        Frozen configuration (grid path).

    Free parameters (class-level declarations, auto-discovered)
    -----------------------------------------------------------
    log_lbol : Uniform
        log₁₀(L_bol / L_sun). [dex, 8–14]
    tau_skirtor : Uniform
        Edge-on optical depth at 9.7 μm. [dimensionless, 3–11]
    p_skirtor : Uniform
        Radial dust density power-law gradient. [dimensionless, 0–1.5]
    q_skirtor : Uniform
        Polar dust density power-law gradient. [dimensionless, 0–1.5]
    oa_skirtor : Uniform
        Torus half-opening angle. [degrees, 10–80]
    cos_inc : Uniform
        Cosine of inclination (1 = face-on, 0 = edge-on). [dimensionless, 0–1]
    torus_frac : Uniform
        AGN torus covering factor: L_AGN / L_total in a configurable band
        (CIGALE convention). Renamed from ``band_frac`` (R17, Task 16): the
        composable ``skirtor_torus_block`` and six other composable torus
        blocks always called this same quantity ``agn_torus_frac``.
        [dimensionless, 0–1]
    polar_ebv : Uniform
        Polar dust E(B-V) (Type-1 sightline only). [mag, 0–0.5]
    polar_T : Uniform
        Polar dust graybody temperature. [K, 50–150]
    polar_beta : Uniform
        Polar dust emissivity index (Casey 2012 modified blackbody).
        [dimensionless, 1–2]
    delta : Uniform
        Disc spectral slope modulation (CIGALE ``skirtor2016`` delta).
        [dimensionless, -1.0–1.0]. For ``disk_type`` 0/1 it tilts the disc
        power-law index at 100–5000 Å via α_mid = -1.5 + delta; for
        ``disk_type=2`` it is the ADAF->thin-disc blend weight (clipped to
        [0, 1]). Default 0.0 (no modulation).

    Cross-component outputs
    -----------------------
    log_L_agn_disc, log_L_agn_torus : dex
        log10 of the angle-integrated bolometric power of the disc light that escapes the torus
        and polar dust and of the torus dust thermal emission [dex re erg/s]: the mean over the
        sphere of the line-of-sight power below,
        :math:`\tfrac12\int_0^\pi L(\theta)\sin\theta\,d\theta = \int_0^1 L(\mu)\,d\mu`
        with :math:`\mu = \cos i`, taken by Gauss-Legendre on each interval between the
        template's own inclination nodes. Independent of ``cos_inc``. The disc is net of the
        power the polar dust takes from the cone (``log_L_agn_polar_dust``) and is the part
        inside the support of the emitted disc (8 nm to 1e6 nm). SKIRTOR conserves energy over
        the template's whole native range (10 A to 1e8 A), so the four sphere powers add up to
        the accretion power,

        .. math::

            P_{\rm disc} + P_{\rm torus} + P_{\rm polar} + P_{\rm unemitted}
            = 10^{\log L_{\rm bol}}\,L_\odot\,f,

        with :math:`f` = ``torus_frac`` the AGN share that multiplies every piece.
    log_L_agn_disc_unemitted : dex
        log10 of the sphere-mean power of the escaping template disc outside the support of
        the emitted disc [dex re erg/s]: the part below 8 nm (the CIGALE ``skirtor2016`` disc
        that the component emits starts there) and above 1e6 nm. It is part of the accretion
        power the library carries and so of the ledger above, but it is **not in the emitted
        SED**: the model has no template of that light, which the torus absorbs when it is
        obscured. Independent of ``cos_inc``, ``delta`` and the polar dust.
        ``log_L_agn_disc_unemitted_los`` is the same along the sightline ``cos_inc``.
    log_L_agn_polar_dust : dex
        log10 of the power the polar dust absorbs from the disc light emitted into the polar
        cone and re-emits as a graybody [dex re erg/s]:
        :math:`\int_0^1 w(\mu)\,A(\mu)\,d\mu`, with :math:`A(\mu)` the absorbed power of the
        disc emitted along :math:`\mu` and :math:`w` the Type-1 weight of the SED, the logistic
        in :math:`\cos i` of width 0.025 about :math:`\sin\Phi` (:math:`\Phi` the torus
        half-opening angle ``oa_skirtor``) that attenuates the observed disc. The weight that
        removes the power from each sightline is the weight that sums it, so the emitted SEDs
        conserve energy over the sphere. It does not depend on ``cos_inc``. ``-inf`` is an
        absent piece (no polar dust at ``polar_ebv = 0``).
    log_L_agn_disc_los, log_L_agn_torus_los : dex
        log10 of the disc and torus-dust power integrated over the SED emitted along the
        sightline ``cos_inc`` [dex re erg/s]; the disc after the polar dust's Type-1-masked
        attenuation, as in the SED. They follow SKIRTOR's own anisotropy: the library
        stores each record divided by its dust integral, and the ``norm`` records that carry the
        flux ratio between inclinations are restored. At a library inclination (and library
        parameters) they are the record's power times the one scale of the normalization.
    L_agn_<piece>_lsun : Lsun
        Each ``log_L_agn_<piece>`` above in solar luminosities.
    L_2500_30deg : erg/s/Hz
        Specific luminosity at 2500 Å, θ=30°; feeds X-ray normalization.
    L_6um : erg/s/Hz
        Specific luminosity at 6 μm for mid-IR diagnostics.
    L_12um : erg/s/Hz
        Specific luminosity at 12 μm for mid-IR diagnostics.

    Notes
    -----
    **JIT-compatible**: yes, predict() is pure JAX.

    **Gradient-safe**: yes, the node-exact PCHIP interpolation of the templates is C1.

    **Requires template grid**: The SKIRTOR template library (~1 GB) must be
    downloaded separately and pointed to via ``grid_path`` in config. The
    ``load`` raises when ``grid_path`` is unset or unreadable; the torus never emits zero
    silently (#1738). Remove the component to run without a torus.

    **Polar dust**: the observed disc is attenuated on Type 1 sightlines (cos_inc ≥
    cos(90° - oa)) via the smooth sigmoid from polar_dust.py. The re-emitted power does not
    depend on the sightline: it is the disc light emitted into the polar cone (the
    solid-angle integral of the disc emission over the cone) that the dust absorbs, re-emitted
    as a Casey-2012 modified blackbody. This class's polar dust is bundled
    into its own ``predict()``, independent of the composable path, where
    it is instead owned end to end by the standalone ``atten='polar_dust'``
    block (see ``blocks/atten.py::polar_dust_reemission_lnu``).

    **Citation**: Stalevski et al. 2016 (SKIRTOR); Yang et al. 2020, §2.2.2
    (polar dust + anisotropy).

    Examples
    --------
    Minimal model with SKIRTOR torus::

        from tengri import SEDModel, Fixed, DEFAULT, Uniform, builders
        from tengri.components.agn.skirtor_model import SKIRTORTorus

        # Register and use
        model = SEDModel.build(
            ssp_data=ssp,
            observation=obs,
            sfh=builders.sfh.dpl(alpha=Fixed(1.5), beta=Fixed(1.0)),
            dust_attenuation={"type": "two_component", "all_params": Fixed(DEFAULT)},
            agn=SKIRTORTorus(config=SKIRTORTorusConfig(grid_path="path/to/grid.h5")),
        )

    See Also
    --------
    tengri.components.agn.skirtor : template loader and interpolation.
    """

    name = "skirtor"
    parameter_prefix = "agn_"
    config: SKIRTORTorusConfig = field(default_factory=SKIRTORTorusConfig)

    # Free parameters: auto-discovered
    log_lbol = Uniform(
        _LOG_LBOL_PRIOR.lo,
        _LOG_LBOL_PRIOR.hi,
        description="AGN bolometric luminosity",
        units="dex (L_sun)",
        default=_LOG_LBOL_PRIOR.default,
    )
    tau_skirtor = Uniform(
        _TAU_SKIRTOR_PRIOR.lo,
        _TAU_SKIRTOR_PRIOR.hi,
        description="9.7 µm optical depth (Stalevski et al.)",
        units="dimensionless",
        default=_TAU_SKIRTOR_PRIOR.default,
    )
    p_skirtor = Uniform(
        _P_SKIRTOR_PRIOR.lo,
        _P_SKIRTOR_PRIOR.hi,
        description="Radial dust density gradient",
        units="dimensionless",
        default=_P_SKIRTOR_PRIOR.default,
    )
    q_skirtor = Uniform(
        _Q_SKIRTOR_PRIOR.lo,
        _Q_SKIRTOR_PRIOR.hi,
        description="Polar dust density gradient",
        units="dimensionless",
        default=_Q_SKIRTOR_PRIOR.default,
    )
    oa_skirtor = Uniform(
        _OA_SKIRTOR_PRIOR.lo,
        _OA_SKIRTOR_PRIOR.hi,
        description="Torus half-opening angle",
        units="deg",
        default=_OA_SKIRTOR_PRIOR.default,
    )
    cos_inc = Uniform(
        _COS_INC_PRIOR.lo,
        _COS_INC_PRIOR.hi,
        description="Cosine of inclination",
        units="dimensionless",
        default=_COS_INC_PRIOR.default,
    )
    radius_ratio = Uniform(
        _RADIUS_RATIO_PRIOR.lo,
        _RADIUS_RATIO_PRIOR.hi,
        description="Torus outer/inner radius ratio",
        units="dimensionless",
        default=_RADIUS_RATIO_PRIOR.default,
    )
    torus_frac = Uniform(
        _TORUS_FRAC_PRIOR.lo,
        _TORUS_FRAC_PRIOR.hi,
        description="AGN torus covering factor (L_AGN / L_total, CIGALE convention)",
        units="dimensionless",
        default=_TORUS_FRAC_PRIOR.default,
    )
    polar_ebv = Uniform(
        _POLAR_EBV_PRIOR.lo,
        _POLAR_EBV_PRIOR.hi,
        description="Polar dust E(B-V) (Type-1 sightline)",
        units="mag",
        default=_POLAR_EBV_PRIOR.default,
    )
    polar_T = Uniform(
        _POLAR_T_PRIOR.lo,
        _POLAR_T_PRIOR.hi,
        description="Polar dust graybody temperature",
        units="K",
        default=_POLAR_T_PRIOR.default,
    )
    polar_beta = Uniform(
        _POLAR_BETA_PRIOR.lo,
        _POLAR_BETA_PRIOR.hi,
        description="Polar dust emissivity index",
        units="dimensionless",
        default=_POLAR_BETA_PRIOR.default,
    )
    delta = Uniform(
        _DELTA_PRIOR.lo,
        _DELTA_PRIOR.hi,
        description="Disc spectral slope modulation delta (CIGALE skirtor2016). "
        "For disk_type 0/1 it tilts the optical-MIR disc slope; for disk_type 2 "
        "it is the ADAF->thin-disc blend weight (clipped to [0, 1]).",
        units="dimensionless",
        default=_DELTA_PRIOR.default,
    )
    # NOTE: this standalone component normalizes frac_agn bolometrically, CIGALE's default
    # ``lambda_fracAGN="0/0"``. The band-restricted CIGALE window is exposed on the composable
    # AGN as ``agn={'ir_frac_window': (lmin_um, lmax_um)}`` (#3010).

    # Cross-component outputs
    outputs: ClassVar[dict[str, str]] = with_lsun_outputs(
        {
            "log_L_agn_disc": "dex",
            "log_L_agn_disc_los": "dex",
            "log_L_agn_disc_unemitted": "dex",
            "log_L_agn_disc_unemitted_los": "dex",
            "log_L_agn_torus": "dex",
            "log_L_agn_torus_los": "dex",
            "log_L_agn_polar_dust": "dex",
            "log_L_agn_polar_dust_los": "dex",
            "L_2500_30deg": "erg/s/Hz",
            "L_6um": "erg/s/Hz",
            "L_12um": "erg/s/Hz",
        }
    )

    def load(self, wave: jnp.ndarray | None = None) -> Any | None:
        """Load SKIRTOR v3 template grid with separate components.

        Parameters
        ----------
        wave : ndarray, optional
            Rest-frame wavelength grid (not used by SKIRTOR; templates
            interpolate to any target grid).

        Returns
        -------
        callable
            Interpolation function from create_skirtor_components_from_grid
            (returns SKIRTORComponents).

        Raises
        ------
        ConfigError
            If ``grid_path`` is not set: remove the torus component to run without a torus.
        FileNotFoundError
            If ``grid_path`` is set but the grid cannot be loaded. A named grid
            that fails to load is a user error, not a reason to fall back to
            zero emission: every torus parameter would become a silent no-op and
            the fit would report an AGN torus contributing exactly nothing.
        """
        from tengri.components.agn.skirtor import create_skirtor_components_from_grid

        if not self.config.grid_path:
            raise ConfigError(
                "SKIRTOR torus: no template grid. Set grid_path, or remove the torus "
                "component to run without a torus (#1738)."
            )

        try:
            return create_skirtor_components_from_grid(self.config.grid_path)
        except (FileNotFoundError, OSError, KeyError) as exc:
            raise FileNotFoundError(
                f"SKIRTOR torus grid could not be loaded from {self.config.grid_path!r} "
                f"({type(exc).__name__}: {exc}). A grid was requested via grid_path, so "
                "tengri will not silently fall back to zero AGN emission. Fix the path, "
                "or leave grid_path unset to run without a torus. Templates are available "
                "from https://sites.google.com/site/skirtorus/sed-library"
            ) from exc

    def predict(
        self,
        p: Mapping[str, jnp.ndarray],
        sed_in: jnp.ndarray,
        wave: jnp.ndarray,
        **inputs: Any,
    ) -> tuple[jnp.ndarray, Mapping[str, jnp.ndarray]]:
        """Pure JAX SKIRTOR prediction with separate components and polar dust.

        Interpolates the SKIRTOR template grid, applies polar dust extinction
        to Type 1 sightlines, and publishes all derived luminosities. Supports
        multiple disc spectrum models via the config.disk_type parameter.

        Parameters
        ----------
        p : mapping[str, ndarray]
            Parameters with prefix already stripped:

            - log_lbol: log₁₀(L_bol / L_sun)
            - tau_skirtor: optical depth at 9.7 µm
            - p_skirtor: radial density gradient
            - q_skirtor: polar density gradient
            - oa_skirtor: opening angle (degrees)
            - radius_ratio: torus outer/inner radius ratio
            - cos_inc: cosine of inclination
            - torus_frac: AGN torus covering factor (L_AGN / L_total)
            - delta: disc spectral slope modulation (-1.0 to 1.0)
            - polar_ebv: polar dust E(B-V)
            - polar_T: polar dust graybody temperature (K)
            - polar_beta: polar dust emissivity index

        sed_in : ndarray, shape (n_wave,)
            Input SED in erg/s/Hz.
        wave : ndarray, shape (n_wave,)
            Rest-frame wavelength grid in Angstrom.
        **inputs : ndarray
            Unused (AGN torus is self-contained).

        Returns
        -------
        tuple[ndarray, dict]
            (sed_out, published) where:

            - sed_out: Updated SED (sed_in + attenuated disc + torus + polar dust reemission).
            - published: dict with keys log_L_agn_disc, log_L_agn_torus,
              log_L_agn_polar_dust and their ``_los`` siblings [dex re erg/s] (see the class
              docstring), and L_2500_30deg, L_6um, L_12um [erg/s/Hz].

        Notes
        -----
        **JIT-compatible**: yes, uses static disk_type (not traced).

        **Disc selection**: config.disk_type selects the disc spectrum model:

        - 0: SKIRTOR intrinsic disc (Stalevski et al. 2012)
        - 1: Schartmann et al. (2005) torus model (CIGALE default)
        - 2: ADAF + thin disc blend (Lopez et al. 2024)

        **Polar dust model**: The X-CIGALE polar dust model (Yang et al. 2020,
        §2.2.2) applies a Type-1/Type-2 mask to the observer-frame disc attenuation.
        However, the absorbed luminosity driving the graybody FIR reemission is
        viewing-angle-independent (bi-conical geometry). This means both Type 1
        (face-on) and Type 2 (edge-on) sightlines see the FIR bump in the combined SED.
        """
        from tengri.components.agn.disc_cigale import (
            schartmann2005_disk_spectrum,
            skirtor_disk_spectrum,
        )
        from tengri.components.agn.polar_dust import (
            polar_dust_emission,
            polar_dust_extinction,
            type1_weight,
        )
        from tengri.utils.scale import representable_denominator

        # If templates are not loaded, return zero emission
        if not hasattr(self, "data") or self.data is None:
            absent = jnp.array(-jnp.inf)
            zero_dict = {
                "log_L_agn_disc": absent,
                "log_L_agn_disc_los": absent,
                "log_L_agn_disc_unemitted": absent,
                "log_L_agn_disc_unemitted_los": absent,
                "log_L_agn_torus": absent,
                "log_L_agn_torus_los": absent,
                "log_L_agn_polar_dust": absent,
                "log_L_agn_polar_dust_los": absent,
                "L_2500_30deg": jnp.array(0.0),
                "L_6um": jnp.array(0.0),
                "L_12um": jnp.array(0.0),
            }
            return sed_in, with_lsun_siblings(zero_dict)

        skirtor_fn = self.data

        # Pure float32 cannot hold the erg/s scale (the template scale ``10**log_lbol L_sun``
        # is ``inf``). Every piece below is linear in the AGN power, so it is evaluated at the
        # reference luminosity and the true magnitude restored in log space; float64 evaluates
        # at the true value and every emitted number is unchanged.
        lbol_eval, use_ref, offset = reference_evaluation(p["log_lbol"], wave)

        def _scaled(arr):
            """Restore the true magnitude of an evaluation-scale array (float32 only)."""
            return rescale(arr, offset) if use_ref else arr

        # Every piece is linear in the covering fraction, so the pieces are evaluated at a unit
        # fraction and multiplied by ``torus_frac`` once at the end. A fraction of exactly 0
        # then keeps its derivative: nothing downstream divides by a quantity that vanishes
        # with it.
        frac = p["torus_frac"]

        def _components(wave_eval, cos_inc):
            return skirtor_fn(
                wavelength=wave_eval,
                agn_log_lbol=lbol_eval,
                agn_tau_skirtor=p["tau_skirtor"],
                agn_p_skirtor=p["p_skirtor"],
                agn_q_skirtor=p["q_skirtor"],
                agn_oa_skirtor=p["oa_skirtor"],
                agn_radius_ratio=p["radius_ratio"],
                agn_cos_inc=cos_inc,
                frac_agn=1.0,
            )

        # CIGALE disc-shape selection (skirtor2016.py:324-339) -- the tabulated SKIRTOR disc is
        # re-tilted by (selected analytic disc) / (SKIRTOR analytic disc, delta=0). The ratio is
        # exactly 1 at disk_type=0, delta=0. ``disk_type`` is a STATIC structural choice;
        # ``delta`` is a differentiable free param.
        disk_type = int(self.config.disk_type)  # static
        delta = p["delta"]

        def _retilt_parts(wave_eval):
            """Re-tilt as parts that are each a power law between the disc breakpoints."""
            wave_nm = wave_eval / 10.0  # disc_cigale functions take nm
            if disk_type == 0:
                sel = (skirtor_disk_spectrum(wave_nm, delta=delta),)
            elif disk_type == 1:
                sel = (schartmann2005_disk_spectrum(wave_nm, delta=delta),)
            elif disk_type == 2:
                sel = adaf_disk_parts(wave_nm, delta=delta)
            else:
                raise ValueError(
                    f"disk_type must be 0 (SKIRTOR), 1 (Schartmann2005), or 2 "
                    f"(ADAF/Lopez24); got {disk_type!r}."
                )
            shape_ref = skirtor_disk_spectrum(wave_nm, delta=0.0)
            # Floor the denominator to stay finite where the disc is ~0.
            denom = jnp.maximum(shape_ref, representable_denominator(1e-100))
            return tuple(part / denom for part in sel)

        def _retilt(wave_eval):
            return sum(_retilt_parts(wave_eval))

        def _bolometric_tilted(raw, wave_eval, mask=1.0):
            """Closed-form integral of ``raw * retilt * mask``, part by part."""
            return sum(
                native_bolometric_nu(raw * part * mask, wave_eval, floor=0.0)
                for part in _retilt_parts(wave_eval)
            )

        def _in_support(wave_eval):
            return (skirtor_disk_spectrum(wave_eval / 10.0, delta=0.0) > 0.0).astype(
                wave_eval.dtype
            )

        # Publication nodes. The emitted disc and dust are log-log power laws between adjacent
        # template nodes (resample_template), and the re-tilt is a power law between the disc's
        # own breakpoints, so with both sets as nodes every segment is a power law and the
        # bolometric integral is closed form (native_bolometric_nu), exact. The diagnostic
        # wavelengths are nodes, so their values are node values.
        disc_breaks = _selected_disc_breaks_aa(disk_type, delta)
        wave_pub = _native_publication_wave(skirtor_fn.native_wave, disc_breaks, wave.dtype)
        support_pub = _in_support(wave_pub)
        # The polar absorbed power integrates the disc through an analytic extinction curve.
        # Its non-smooth points are segment boundaries: every template node (the emitted disc
        # changes slope there), the disc's breakpoints and edges, the SMC cubic-to-linear switch
        # and the cubic's zero crossing. Each segment is integrated by Gauss-Legendre in
        # ln(lambda), which converges to 1e-8 at a few nodes per segment.
        lam_pol, wq = _polar_quadrature(skirtor_fn.native_wave, disc_breaks, wave.dtype)

        def _disc_along(cos_inc):
            """The emitted disc and dust pieces along one sightline, at unit fraction.

            Returns the publication-grid template disc (before the re-tilt), the dust SED, and
            the factor that makes the re-tilted disc carry the template disc's power inside the
            support of the analytic disc.
            """
            comp_pub = _components(wave_pub, cos_inc)
            raw_pub = comp_pub.disk
            # The two integrals are unfloored: a disc of exactly zero power then renormalizes by
            # 0, not by a floor that float32 flushes to 0 (0/0).
            tilted_support = _bolometric_tilted(raw_pub, wave_pub, support_pub)
            disc_renorm = native_bolometric_nu(raw_pub * support_pub, wave_pub, floor=0.0) / (
                jnp.where(tilted_support > 0.0, tilted_support, 1.0)
            )
            return raw_pub, comp_pub.dust, disc_renorm

        def _powers(cos_inc):
            """Emitted disc, torus dust and unemitted disc power along ``cos_inc``.

            Evaluation scale, unit fraction. The unemitted disc is the template disc outside
            the support of the analytic disc (below 8 nm and above 1e6 nm): it escapes along
            this sightline but is not part of the emitted SED.
            """
            raw_pub, dust_pub, disc_renorm = _disc_along(cos_inc)
            return jnp.stack(
                [
                    disc_renorm * _bolometric_tilted(raw_pub, wave_pub),
                    native_bolometric_nu(dust_pub, wave_pub, floor=0.0),
                    native_bolometric_nu(raw_pub * (1.0 - support_pub), wave_pub, floor=0.0),
                ]
            )

        def _cone_absorbed(cos_inc):
            """Power the polar dust absorbs from the disc emitted along ``cos_inc``."""
            _, _, disc_renorm = _disc_along(cos_inc)
            sed_disc_pol = _components(lam_pol, cos_inc).disk * _retilt(lam_pol) * disc_renorm
            _, l_abs_pol = polar_dust_extinction(
                sed_disc_pol, lam_pol, cos_inc, p["oa_skirtor"], p["polar_ebv"], law="smc"
            )
            return jnp.sum(wq * l_abs_pol * (C_AA / lam_pol))

        def _masked_absorbed(cos_inc):
            """The absorbed power that leaves the disc along ``cos_inc`` (the Type-1 weight)."""
            return type1_weight(cos_inc, p["oa_skirtor"]) * _cone_absorbed(cos_inc)

        # Line of sight: the pieces and powers along ``cos_inc`` itself.
        raw_pub, dust_pub, disc_renorm = _disc_along(p["cos_inc"])
        sed_disc_pub = raw_pub * _retilt(wave_pub) * disc_renorm
        unit_los = _powers(p["cos_inc"])

        # Angle-integrated: the mean of the line-of-sight power over the sphere,
        # (1/2) int L(theta) sin(theta) dtheta = int_0^1 L(mu) dmu by symmetry about the
        # equator, by Gauss-Legendre on each interval between the template's own inclination
        # nodes (measured error in ``inclination_quadrature``). The polar dust takes the disc
        # light emitted into the polar cone, whose edge is the Type-1 weight of the SED: the
        # same logistic in cos i that attenuates the observed disc, so what the dust absorbs
        # from the sphere is exactly what the emitted SEDs lose. The weight is analytic
        # (poles at distance pi * 0.025 from the real axis), which the rule resolves on every
        # interval. This depends on the torus, not on the sightline.
        mu_nodes, mu_weight = inclination_quadrature(
            skirtor_fn.native_cos_inc, INCLINATION_GL_ORDER
        )
        unit_mean = jnp.tensordot(
            jnp.asarray(mu_weight, dtype=wave.dtype),
            jax.vmap(lambda mu: jnp.append(_powers(mu), _masked_absorbed(mu)))(
                jnp.asarray(mu_nodes, dtype=wave.dtype)
            ),
            axes=1,
        )
        l_abs_unit = unit_mean[3]
        l_abs = frac * l_abs_unit

        # Energy ledger. The templates carry the escaping disc (over their whole native range)
        # and the torus dust, which add up to the accretion power on the sphere (the
        # normalization of the components). The part of the escaping disc outside the support of
        # the analytic disc is not emitted: it is published as the unemitted disc. The polar
        # dust takes the power it re-emits OUT of the disc light emitted into the cone, so the
        # escaping disc published beside it is net of that power, and
        #   disc + torus + polar + unemitted = frac * 10**agn_log_lbol * L_sun
        # on the sphere. Along a sightline the disc loses what the Type-1 mask lets the polar
        # dust attenuate there, exactly the power the attenuated SED loses.
        disc_los = unit_los[0] - _masked_absorbed(p["cos_inc"])
        powers_los = frac * jnp.stack([disc_los, unit_los[1], unit_los[2]])
        powers_mean = frac * jnp.stack([unit_mean[0] - l_abs_unit, unit_mean[1], unit_mean[2]])

        # Caller-grid SED: the same pointwise functions, at unit fraction, times the fraction.
        polar_args = (p["cos_inc"], p["oa_skirtor"], p["polar_ebv"])
        polar_emit_kwargs = {"temperature": p["polar_T"], "beta": p["polar_beta"], "lambda_0": 2e6}
        comp_caller = _components(wave, p["cos_inc"])
        sed_disc = comp_caller.disk * _retilt(wave) * disc_renorm
        sed_disc_polar, _ = polar_dust_extinction(sed_disc, wave, *polar_args, law="smc")
        sed_polar_reemit = polar_dust_emission(l_abs_unit, wave, **polar_emit_kwargs)

        # Total SED: attenuated disc + torus + polar reemission
        sed_out = sed_in + _scaled(frac * (sed_disc_polar + comp_caller.dust + sed_polar_reemit))

        # Point diagnostics at 2500 A, 6 um and 12 um: node values of the publication grid.
        L_2500 = frac * jnp.interp(2500.0, wave_pub, sed_disc_pub)
        L_6um = frac * jnp.interp(6.0e4, wave_pub, sed_disc_pub + dust_pub)  # 6 um = 60000 A
        L_12um = frac * jnp.interp(1.2e5, wave_pub, sed_disc_pub + dust_pub)  # 12 um = 120000 A

        log_los = log10_magnitude(powers_los) + offset
        log_mean = log10_magnitude(powers_mean) + offset
        log_polar = log10_magnitude(l_abs) + offset
        # The polar re-emission is a graybody emitted isotropically, so the power along any
        # sightline is the whole of it: the line-of-sight key equals the angle-integrated one.
        published = {
            "log_L_agn_disc": log_mean[0],
            "log_L_agn_disc_los": log_los[0],
            "log_L_agn_disc_unemitted": log_mean[2],
            "log_L_agn_disc_unemitted_los": log_los[2],
            "log_L_agn_torus": log_mean[1],
            "log_L_agn_torus_los": log_los[1],
            "log_L_agn_polar_dust": log_polar,
            "log_L_agn_polar_dust_los": log_polar,
            "L_2500_30deg": _scaled(L_2500),
            "L_6um": _scaled(L_6um),
            "L_12um": _scaled(L_12um),
        }

        return sed_out, with_lsun_siblings(published)
