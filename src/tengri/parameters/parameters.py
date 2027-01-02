# SPDX-License-Identifier: BSD-3-Clause
"""Parameter specification for tengri models.

Parameters defines all model parameters: their names, distributions (or fixed
values), and physical bounds. A single Parameters is used for both mock
generation (sampling from priors) and inference (defining the prior).

The parameter set is dynamically determined by ``mean_sfh_type``, which
selects SFH model(s) from the registry. Non-SFH parameters (metallicity,
dust, redshift) are always present.

Usage
-----
Default (dense_basis + GP field)::

    spec = Parameters(
        sfh_db_log_total_mass=Uniform(8, 12),
        sfh_db_log_sfr_inst=Uniform(-2, 3),
        sfh_db_tx_z_0=Uniform(0.0, 1.0),
        sfh_db_tx_z_1=Uniform(0.0, 1.0),
        sfh_db_tx_z_2=Uniform(0.0, 1.0),
        sfh_field_psd_sigma=Uniform(0.01, 1.0),
        sfh_field_psd_tau_myr=Uniform(10, 500),
        met_logzsol=Gaussian(-0.3, 0.2),
        dust_tau_bc=Uniform(0, 4),
        redshift=0.1,
    )

Shorthand tsnorm equivalent::

    spec = Parameters(
        mean_sfh_type = "tsnorm",
        sfh_tsnorm_log_total_mass = Uniform(8, 12),
        sfh_tsnorm_peak_lbt_frac = Uniform(0.0725327, 0.870392),
        sfh_tsnorm_width_gyr = Uniform(0.5, 5),
        sfh_tsnorm_skew = Uniform(-1, 1),
        sfh_tsnorm_trunc = Uniform(1, 10),
        ...
    )

Shorthand DPL equivalent::

    spec = Parameters(
        mean_sfh_type = "dpl",
        sfh_dpl_alpha    = Uniform(0.5, 3.0),
        sfh_dpl_beta     = Uniform(0.3, 2.0),
        sfh_dpl_tau_gyr  = Uniform(0.5, 10.0),
        sfh_dpl_log_total_mass = Uniform(8, 12),
        ...
    )
"""

from __future__ import annotations

import copy
import logging
import math
import types
import warnings
import zlib

import jax
import jax.numpy as jnp

from tengri._cache_keys import KeyPolicy, content, derive_key, exclude
from tengri._display import _display
from tengri.components.dust.foreground import FOREGROUND_LAWS
from tengri.components.igm._models import require_igm_model
from tengri.config.exceptions import AdvisoryWarning, ConfigError, ParameterError
from tengri.config.settings import CUE_FULL_CATALOG_DEFAULT
from tengri.parameters._builders import (
    SETTINGS_KEYS,
    _build_param_registry,
    _resolve_lazy_bucket,
)
from tengri.parameters._dust_keys import (
    DUST_TYPES_WITH_BIRTH_CLOUD_SCREEN,
    OVERRIDE_STEMS,
    SCREEN_SOURCES,
    SCREENS,
    reject_own_screen_keys,
    resolve_screen_choices,
    short_to_full,
    validate_shape_requests,
)
from tengri.parameters._dust_laws import resolve_dust_screen_laws
from tengri.parameters._require_model import require_model
from tengri.parameters.priors import (
    Distribution,
    Fixed,
    resolve_shorthand,
)
from tengri.parameters.sentinels import WILDCARD_ALIAS
from tengri.utils.wave_unit import check_timescales

__all__ = ["CUE_FULL_CATALOG_DEFAULT", "SETTINGS_KEYS", "Parameters"]

#: A resolved Cloudy grid path is logged here at INFO (#2426) so which
#: isochrone a fit actually ran against appears in a fit log even when no
#: warning fired (the matching case).
logger = logging.getLogger(__name__)

#: Isochrone tags a shipped ``cloudy_grid_<tag>[_wd].h5`` may carry, matching
#: ``scripts/convert_fsps_cloudy_grid.py``'s ``--isoc`` choices. Read off
#: ``SSPData.source`` (the ``<code>_<isochrone>_<library>_<imf>`` filename
#: token convention) to prefer the grid whose ionizing physics was computed
#: for the same isochrone as the stellar templates (#2426).
_CLOUDY_ISOCHRONE_TAGS = ("mist", "prsc", "pdva", "bpss")


def _neb_isochrone_tag_from_ssp(ssp_data) -> str | None:
    """Isochrone tag (``"mist"``/``"prsc"``/``"pdva"``/``"bpss"``) an SSP names.

    Parameters
    ----------
    ssp_data : SSPData or None
        The SSP the model is being built against; ``None`` (no SSP, or an
        SSP with an empty/unrecognized ``source``) yields ``None``.

    Returns
    -------
    str or None
        One of :data:`_CLOUDY_ISOCHRONE_TAGS`, or ``None`` when
        ``ssp_data.source`` names none of them.

    Notes
    -----
    **JIT-compatible**: not applicable -- composition-time only.

    Matches whole ``_``-delimited tokens, not a substring: ``source`` is
    read verbatim from a filename stem, and a naive substring test on e.g. a
    library named ``geomist`` would wrongly claim the MIST isochrone tag.
    """
    source = getattr(ssp_data, "source", None)
    if not source:
        return None
    tokens = str(source).lower().split("_")
    for tag in _CLOUDY_ISOCHRONE_TAGS:
        if tag in tokens:
            return tag
    return None


# CUE_FULL_CATALOG_DEFAULT (#2239) is declared in tengri.config.settings (a
# leaf module: stdlib imports only) and re-exported here, so existing
# ``from tengri.parameters.parameters import CUE_FULL_CATALOG_DEFAULT`` call
# sites (e.g. parameters/groups.py) keep working unchanged. See that
# module's docstring for the full rationale, including why every other
# consumer (component.py, component_factory.py, cue.py, sed_model.py) now
# imports it from tengri.config.settings directly at module level rather
# than from here: this module sits at the end of a long import chain
# (_builders -> observation -> components -> ... -> forward ->
# component_factory -> components.nebular.component) that made a
# module-level import of this name FROM HERE a real import cycle.


def screened_fracagn_message(agn_norm: str, dust_agn_screen: str) -> str:
    """The refusal of an active fracAGN beside a screened AGN, shared by both build paths.

    Parameters
    ----------
    agn_norm : str
        The AGN normalization policy.
    dust_agn_screen : str
        The host-dust screen on the AGN (not ``'none'``).

    Returns
    -------
    str
        The ``ConfigError`` message.
    """
    return (
        f"agn_norm={agn_norm!r} with an active fracAGN (agn_ir_frac) and "
        f"dust_agn_screen={dust_agn_screen!r}: fracAGN sets agn_torus_frac from the power the "
        "dust absorbs from the host, but a screened AGN is evaluated before the dust (the "
        "screen attenuates the AGN inside the dust step), so that power does not exist yet "
        "when the AGN runs. Choose one of: drop the screen "
        "(dust_attenuation={'agn_screen': 'none'}), or drop the coupling "
        "(agn={'agn_ir_frac': Fixed(0.0)}) and state the covering factor with "
        "agn_torus_frac."
    )


def _stable_param_seed(name: str) -> int:
    """Deterministic 32-bit seed for a parameter name's sampling substream.

    Uses ``zlib.crc32`` rather than the built-in ``hash``: ``hash`` is salted
    per process (``PYTHONHASHSEED``) and would make ``Parameters.sample``
    irreproducible across runs. crc32 of the UTF-8 bytes is stable everywhere
    and fits the int32 domain ``jax.random.fold_in`` expects.
    """
    return int(zlib.crc32(name.encode("utf-8")) & 0x7FFFFFFF)


# ── Parameters class ───────────────────────────────────────────────────


_CUE_YOUNG_GAP_WARNED: bool = False

#: The pairings of Cue's ``lyc_max_age_yr`` with the dust ``lyc_reprocessed_by`` that close
#: the Lyman-continuum energy budget, quoted by both errors of ``_check_cue_lyc_coupling``.
_CUE_LYC_SUPPORTED: str = (
    "Supported pairings with a birth-cloud dust type (two_component, age_binned): "
    "lyc_max_age_yr='all' with lyc_reprocessed_by='all' (the default); "
    "lyc_max_age_yr <= t_birth_yr ({t:g}) with 'young'; "
    "t_birth_yr < lyc_max_age_yr <= 1e8 with 'young' (warns about the 10-100 Myr gap). "
    "A finite lyc_max_age_yr above 1e8 has no supported pairing: 'young' leaves the LyC of "
    "the ages between t_birth_yr and the cutoff in the SED while Cue re-emits it (energy "
    "created), and 'all' removes the LyC of the ages beyond the cutoff without re-emitting "
    "it (energy lost)."
)


def _torus_default(name, registry_default, torus, disc):
    """The registry distribution of ``name``, narrowed to the selected torus's own range.

    ``agn_oa_deg`` is one public name with a per-torus library range and default (the table
    in ``parameters/opening_angle.py``); every other name is returned unchanged.
    """
    from tengri.parameters.opening_angle import PUBLIC_OPENING_ANGLE, opening_prior

    if name != PUBLIC_OPENING_ANGLE or not isinstance(torus, str):
        return registry_default
    return opening_prior(torus, registry_default, disc)


class Parameters:
    """Parameter specification defining all model parameters and their priors.

    A Parameters object defines the complete parameter set for a SEDModel,
    including both the mean SFH model(s) and all optional components (dust,
    nebular emission, AGN, etc.). Parameters can be sampled (for mock data
    generation) or used as priors for inference.

    Parameters are specified as keyword arguments, each of which can be:

    - **Scalar** (int/float) → ``Fixed(value)``: parameter is constant
    - **Tuple** (lo, hi) → ``Uniform(lo, hi)``: shorthand for uniform prior
    - **Distribution object**: ``Uniform``, ``Gaussian``, ``LogUniform``,
      ``LogNormal``, ``StudentT``, or ``Fixed``

    A Parameters object also stores model configuration settings
    (mean_sfh_type, dust_law, nebular mode, etc.) that control which
    components are enabled. These are not fittable parameters.

    Parameters
    ----------
    **kwargs : keyword arguments
        Model parameters (distribution objects or shorthands) and settings
        (see "Settings" section below).

    Attributes
    ----------
    mean_sfh_type : list[str]
        Active SFH model(s). Read-only.
    n_grid : int
        Grid size for stochastic SFH. Read-only.
    stochastic : bool
        True if mean_sfh_type includes 'field'. Read-only.
    all_params : list[str]
        All valid parameter names (free + fixed).
    free_params : list[str]
        Non-fixed parameter names (to be inferred).
    fixed_params : list[str]
        Fixed parameter names (constants).
    n_free : int
        Number of free parameters.
    nebular_mode : str
        Nebular emission backend: 'off', 'ssp', 'cue', 'cloudy', 'cb19', 'gutkin16',
        'mappings' or 'mappings_agn'.
    dust_model : str
        Dust model: 'two_component' or 'single_component'.
    dust_emission : str or None
        Dust emission template: 'modified_blackbody', 'casey2012', 'dale2014', etc.
    agn_model : str or None
        AGN SED model, e.g. 'kubota_done', 'skirtor', 'qsogen'.
    apply_igm : bool
        If True, apply IGM absorption (Inoue+2014).
    radio : bool
        If True, include radio synchrotron + AGN jet emission.
    xray : bool
        If True, include X-ray (XRB + AGN) emission.

    Raises
    ------
    ValueError
        If parameter names are invalid for the selected mean_sfh_type.
    ValueError
        If nebular/dust/AGN settings are mutually incompatible.

    Notes
    -----
    **Not JAX-traced**: Parameters is the central user-facing object for
    configuring model parameters and their priors. Parameters objects cannot be
    created or modified inside a JAX gradient tape (jax.grad, jax.vmap, jax.jit).
    Create all Parameters objects at the Python level before tracing. Once created,
    a Parameters object is immutable; use the `with_params()` method to create
    modified copies.

    **Parameter auto-detection**: If mean_sfh_type is not explicit, it is
    inferred from the parameter name prefixes (e.g., 'sfh_dpl_alpha' implies
    'dpl' is active). The inferred type is normalized to a sorted list.

    **Mirror parameters**: A parameter can be tied to another by passing the
    target name as a string instead of a distribution. Example:
    ``neb_logZ_gas="met_logzsol"`` ties gas metallicity to stellar.

    Settings (model configuration, not fittable parameters)
    ========================================================
    mean_sfh_type : str or list[str]
        SFH model(s). Composable: ``["dpl", "field"]``.
        Options: ``dpl``, ``tsnorm``, ``snorm``, ``norm``, ``lnorm``, ``const``,
        ``exp``, ``dexp``, ``burst``, ``field``.
        Required, unless the name of an ``sfh_*`` parameter of one of these models
        is given. Full menu: :func:`tengri.list_sfh_models`.
    n_grid : int
        Grid size for stochastic SFH (latent dimensions).
        Default: 256.
    stochastic : bool
        **DEPRECATED**. Use mean_sfh_type with/without 'field' instead.

    **Dust Attenuation Settings**

    dust_law_bc : str
        Attenuation curve for birth cloud.  Default: ``"power_law"``.
        Options: ``power_law``, ``calzetti``, ``kriek_conroy``, ``smc``,
        ``cardelli``, ``salim``, ``li08``.
    dust_law_diff : str
        Attenuation curve for diffuse ISM.  Default: same as ``dust_law_bc``.
        Can be different for per-component control.
    dust_law_neb : str or None
        Attenuation curve for the nebular birth cloud.  Default ``None``:
        inherit ``dust_law_bc`` so the nebular continuum is reddened exactly
        like the youngest stars (bagpipes/FSPS/CIGALE).  Set it to give
        HII-region emission its own birth-cloud curve while still sharing the
        diffuse ISM screen (``dust_law_diff``) with the stars.
    dust_nebular_screen : str
        Which screen attenuates the nebular continuum, the line catalog, and
        the fast-nebular fallback grid.  One of ``"birth_cloud"``
        (default), ``"diffuse"``, ``"none"``/``"off"``.
    dust_shock_screen : str
        Which screen attenuates the MAPPINGS V shock SED.  One of
        ``"birth_cloud"``, ``"diffuse"`` (default), ``"none"``/``"off"``.
    dust_agn_screen : str
        Which screen attenuates AGN light.  One of ``"birth_cloud"``,
        ``"diffuse"``, ``"none"``/``"off"`` (default): the AGN component
        runs after dust, unattenuated, and carries its own polar-dust
        screen (CIGALE convention).  When screened, the AGN component runs
        before dust instead, and the absorbed AGN power joins the dust
        energy balance.  Refused together with ``agn_norm="cigale_joint"``
        (the default AGN cross-block normalization), which already reads
        the dust energy balance -- see :meth:`Parameters.__init__`.

    **Dust Emission Settings**

    dust_emission : str or None
        IR emission model.  Default: ``None`` (disabled).
        Options: ``"modified_blackbody"``, ``"casey2012"``, ``"dale2014"``,
        ``"draine_li2007"``, ``"draine_li2014"``,
        ``"astrodust"``, ``"bosa"``, ``"themis"``, ``"draine2021_pah"``.

    dl07_grid_path : str
        Path to DL07 HDF5 template grid (for ``"draine_li2007"``).

    **Nebular Emission Settings**

    nebular_ssp : bool
        Use SSP files with pre-included nebular emission (wNE files).
        No free nebular parameters.  Default: ``False``.
    nebular : bool
        Enable CLOUDY grid nebular emission.  Requires ``cloudy_grid_path``.
        Default: ``False``.
    nebular_cue : bool
        Enable Cue neural emulator.  Default weights loaded automatically.
        Default: ``False``.
    cloudy_grid_path : str
        Path to CLOUDY HDF5 grid.  Required when ``nebular=True``.
    cue_weights_path : str
        Override default Cue weights path.
    neb_ionization : str
        Ionization source for Cue: ``"ssp"`` (default), ``"agn"`` (future),
        ``"ssp+agn"`` (future).

    **AGN Settings**

    agn_model : str or None
        AGN SED model.  Default: ``None`` (disabled).
        Options: ``"composable"`` (modular blocks), or deprecated monolithic names
        like ``"kubota_done_full"`` (physical disc), ``"qsogen"`` (empirical quasar),
        ``"skirtor"`` (clumpy torus templates).

    **Multi-wavelength Settings**

    radio : bool
        Enable radio synchrotron + AGN jet emission.  Default: ``False``.
    xray : bool
        Enable X-ray (XRB + AGN corona) emission.  Default: ``False``.

    **IGM Settings**

    apply_igm : bool
        Apply IGM absorption; needs ``igm_model``.  Default: ``False``.

    **Metallicity Settings**

    evolving_metallicity : bool
        Replace ``met_logzsol`` with ``met_logzsol_0`` (old stars) and
        ``met_logzsol_final`` (young stars) for a linear-in-log Z(t) ramp.
        Default: ``False``.
    met_interp : str
        Metallicity interpolation method.  Default: ``"smooth"``.

        - ``"smooth"``: Triweight kernel (same as DSPS, Hearin+2023).
          8.5x smoother gradients. Recommended.
        - ``"linear"``: 2-point linear in log(Z) (same as FSPS/Prospector).

    lgmet_scatter : float
        Triweight kernel bandwidth in dex for ``met_interp="smooth"``.
        Default: 0.1 (DSPS default). Physically: intrinsic Z scatter.

    Fittable Parameters (always available)
    ---------------------------------------
    ========================== ================= =======================================
    Parameter                  Default           Description
    ========================== ================= =======================================
    met_logzsol                Uniform(-2, 0.2)  Stellar metallicity log10(Z/Zsun)
    met_alpha_fe               Fixed(0.0)        [alpha/Fe] enhancement (dex)
    dust_tau_bc                Uniform(0, 4)     Birth cloud V-band optical depth
    dust_tau_diff              Uniform(0, 3)     Diffuse ISM V-band optical depth
    dust_slope                 Fixed(-0.7)       Power-law index (for power_law curve)
    dust_f_obscuration         Fixed(0.0)        Unobscured fraction (Lower+2022)
    dust_bump_strength         Fixed(0.0)        UV 2175A bump (Kriek&Conroy/Salim)
    dust_delta                 Fixed(0.0)        Attenuation slope modification
    dust_Rv                    Fixed(3.1)        R_V (Cardelli curve)
    redshift                   Fixed(0.1)        Source redshift
    noise_frac_cal             Fixed(0.0)        Fractional calibration noise floor
    noise_dof                  Fixed(0.0)        Student-t degrees of freedom
    ========================== ================= =======================================

    Conditional Parameters (added when modules enabled)
    ----------------------------------------------------
    **Nebular** (``nebular=True``):

    ========================== ================= =======================================
    neb_logU                   Fixed(-3.0)       Ionization parameter log10(U)
    neb_logZ_gas               Fixed(-0.3)       Gas metallicity (None = tie to stellar)
    neb_fesc                   Fixed(0.0)        Ionizing photon escape fraction
    neb_fesc_lya               Fixed(1.0)        Ly-alpha escape fraction
    ========================== ================= =======================================

    **Dust emission** (``dust_emission != None``):

    ========================== ================= =======================================
    dust_T                     Fixed(35)         Dust temperature (K) for graybody
    dust_beta_ir               Fixed(1.6)        Emissivity index
    dust_alpha_mir             Fixed(2.0)        MIR slope (Casey 2012)
    dust_alpha_dale            Fixed(2.0)        Dale+2014 alpha
    dust_umin                  Fixed(1.0)        DL07/DL14 minimum radiation field
    dust_gamma_dl              Fixed(0.01)       DL07/DL14 PDR fraction
    dust_qpah                  Fixed(2.5)        DL07/DL14 PAH mass fraction (%)
    dust_alpha_dl14            Fixed(2.0)        DL14 radiation field slope (1-3)
    dust_eta_balance           Fixed(1.0)        Energy balance deviation factor
    ========================== ================= =======================================

    **AGN** (``agn_model != None``):

    ========================== ================= =======================================
    agn_lum_ratio              Fixed(1.0)        L_AGN / L_stellar_bol (1.0 = full AGN)
    agn_log_lbol               Fixed(10.0)       AGN log L_bol [log10(L_sun)] (parametric)
    agn_alpha                  Fixed(-1.0)       Disc power-law slope
    agn_T_torus                Fixed(1000)       Torus temperature (K)
    agn_tau_torus              Fixed(5.0)        Torus optical depth at 9.7 um
    agn_torus_frac             Fixed(0.5)        Torus covering fraction
    agn_log_mbh                Fixed(7.0)        Black hole mass log10(M/Msun)
    agn_log_ledd               Fixed(-1.0)       Eddington ratio log10(L/L_Edd)
    agn_tau_skirtor            Fixed(7.0)        SKIRTOR 9.7 um optical depth
    agn_p_skirtor              Fixed(1.0)        SKIRTOR radial density gradient
    agn_q_skirtor              Fixed(1.0)        SKIRTOR polar density gradient
    agn_oa_deg                 Uniform(0, 90)    Torus half-opening angle [deg] (per-torus default)
    agn_inc_deg                Fixed(30.0)       Viewing angle [deg] (0=face-on, 90=edge-on)
    ========================== ================= =======================================

    **Radio** (``radio=True`` with ``radio_sfr_mode`` and ``radio_agn_model``):

    ========================== ================= =======================================
    radio_q_ir                 Fixed(2.64)       FIR-radio correlation (Bell 2003)
    radio_alpha_sf             Fixed(0.8)        SF synchrotron spectral index
    radio_loudness             Fixed(0.0)        AGN radio-loudness log10(L_5GHz/L_B)
    radio_alpha_agn            Fixed(0.7)        AGN radio spectral index
    ========================== ================= =======================================

    **X-ray** (``xray=True`` with ``xray_model``):

    ========================== ================= =======================================
    xray_gamma_agn             Fixed(1.8)        AGN X-ray photon index
    xray_delta_alpha_ox        Fixed(0.0)        Offset to L_2500-derived alpha_ox [dex]
    ========================== ================= =======================================

    **Evolving metallicity** (``evolving_metallicity=True``):

    ========================== ================= =======================================
    met_logzsol_0              Uniform(-2, 0.2)  Initial metallicity (oldest stars)
    met_logzsol_final          Uniform(-2, 0.2)  Final metallicity (present-day)
    ========================== ================= =======================================

    Examples
    --------
    Minimal parametric model::

        spec = Parameters(
            mean_sfh_type="dpl",
            sfh_dpl_alpha=Uniform(0.5, 3.0),
            sfh_dpl_beta=Uniform(0.5, 3.0),
            sfh_dpl_tau_gyr=Uniform(0.5, 13.0),
            sfh_dpl_log_total_mass=Uniform(8.0, 12.5),
            met_logzsol=Uniform(-2.0, 0.5),
            dust_tau_bc=Uniform(0.0, 2.0),
            dust_tau_diff=Uniform(0.0, 2.0),
            redshift=Fixed(0.1),
        )

    Full model with all physics::

        spec = Parameters(
            mean_sfh_type=["dpl", "field"],
            n_grid=256,
            # Dust attenuation
            dust_law_bc="kriek_conroy",
            dust_f_obscuration=Uniform(0.0, 0.5),
            dust_bump_strength=Uniform(0.0, 5.0),
            # Dust emission (DL07 tabulated templates)
            dust_emission="draine_li2007",
            dl07_grid_path="data/dl07_templates.h5",
            dust_umin=Uniform(0.1, 25.0),
            # Nebular (Cue neural emulator)
            nebular_cue=True,
            cue_ionizing_combine="per_age",
            neb_logU=Uniform(-4.0, -1.0),
            neb_fesc_lya=Uniform(0.0, 1.0),
            # AGN (qsogen empirical quasar)
            agn_model="composable",
            agn_disc_block="qsogen",
            agn_nlr_block="none",
            agn_blr_block="qsogen",
            agn_feii_block="qsogen_balmer",
            agn_torus_block="qsogen",
            agn_attenuation_block="qsogen_smc",
            agn_norm="independent",
            agn_log_lbol=Uniform(6.42, 12.42),
            # IGM
            apply_igm=True,
            igm_model="asada25",
            # Radio + X-ray
            radio=True,
            radio_sfr_mode="bell2003",
            radio_agn_model="powerlaw",
            xray=True,
            xray_model="yang20",
            # Evolving metallicity
            evolving_metallicity=True,
            met_logzsol_0=Uniform(-2.0, 0.2),
            met_logzsol_final=Uniform(-2.0, 0.2),
            met_alpha_fe=Uniform(-0.2, 0.6),
        )
    """

    # ── Construction ──────────────────────────────────────────────────

    def __init__(self, **kwargs):
        # ── Settings ──────────────────────────────────────────────
        # Capture lgmet_scatter early (before _build_param_registry) for the
        # registration seam fix (#2255). The kwarg must be handled here because
        # it's not a valid parameter name, so it won't make it into the parameter
        # registry and would otherwise be lost. Store as an instance variable
        # for access in _init_metallicity_config.
        self._lgmet_scatter_for_fix = kwargs.pop("lgmet_scatter", None)
        _met_logzsol_scatter_kwarg = "met_logzsol_scatter" in kwargs
        if self._lgmet_scatter_for_fix is not None and _met_logzsol_scatter_kwarg:
            raise ValueError(
                "Cannot specify both 'lgmet_scatter' and 'met_logzsol_scatter' in "
                "the same Parameters() call. Use one or the other: "
                "'lgmet_scatter' (the flat-form kwarg for the metallicity scatter "
                "width, legacy) or 'met_logzsol_scatter' (the grammar-form name). "
                "They are the same parameter; passing both is silent shadowing, which "
                "is not allowed."
            )
        if "z_interp" in kwargs:
            raise ValueError(
                "The z_interp option has been removed: it had no effect. The free-z "
                "z-table read is always the local PCHIP (monotone cubic Hermite) read; "
                "drop the z_interp argument."
            )

        raw_sfh_type = kwargs.pop("mean_sfh_type", None)
        explicit_stochastic = kwargs.pop("stochastic", None)
        n_grid = int(kwargs.pop("n_grid", 256))
        # Non-parametric SFH bin edges (``prospector_beta`` and other
        # ``_NONPARAM_NAMES`` entries). Stored as a structural setting
        # so ``_build_legacy`` can forward to ``resolve_sfh(...,
        # bin_edges_gyr=...)``. Default ``None`` falls back to the
        # registry's own canonical edges. See #337.
        self.bin_edges_gyr = kwargs.pop("bin_edges_gyr", None)
        # SFH→SSP age-weight kernel ("cic" / "dsps"), or None to auto-select.
        # A structural setting, not a free parameter; forwarded to
        # ``build_components(age_kernel=...)``. See #964.
        self.age_kernel = kwargs.pop("age_kernel", None)
        # Metallicity-history bin edges [log Gyr], or None to use the model default.
        # A structural setting, not a free parameter; forwarded to
        # ``build_components(met_bin_edges_log_yr=...)``. See #2433.
        self.met_bin_edges_log_yr = kwargs.pop("met_bin_edges_log_yr", None)
        # GP-field parameterization: which coordinates the field latent is
        # sampled in. 1.0 = the shipped non-centered map; a < 1 moves amplitude
        # dependence out of it. A structural setting, not a free parameter, and
        # it must travel with the matching latent prior. See #1355.
        self.field_centering = float(kwargs.pop("field_centering", 1.0))
        # MW foreground extinction screen: applied at the
        # observed-frame SED boundary, independent of host-galaxy dust
        # (#297). ``foreground_ebmv_mw=0.0`` is the no-op default.
        self.foreground_ebmv_mw = float(kwargs.pop("foreground_ebmv_mw", 0.0))
        self.foreground_law = kwargs.pop("foreground_law", None)
        if self.foreground_ebmv_mw != 0.0:
            require_model(
                self.foreground_law,
                "foreground extinction",
                "foreground_law=...",
                sorted(FOREGROUND_LAWS),
                "tengri.list_foreground_laws()",
            )
        self.foreground_rv = float(kwargs.pop("foreground_rv", 3.1))
        # Pop apply_igm if it's in kwargs (derived from igm dict in parse_groups)
        # In the new API, IGM activation is derived from the igm group.
        self.apply_igm = kwargs.pop("apply_igm", False)
        # IGM transmission model: 'asada25', 'inoue', 'madau', or 'meiksin06'; None when off.
        # Stored as a structural setting so the grammar-layer choice
        # propagates through to :meth:`SEDModel._init_igm` (#344, #440).
        self.igm_model = kwargs.pop("igm_model", None)
        if self.apply_igm:
            require_igm_model(self.igm_model, "igm_model=")

        # Pop private grammar flags before any user-facing bookkeeping
        grammar_validated = bool(kwargs.pop("_grammar_validated", False))
        # Timing names the build dropped: each ``*_frac`` / ``*_gyr`` pair keeps
        # exactly one name in the spec (#2748); see parameters/timing.py.
        timing_excluded = frozenset(kwargs.pop("_timing_excluded", ()))
        # ``_timing_keep_all`` is the structural spec ``parse_groups`` validates
        # keys against: both names of a pair must stay declared there.
        timing_keep_all = bool(kwargs.pop("_timing_keep_all", False))
        defer_resource_paths = bool(kwargs.pop("_defer_resource_paths", False))
        # Names a grammar ``all_params: FREE`` wildcard freed (empty on the flat path).
        self._wildcard_freed: frozenset[str] = frozenset(kwargs.pop("_wildcard_freed", ()))

        # ── Nebular emission ──────────────────────────────────────
        self._init_nebular_config(kwargs, defer_resource_paths=defer_resource_paths)

        # ── Dust ──────────────────────────────────────────────────
        self._init_dust_config(kwargs, validate_flat=not grammar_validated)

        # ── Component flags ───────────────────────────────────────
        self.igm_patchy = kwargs.pop("igm_patchy", False)
        self.igm_cgm_logistic = kwargs.pop("igm_cgm_logistic", False)
        if self.igm_cgm_logistic and self.igm_model != "asada25":
            raise ParameterError(
                "igm_cgm_logistic replaces the column density of igm_model='asada25'; "
                f"igm_model={self.igm_model!r} has no CGM damping wing"
            )
        self.dla = kwargs.pop("dla", False)
        # A deprecated preset name is its composable recipe from here on. The recipe replaces the
        # "none" the grammar puts in kwargs for each block; any other selector that differs from
        # it is the caller's own, and is refused rather than dropped. The grammar's structural
        # pass builds the same spec a second time, so only the final one warns.
        from tengri.components.agn.unified import preset_recipe, warn_preset_deprecated

        preset = preset_recipe(kwargs.get("agn_model"))
        if preset is not None:
            clashes = {
                key: kwargs[key]
                for key in (*preset, "agn_lines_block")
                if key != "agn_model" and kwargs.get(key) not in (None, "none", preset.get(key))
            }
            if clashes:
                raise ParameterError(
                    f"agn_model={kwargs['agn_model']!r} is a fixed recipe and cannot be combined "
                    f"with {clashes}. Write the recipe out and change the selector there; "
                    f"{kwargs['agn_model']!r} stands for {preset}."
                )
            if not defer_resource_paths:
                warn_preset_deprecated(kwargs["agn_model"])
            kwargs = {**kwargs, **preset}
        self.agn_model = kwargs.pop("agn_model", None)
        # AGN block-recipe selectors (consumed when agn_model="composable").
        # Validation of the (category, name) pair is deferred to
        # validate_block_recipe in the runner; we only extract the strings
        # here and let typo-detection happen at composition time so the
        # error message points at the right registry.
        self.agn_disc_block = kwargs.pop("agn_disc_block", "none")
        if "agn_lines_block" in kwargs:
            raise ValueError(
                "'agn_lines_block' is removed: write 'agn_nlr_block' and 'agn_blr_block'."
            )
        agn_nlr_block_explicit = kwargs.pop("agn_nlr_block", None)
        agn_blr_block_explicit = kwargs.pop("agn_blr_block", None)
        self.agn_nlr_block = agn_nlr_block_explicit or "none"
        self.agn_blr_block = agn_blr_block_explicit or "none"
        self.agn_feii_block = kwargs.pop("agn_feii_block", "none")
        self.agn_torus_block = kwargs.pop("agn_torus_block", "none")
        self.agn_attenuation_block = kwargs.pop("agn_attenuation_block", "none")
        # Cross-block normalization policy (#556): static selector, not a
        # fittable param. "cigale_joint" (default) ties disc/torus/polar to
        # the single agn_power reference; "independent" keeps legacy scaling.
        self.agn_norm = kwargs.pop("agn_norm", "cigale_joint")
        # Polar-dust extinction curve: static string like agn_norm, validated here
        # so a flat-kwarg caller gets the same refusal as the grammar.
        self.agn_polar_law = kwargs.pop("agn_polar_law", "smc")
        # CIGALE lambda_fracAGN window for agn_ir_frac (#2662): (lambda_min_um, lambda_max_um),
        # a build-time config value; (0, 0) is the total-dust case.
        self.agn_ir_frac_window = tuple(kwargs.pop("agn_ir_frac_window", (0.0, 0.0)))
        # Set by the grammar when nobody gave agn_oa_deg and the disc's own default differs
        # from the torus's (see the property of this name).
        disc_oa_at_default = bool(kwargs.pop("agn_disc_oa_at_default", False))
        from tengri.components.agn.polar_dust import POLAR_LAWS

        if self.agn_polar_law not in POLAR_LAWS:
            raise ValueError(
                f"Unknown agn_polar_law={self.agn_polar_law!r}. "
                f"Valid polar-dust extinction laws: {list(POLAR_LAWS)}."
            )

        # Validate agn_norm x agn_screen cycle rule (PR-D2): screened AGN
        # is incompatible with agn_norm="cigale_joint" because both read the
        # dust budget. Check this after both are set.
        if (
            self.agn_model not in (None, "none")
            and self.agn_norm == "cigale_joint"
            and self.dust_agn_screen != "none"
        ):
            raise ParameterError(
                f"dust_agn_screen={self.dust_agn_screen!r} is incompatible with "
                f"agn_norm='cigale_joint'. Both read the dust budget (L_ir, L_absorbed) "
                f"and cannot be used together. Choose one of:\n"
                f"  - agn_norm='independent' (each block on its own scale)\n"
                f"  - agn_norm='conserving' (energy-conserving joint scaling)\n"
                f"  - dust_agn_screen='none' (unscreened AGN)\n"
                f"A screened AGN cannot carry fracAGN (agn_ir_frac) under any policy: "
                f"the coupling reads the absorbed power the screen is part of, so drop "
                f"the screen or set agn_ir_frac=Fixed(0.0)."
            )
        # Block-recipe validation (typo hard-error + suspicious-combo warnings)
        # is deferred until after the parameter distributions are built, so the
        # concrete agn_polar_ebv can be passed to Rule 7 (#890). Block selectors
        # do not feed the parameter registry, so deferring does not change which
        # error a malformed recipe raises first.
        # Composable AGN precompute axes. ``dict[param_name → ndarray]``;
        # SEDModel consumes this to build a triweight lookup at construction
        # time. Defaults to None → precompute disabled, runtime path used.
        self.agn_axis_grids = kwargs.pop("agn_axis_grids", None)
        if self.agn_axis_grids is not None:
            if self.agn_model != "composable":
                raise ValueError(
                    f"agn_axis_grids requires agn_model='composable'; got {self.agn_model!r}."
                )
            if not isinstance(self.agn_axis_grids, dict):
                raise TypeError(
                    "agn_axis_grids must be a dict[param_name → ndarray]; "
                    f"got {type(self.agn_axis_grids).__name__}."
                )
            if not self.agn_axis_grids:
                raise ValueError(
                    "agn_axis_grids must contain at least one axis when set; "
                    "use agn_axis_grids=None (default) to disable precompute."
                )
        self.radio = kwargs.pop("radio", False)
        from tengri.components.radio.component import AGN_RADIO_MODELS, SF_RADIO_MODELS
        from tengri.parameters.groups import _VALID_SHOCK_TYPES, _valid_xray_types

        # Off reads as 'none'; on, both radio models are named by the user.
        off = None if self.radio else "none"
        self.radio_sfr_mode = require_model(
            kwargs.pop("radio_sfr_mode", off),
            "radio sf",
            "radio_sfr_mode=...",
            sorted(SF_RADIO_MODELS),
            "tengri.list_radio_blocks()",
        )
        self.radio_agn_model = require_model(
            kwargs.pop("radio_agn_model", off),
            "radio agn",
            "radio_agn_model=...",
            sorted(AGN_RADIO_MODELS),
            "tengri.list_radio_blocks()",
        )
        self.radio_include_freefree = kwargs.pop("radio_include_freefree", None)
        self.radio_ir_window = kwargs.pop("radio_ir_window", None)
        self.radio_sf_nu_ref = kwargs.pop("radio_sf_nu_ref", None)
        self.radio_agn_loudness_ref = kwargs.pop("radio_agn_loudness_ref", "4400")
        self.xray = kwargs.pop("xray", False)
        self.xray_model = require_model(
            kwargs.pop("xray_model", None if self.xray else "none"),
            "X-ray",
            "xray_model=...",
            sorted(_valid_xray_types()),
            "tengri.list_xray_models()",
        )
        # yang20 alpha_ox declaration: "delta" (offset) or "absolute" (#2661). Static
        # structural setting, not a traced parameter.
        self.xray_alpha_ox_mode = kwargs.pop("xray_alpha_ox_mode", "delta")
        self.shock = kwargs.pop("shock", False)
        # Composable MAPPINGS V shock config (#851). ``shock_norm`` selects the
        # relative (``"frac"``) vs absolute (``"lhalpha"``) Halpha
        # normalization; ``shock_model`` / ``shock_abundance`` /
        # ``shock_component`` are the categorical MAPPINGS knobs. These are static
        # structural settings (like ``radio_sfr_mode`` / ``xray_model``), not traced
        # free params.
        self.shock_norm = kwargs.pop("shock_norm", "frac")
        self.shock_model = require_model(
            kwargs.pop("shock_model", None if self.shock else "none"),
            "shock",
            "shock_model=...",
            sorted(_VALID_SHOCK_TYPES),
            "tengri.list_shock_models()",
        )
        self.shock_abundance = kwargs.pop("shock_abundance", "solar")
        self.shock_component = kwargs.pop("shock_component", "combined")

        # AGB circumstellar dust-shell weighting (#2534). A tunable lever on
        # the Villaume, Conroy & Johnson (2015) shell reprocessing FSPS bakes
        # into MIST SSP grids at its own default weight (agb_dust=1.0). A
        # static structural on/off flag (like ``shock`` above), not a traced
        # free param; the one free param it gates in is ``agb_dust_weight``.
        self.agb_dust = kwargs.pop("agb_dust", False)
        self.agb_dust_model = kwargs.pop("agb_dust_model", "fsps_shell")

        # Molecular (H2) component
        self.molecular_h2 = kwargs.pop("molecular_h2", False)
        self.h2_t_low = kwargs.pop("h2_t_low", 100.0)
        self.h2_t_eq = kwargs.pop("h2_t_eq", 1000.0)
        self.h2_t_high = kwargs.pop("h2_t_high", 2000.0)
        self.h2_geometry = kwargs.pop("h2_geometry", "screen")
        self.h2_rates = kwargs.pop("h2_rates", "wan2018")

        # ── Metallicity ───────────────────────────────────────────
        self._init_metallicity_config(kwargs)

        # ── Emission lines ────────────────────────────────────────
        self.eline_mode = kwargs.pop("eline_mode", "off")
        from tengri.observation.constants import ELINE_MODES

        if self.eline_mode not in ELINE_MODES:
            raise ValueError(f"eline_mode must be one of {ELINE_MODES}, got {self.eline_mode!r}")
        if kwargs.pop("eline_broad", False):
            from tengri.observation.constants import ELINE_BROAD_RETIRED

            raise ValueError(ELINE_BROAD_RETIRED)
        self.eline_groups = tuple(kwargs.pop("eline_groups", ()))

        resolved_kwargs = {}
        detected_models = set()
        for name, val in kwargs.items():
            resolved_kwargs[name] = val
            # Auto-detect model from param name prefixes
            if name.startswith("sfh_dpl_"):
                detected_models.add("dpl")
            elif name.startswith("sfh_tsnorm_"):
                detected_models.add("tsnorm")
            elif name.startswith("sfh_snorm_"):
                detected_models.add("snorm")
            elif name.startswith("sfh_norm_"):
                detected_models.add("norm")
            elif name.startswith("sfh_lnorm_"):
                detected_models.add("lnorm")
            elif name.startswith("sfh_const_"):
                detected_models.add("const")
            elif name.startswith("sfh_exp_"):
                detected_models.add("exp")
            elif name.startswith("sfh_dexp_"):
                detected_models.add("dexp")
            elif name.startswith("sfh_burst_"):
                detected_models.add("burst")
            elif name.startswith("sfh_field_"):
                detected_models.add("field")

        # --- Resolve mean_sfh_type ---
        # Auto-detect model from parameter name prefixes if no explicit type given
        if raw_sfh_type is None and detected_models:
            raw_sfh_type = sorted(detected_models)

        mean_sfh_type = self._resolve_sfh_type(raw_sfh_type, explicit_stochastic, detected_models)

        # Normalize to list
        if isinstance(mean_sfh_type, str):
            mean_sfh_type = [mean_sfh_type]

        self._mean_sfh_type = mean_sfh_type
        self._n_grid = n_grid

        # --- Build dynamic parameter registry ---
        self._param_registry, self._defaults = _build_param_registry(
            mean_sfh_type,
            nebular=self.nebular_mode,
            dust_model=self.dust_model,
            dust_screens=self.dust_screens,
            dust_nebular_screen=self.dust_nebular_screen,
            dust_law_neb=self.dust_law_neb,
            dust_parameterization=self.dust_parameterization,
            dust_emission=self.dust_emission,
            molecular_h2=self.molecular_h2,
            agn_model=self.agn_model,
            radio=self.radio,
            xray=self.xray,
            shock=self.shock,
            agb_dust=self.agb_dust,
            igm_patchy=self.igm_patchy,
            igm_cgm_logistic=self.igm_cgm_logistic,
            dla=self.dla,
            met_mode=self.met_mode,
            alpha_fe_evolving=self.alpha_fe_evolving,
            eline_mode=self.eline_mode,
            eline_groups=self.eline_groups,
        )

        # ── met_logzsol_scatter registration seam (#2255) ──
        # On the flat-form path, met_logzsol_scatter is auto-registered as Fixed
        # from _build_param_registry. If the user passed lgmet_scatter and didn't
        # also pass the grammar-form met_logzsol_scatter, update the registered
        # default to use that kwarg value instead of the registry's hardcoded
        # Fixed(0.1). This makes the flat-form lgmet_scatter kwarg LIVE in the
        # stellar component's predictions (no longer silently ignored).
        if self._lgmet_scatter_for_fix is not None and not _met_logzsol_scatter_kwarg:
            self._defaults["met_logzsol_scatter"] = Fixed(float(self._lgmet_scatter_for_fix))

        # --- Cue optional params (ionspec / gas extras) ---
        _cue_ionspec = _resolve_lazy_bucket("_CUE_IONSPEC_PARAMS")
        _cue_gas_extra = _resolve_lazy_bucket("_CUE_GAS_EXTRA_PARAMS")
        _ALL_CUE_OPTIONAL = {**_cue_ionspec, **_cue_gas_extra}
        if self.nebular_mode == "cue":
            # Register any optional Cue params the user explicitly provided
            for pname, (desc, check, err, default) in _ALL_CUE_OPTIONAL.items():
                if pname in resolved_kwargs:
                    self._param_registry[pname] = (desc, check, err)
                    self._defaults[pname] = default
        else:
            # Raise if user tried to set ionspec params in non-Cue mode
            ionspec_in_kwargs = [p for p in _cue_ionspec if p in resolved_kwargs]
            if ionspec_in_kwargs:
                raise ValueError(
                    f"ionspec params {ionspec_in_kwargs} require nebular_cue=True "
                    f"(current mode: '{self.nebular_mode}')."
                )

        self._valid_param_names = frozenset(self._param_registry.keys()) - timing_excluded

        # --- Extract mirror specifications (string values → param tying) ---
        # Must run before validation so mirrored params (which may reference
        # params from other modules, e.g. neb_logZ_gas → met_logzsol) are
        # converted to Fixed(0.0) before the unknown-param check.
        self._mirrors: dict[str, str] = {}
        for name, val in list(resolved_kwargs.items()):
            if (
                isinstance(val, str)
                and name in self._valid_param_names
                and val in self._valid_param_names
            ):
                self._mirrors[name] = val
                resolved_kwargs[name] = Fixed(0.0)

        for target, source in self._mirrors.items():
            if source in self._mirrors:
                raise ValueError(
                    f"Chained mirror: '{target}' -> '{source}' -> "
                    f"'{self._mirrors[source]}'. Only direct mirrors are allowed."
                )

        # --- Validate parameter names ---
        # Drop field params if field was removed (e.g., stochastic=False
        # with Fixed sfh_field_* entries)
        import warnings

        dropped_field_priors = [
            name
            for name, val in resolved_kwargs.items()
            if name not in self._valid_param_names
            and name.startswith("sfh_field_")
            and not isinstance(val, (Fixed, int, float))
        ]
        if dropped_field_priors:
            warnings.warn(
                f"Dropping free priors {dropped_field_priors}: the stochastic SFH field "
                "is off, so these parameters have no effect. Set stochastic=True, or "
                "pass Fixed values to silence this warning.",
                UserWarning,
                stacklevel=2,
            )
        resolved_kwargs = {
            name: val
            for name, val in resolved_kwargs.items()
            if name in self._valid_param_names or not name.startswith("sfh_field_")
        }
        for name in resolved_kwargs:
            if name not in self._valid_param_names:
                from tengri.parameters.translate import _RETIRED_PARAM_HINTS

                if name in _RETIRED_PARAM_HINTS:
                    raise ValueError(f"Unknown parameter {name!r}: {_RETIRED_PARAM_HINTS[name]}")
                valid_sorted = sorted(self._valid_param_names)
                raise ValueError(
                    f"Unknown parameter '{name}' for mean_sfh_type={mean_sfh_type}. "
                    f"Valid parameters: {valid_sorted}"
                )

        # --- Resolve shorthands and store distributions ---
        from tengri.parameters.timing import check_free_gyr_alias, timing_names_to_exclude

        for name, value in resolved_kwargs.items():
            check_free_gyr_alias(name, value)
        if not timing_keep_all:
            self._valid_param_names = self._valid_param_names - timing_names_to_exclude(
                resolved_kwargs, self._valid_param_names
            )
        # A grammar spec arrives with the latent decision made; a flat one makes it here.
        if not (grammar_validated or timing_keep_all):
            from tengri.parameters.group_transforms import flat_latent_exclusions

            self._valid_param_names = self._valid_param_names - flat_latent_exclusions(
                mean_sfh_type, resolved_kwargs, self._valid_param_names, self._defaults
            )
        self._distributions: dict[str, Distribution] = {}
        self._user_provided: frozenset[str] = frozenset()
        from tengri.parameters.opening_angle import opening_owner

        # The self-contained AGN model, the torus block, or a disc reading a torus library.
        self._opening_owner = opening_owner(
            self.agn_model, self.agn_torus_block, self.agn_disc_block
        )
        user_names = set()
        for name in sorted(self._valid_param_names):
            if name in resolved_kwargs:
                self._distributions[name] = resolve_shorthand(resolved_kwargs[name])
                user_names.add(name)
            else:
                self._distributions[name] = _torus_default(
                    name, self._defaults[name], self._opening_owner, self.agn_disc_block
                )
        self._user_provided = frozenset(user_names)
        self._agn_oa_not_given = (
            self._distributions.get("agn_oa_deg") if disc_oa_at_default else None
        )
        if "agn_oa_deg" in user_names:
            from tengri.parameters.opening_angle import check_opening_prior

            check_opening_prior(
                self._opening_owner, self._distributions["agn_oa_deg"], self.agn_disc_block
            )
        # Timescale bounds are checked once, here, on the declared bounds (#2162).
        effective = self._effective_distributions()
        check_timescales(effective)

        # Flat-form provenance (#2231). A bare ``Parameters(...)`` call never
        # sees ``parse_groups``'s richer ``_group_provenance`` map: that
        # attribute is attached to the finished instance AFTER construction
        # (``object.__setattr__(final_params, "_group_provenance", ...)`` in
        # ``parameters/groups.py``), invisible to this constructor. Without
        # any record of what the caller actually typed, a dust attenuation
        # shape parameter (``dust_slope``, ``dust_delta``, ``dust_Rv``,
        # ``dust_bump_strength``) set on a flat spec read as
        # ``registry_default`` everywhere downstream, and
        # ``SEDModel._requested_law_shape_params`` silently evaluated the
        # law's own published default instead of the caller's value (#2231).
        #
        # Record one here: ``"user_prior"`` for an explicitly-passed free
        # distribution, ``"user_fixed"`` for an explicitly-passed Fixed or
        # bare value. This is a presence check on ``resolved_kwargs``, never
        # a comparison against a registry default, so pinning a parameter AT
        # its published value (e.g. ``dust_bump_strength=Fixed(1.0)``, KC13's
        # own default) still counts as a request -- a value comparison would
        # silently un-request exactly that case.
        #
        # Stored under a name distinct from ``_group_provenance`` on purpose.
        # Several consumers treat that attribute's mere presence as "this
        # spec was built by parse_groups": ``translate.py``'s
        # ``legacy_flat_spec`` gate (which exempts flat AGN/radio/xray/igm
        # families from the missing-parameter check), and the
        # summary()/to_groups() wildcard-collapse machinery. Reusing the name
        # here would flip those switches for every flat spec that names even
        # one parameter -- effectively every flat spec, since ``redshift`` is
        # almost always explicit. The one consumer that reads requestedness
        # today, ``SEDModel._requested_law_shape_params``, falls back to this
        # map ONLY when ``_group_provenance`` is absent, so parse_groups' own
        # map -- attached after this constructor returns -- always wins.
        self._flat_provenance: types.MappingProxyType = types.MappingProxyType(
            {
                name: ("user_fixed" if self._distributions[name].is_fixed else "user_prior")
                for name in user_names
            }
        )

        # Eagerly validate the composable block recipe now that distributions
        # exist: a typo raises and suspicious combos warn *before* the forward
        # model is built. Passing the concrete agn_polar_ebv (a Fixed value, not
        # a free prior) lets Rule 7 surface the polar-dust E(B-V)=0 no-op at
        # construction (#890); a free/fitted E(B-V) stays a tracer at runtime and
        # is intentionally left out so no no-op warning fires.
        # The grid-support checks need the range each parameter can actually
        # take, not its value: a prior's bounds, or (v, v) for a fixed one.
        # Every Distribution defines .bounds, so read it directly rather than
        # behind a blanket except: a guard against a silent failure must not
        # itself fail silently. A string-valued Fixed (a categorical choice)
        # reports (None, None) and is skipped.
        param_support: dict[str, tuple[float, float]] = {}
        for _name, _dist in effective.items():
            _lo, _hi = _dist.bounds
            if _lo is None or _hi is None:
                continue
            param_support[_name] = (float(_lo), float(_hi))

        self._warn_on_grid_overhang(param_support, grammar_validated=grammar_validated)

        if self.agn_model == "composable":
            from tengri.components.agn.blocks import validate_block_recipe

            recipe_params: dict | None = None
            if self.agn_attenuation_block == "polar_dust":
                _ebv_dist = effective.get("agn_polar_ebv")
                if _ebv_dist is not None and _ebv_dist.is_fixed:
                    recipe_params = {"agn_polar_ebv": float(_ebv_dist.value)}
            validate_block_recipe(
                agn_disc_block=self.agn_disc_block,
                agn_nlr_block=self.agn_nlr_block,
                agn_blr_block=self.agn_blr_block,
                agn_feii_block=self.agn_feii_block,
                agn_norm=self.agn_norm,
                agn_torus_block=self.agn_torus_block,
                agn_attenuation_block=self.agn_attenuation_block,
                params=recipe_params,
                param_support=param_support,
            )

        # A screened AGN runs before the dust, so an active fracAGN would read an absorbed power
        # that does not exist yet and fall back to the user agn_torus_frac without a word. The
        # 'cigale_joint' pairing is refused above. Under every other policy an agn_ir_frac the
        # caller set (a value above 0, or a prior other than the declared one) is refused; one
        # freed only by its declared prior (a flat spec that does not name it, an all_params
        # wildcard) would be a dead parameter, so it is fixed at 0.0 with a warning. The
        # structural spec parse_groups validates keys against carries registry defaults, not a
        # model, and is exempt.
        if (
            not timing_keep_all
            and self.agn_model not in (None, "none")
            and self.dust_agn_screen != "none"
        ):
            self._settle_screened_ir_frac()

        # One Eddington ratio per model (#3750, #846): a flat call that names agn_log_ledd on
        # a disc that derives the ratio is refused. The grammar path checks provenance in
        # parse_groups instead, because it resolves every AGN parameter into the kwargs.
        if not grammar_validated and "agn_log_ledd" in self._user_provided:
            from tengri.parameters.agn_ownership import refuse_eddington_ratio_override

            refuse_eddington_ratio_override(
                self.agn_model, getattr(self, "agn_disc_block", "none")
            )

        # --- Validate physical bounds ---
        self._validate_bounds()

    def _init_nebular_config(self, kwargs, *, defer_resource_paths=False):
        """Resolve nebular emission backend from kwargs."""
        from tengri.components.nebular._models import refuse_withheld_nebular

        # R49: presence, not value, of any of the three neb-group kwargs
        # means the caller explicitly stated a nebular disposition -- via
        # ``SEDModel.build(neb={'type': ...})`` -> ``parse_groups``
        # (``_translate_neb`` sets at least one of these three keys for
        # every ``neb_type``, including 'none': ``nebular=False,
        # nebular_ssp=False, nebular_cue=False``) or directly via this flat
        # constructor. Omitted ``neb=`` never reaches ``_translate_neb``, so
        # none of the three keys are present here. Same presence-based
        # mechanism as ``_user_provided`` (parameters.py, used for
        # ``agn_log_ledd``), just at group granularity: this decides whether
        # :class:`~tengri.components.nebular.baked_in.BakedInBackend`'s
        # advisory should fire (see ``SEDModel._init_nebular``'s ``else``
        # branch).
        nebular_present = "nebular" in kwargs
        self._nebular_explicit = (
            nebular_present or "nebular_ssp" in kwargs or "nebular_cue" in kwargs
        )
        nebular_ssp = kwargs.pop("nebular_ssp", False)
        nebular = kwargs.pop("nebular", False)
        refuse_withheld_nebular(nebular)
        nebular_cue = kwargs.pop("nebular_cue", False)
        self.cloudy_grid_path = kwargs.pop("cloudy_grid_path", None)
        # Isochrone tag read off the build's SSP (#2426), threaded in by
        # ``parse_groups`` (never set on a directly-constructed ``Parameters``,
        # which has no SSP to read: auto-resolution then falls back to the
        # pre-#2426 unconditional default). Consumed only by
        # ``_default_cloudy_grid`` below; not itself a nebular setting.
        self._ssp_isochrone_tag = kwargs.pop("ssp_isochrone_tag", None)
        # #2220: explicit cb19 grid, mirroring nebular_mappings_grid_path /
        # nebular_mappings_agn_grid_path below. None resolves the packaged
        # default at CB19Backend construction time.
        self.nebular_cb19_grid_path = kwargs.pop("nebular_cb19_grid_path", None)
        # Gutkin+2016 NEOGAL table (#983): the grid path, the upper stellar mass
        # cutoff (the table has mup = 100 and 300 Msun) and the continuum switch.
        # None resolves the packaged data/gutkin16_grid.h5 at backend construction.
        self.nebular_gutkin16_grid_path = kwargs.pop("nebular_gutkin16_grid_path", None)
        self.nebular_gutkin16_mup = float(kwargs.pop("nebular_gutkin16_mup", 100.0))
        if self.nebular_gutkin16_mup not in (100.0, 300.0):
            raise ParameterError(
                f"neb mup={self.nebular_gutkin16_mup:g} is not a node of the Gutkin+2016 "
                "table; valid mup values: 100, 300 (Msun)."
            )
        self.nebular_gutkin16_continuum = kwargs.pop("nebular_gutkin16_continuum", "analytic")
        if self.nebular_gutkin16_continuum not in ("analytic", "none"):
            raise ParameterError(
                "neb continuum must be 'analytic' or 'none', got "
                f"{self.nebular_gutkin16_continuum!r}."
            )
        self.cue_weights_path = kwargs.pop("cue_weights_path", None)
        # See CUE_FULL_CATALOG_DEFAULT (imported above, declared in
        # tengri.config.settings): the one declaration every other spelling
        # of this default reads or derives from. ``True`` publishes the
        # full ~138-species Cue-trained line
        # catalog via ``state.derived["line_waves"/"line_lums"]``, so HeII
        # 1640, C IV 1549, etc. can be read via ``pred.lines.get(wavelength)``.
        # ``False`` narrows to the legacy 128-line CLOUDY/FSPS-matched subset
        # (the sole default before #2239, added by #303), kept for cross-code
        # comparisons.
        self.cue_full_catalog = kwargs.pop("cue_full_catalog", CUE_FULL_CATALOG_DEFAULT)
        # Meaning of Cue's ``gas_logno`` (#2693): 'absolute' (default) = Cue's
        # [N/O] input; a relation name = offset from that N/O-O/H relation.
        from tengri.components.nebular._default_nitrogen import NITROGEN_MODES

        self.cue_nitrogen = kwargs.pop("cue_nitrogen", "absolute")
        if self.cue_nitrogen not in NITROGEN_MODES:
            raise ConfigError(
                f"neb nitrogen={self.cue_nitrogen!r}: expected one of {NITROGEN_MODES}."
            )
        # Oldest stellar age whose ionizing photons Cue counts: 'all' (default) or an age
        # in years; 1e8 restores the former 100 Myr cut.
        from tengri.components.nebular.ionizing_spectrum import validate_lyc_max_age_yr

        # Set only on Cue specs (below, with nebular_mode), so non-Cue keys stay unchanged (#3667).
        cue_lyc_max_age_yr = validate_lyc_max_age_yr(kwargs.pop("cue_lyc_max_age_yr", "all"))
        from tengri.components.nebular.ionizing_spectrum import (
            IONIZING_COMBINE_MODES,
            validate_ionizing_combine,
        )

        # Set only on Cue specs (below, with nebular_mode), so non-Cue keys stay unchanged.
        cue_ionizing_combine = kwargs.pop("cue_ionizing_combine", None)
        if cue_ionizing_combine is not None:
            validate_ionizing_combine(cue_ionizing_combine)
        from tengri.components.nebular._balmer_series import (
            BALMER_SERIES_N_MAX_DEFAULT,
            validate_balmer_series_n_max,
        )

        cue_balmer_series_n_max = validate_balmer_series_n_max(
            kwargs.pop("cue_balmer_series_n_max", BALMER_SERIES_N_MAX_DEFAULT)
        )
        # Opt-in publish of the Cue line share (``nebular_line_frac``), read by
        # ``Spectroscopy(nebular_lines=False)``; off by default.
        self.cue_publish_line_fraction = bool(kwargs.pop("cue_publish_line_fraction", False))
        self.neb_ionization = kwargs.pop("neb_ionization", "ssp")
        # MAPPINGS V photoionization stellar backend configuration
        self.nebular_mappings_model = kwargs.pop("nebular_mappings_model", None)
        self.nebular_mappings_density = kwargs.pop("nebular_mappings_density", None)
        self.nebular_mappings_ionizing_source_warning = kwargs.pop(
            "nebular_mappings_ionizing_source_warning", None
        )
        self.nebular_mappings_grid_path = kwargs.pop("nebular_mappings_grid_path", None)
        # MAPPINGS V photoionization AGN backend configuration
        self.nebular_mappings_agn_density = kwargs.pop("nebular_mappings_agn_density", None)
        self.nebular_mappings_agn_ionizing_source_warning = kwargs.pop(
            "nebular_mappings_agn_ionizing_source_warning", None
        )
        self.nebular_mappings_agn_grid_path = kwargs.pop("nebular_mappings_agn_grid_path", None)

        self._nebular_cb19 = False
        self._nebular_gutkin16 = False
        self._nebular_mappings = False
        self._nebular_mappings_agn = False
        if nebular == "cue":
            nebular_cue = True
            nebular = False
        elif nebular == "cb19":
            self._nebular_cb19 = True
            nebular = False
        elif nebular == "gutkin16":
            self._nebular_gutkin16 = True
            nebular = False
        elif nebular == "mappings":
            self._nebular_mappings = True
            nebular = False
        elif nebular == "mappings_agn":
            self._nebular_mappings_agn = True
            nebular = False
        elif nebular == "cloudy":
            nebular = True

        # Path implies backend
        no_explicit = not nebular_cue and not nebular and not nebular_ssp
        if self.cue_weights_path is not None and no_explicit:
            nebular_cue = True
        no_explicit_cloudy = not nebular and not nebular_cue and not nebular_ssp
        if self.cloudy_grid_path is not None and no_explicit_cloudy:
            nebular = True

        # Mutual exclusion
        n_set = sum(
            [
                bool(nebular_ssp),
                bool(nebular),
                bool(nebular_cue),
                bool(self._nebular_gutkin16),
                bool(self._nebular_mappings),
                bool(self._nebular_mappings_agn),
            ]
        )
        if n_set > 1:
            raise ValueError(
                "nebular_ssp, nebular (CLOUDY), nebular_cue, gutkin16, mappings, and "
                "mappings_agn are mutually exclusive: choose one."
            )

        # Resolve mode
        if nebular_cue:
            self.nebular_mode = "cue"
            self.cue_ionizing_combine = require_model(
                cue_ionizing_combine,
                "Cue ionizing-spectrum",
                "cue_ionizing_combine=...",
                IONIZING_COMBINE_MODES,
            )
            self.cue_lyc_max_age_yr = cue_lyc_max_age_yr
            self.cue_balmer_series_n_max = cue_balmer_series_n_max
            if self.cue_weights_path is None:
                from tengri.components.nebular import _DEFAULT_CUE_WEIGHTS_PATH

                self.cue_weights_path = str(_DEFAULT_CUE_WEIGHTS_PATH)
        elif self._nebular_cb19:
            self.nebular_mode = "cb19"
        elif self._nebular_gutkin16:
            self.nebular_mode = "gutkin16"
        elif self._nebular_mappings:
            self.nebular_mode = "mappings"
        elif self._nebular_mappings_agn:
            self.nebular_mode = "mappings_agn"
        elif nebular:
            self.nebular_mode = "cloudy"
            if self.cloudy_grid_path is None and not defer_resource_paths:
                # Skip grid resolution during enumeration-spec construction (pass 2 of
                # parse_groups) to allow _check_dict_keys to validate keys before the
                # grid-file existence check. The real construction (pass 2's final spec)
                # is untouched and still raises if no grid is reachable (#2328).
                default_grid = self._default_cloudy_grid(self._ssp_isochrone_tag)
                if default_grid is None:
                    self._raise_missing_grid_path()
                self.cloudy_grid_path = default_grid
            if self.cloudy_grid_path is not None:
                # #2426: always logged, matching or not, explicit or auto --
                # the resolved isochrone is exactly the fact a fit log needs
                # and an exception message does not carry on the success path.
                logger.info("Nebular CLOUDY grid resolved to %s", self.cloudy_grid_path)
        elif nebular_ssp:
            self.nebular_mode = "ssp"
        else:
            self.nebular_mode = "off"

        self.nebular = self.nebular_mode != "off"
        # Structural selection string for the ("neb", <name>) GRID_SUPPORT key
        # (#2460), mirroring ``dust_emission``'s plain-string attribute:
        # ``_selected_component`` in ``parameters/groups.py`` derives the
        # structural attribute mechanically from the selector name
        # (``"neb"`` -> ``self.neb``) rather than through a second
        # hand-maintained table, so this is the one line that makes the
        # "neb" selector visible to it. "off"/"ssp" resolve to no
        # GRID_SUPPORT entry and are harmless.
        self.neb = self.nebular_mode

        if self.neb_ionization in ("agn", "ssp+agn"):
            raise NotImplementedError(
                "AGN ionization not yet implemented: use neb_ionization='ssp'"
            )

        # Warn if nebular_ssp user sets nebular params
        if self.nebular_mode == "ssp":
            _neb_params = _resolve_lazy_bucket("_NEBULAR_PARAMS")
            _cue_ionspec = _resolve_lazy_bucket("_CUE_IONSPEC_PARAMS")
            _cue_gas_extra = _resolve_lazy_bucket("_CUE_GAS_EXTRA_PARAMS")
            _NEB_PARAM_NAMES = set(_neb_params) | set(_cue_ionspec) | set(_cue_gas_extra)
            for name in list(kwargs):
                if name in _NEB_PARAM_NAMES:
                    import warnings

                    warnings.warn(
                        f"'{name}' is ignored with nebular_ssp=True "
                        f"(emission is baked into SSP at fixed logU/logZ).",
                        UserWarning,
                        stacklevel=2,
                    )
                    kwargs.pop(name)

    def _init_dust_parameterization(self, kwargs) -> None:
        """Pop ``dust_parameterization`` and refuse the depth keys it does not declare (#3176)."""
        from tengri.components.dust._params import DUST_PARAMETERIZATIONS

        self.dust_parameterization = str(kwargs.pop("dust_parameterization", "tau_bc_diff"))
        if self.dust_parameterization not in DUST_PARAMETERIZATIONS:
            raise ValueError(
                f"dust_parameterization must be one of {DUST_PARAMETERIZATIONS}; "
                f"got {self.dust_parameterization!r}."
            )
        if self.dust_parameterization != "tau_bc_diff" and self.dust_model != "two_component":
            raise ValueError(
                f"dust_parameterization={self.dust_parameterization!r} is a two_component "
                f"setting (got dust_model={self.dust_model!r}); drop it."
            )
        if self.dust_model != "two_component":
            return
        if self.dust_parameterization == "tauv_mu":
            given = [k for k in ("dust_tau_bc", "dust_tau_diff") if k in kwargs]
            if given:
                raise ParameterError(
                    f"dust_parameterization='tauv_mu' declares the total V-band depth and the "
                    f"diffuse fraction, not {given}. Give dust_tau_v and dust_mu instead, "
                    f"where tau_v = tau_bc + tau_diff and mu = tau_diff / (tau_bc + tau_diff); "
                    f"or drop dust_parameterization='tauv_mu' to keep dust_tau_bc and "
                    f"dust_tau_diff."
                )
        else:
            given = [k for k in ("dust_tau_v", "dust_mu") if k in kwargs]
            if given:
                raise ParameterError(
                    f"{given} needs parameterization='tauv_mu' (dust_parameterization="
                    f"'tauv_mu'); the default native pair declares dust_tau_bc and "
                    f"dust_tau_diff instead."
                )

    def _init_dust_config(self, kwargs, *, validate_flat: bool = True):
        """Resolve dust model, attenuation law, and emission from kwargs."""
        self.dust_model = kwargs.pop("dust_model", "two_component")
        # 'none' is the user-facing spelling; 'off' is the internal sentinel the
        # forward model reads as use_dust=False (a dust-free model).
        if self.dust_model == "none":
            self.dust_model = "off"
        if self.dust_model not in (
            "two_component",
            "single_component",
            "wg00",
            "age_binned",
            "off",
        ):
            raise ValueError(
                f"dust_model must be 'two_component', 'single_component', 'wg00', "
                f"'age_binned', or 'off'/'none' (no dust), got '{self.dust_model}'"
            )

        # age_binned (#2528): N independent screens, each (law, lo, hi) in
        # log10(age/yr), already validated by the grammar
        # (_translate_age_binned) or supplied directly on this flat-kwarg
        # "expert escape hatch" surface as a pre-validated tuple. Structural,
        # non-fittable; enters compile_signature via component_factory's
        # dust_screens kwarg.
        self.dust_screens: tuple = tuple(kwargs.pop("dust_screens", ()) or ())

        # Witt & Gordon (2000) screen (dust_model='wg00', FSPS dust_type=3):
        # static structural selectors. Always stored so the forward model and
        # compile_signature can read them via getattr.
        self.dust_wg00_curve = kwargs.pop("dust_wg00_curve", "mw")
        self.dust_wg00_geometry = kwargs.pop("dust_wg00_geometry", "shell")
        self.dust_wg00_structure = kwargs.pop("dust_wg00_structure", "homogeneous")

        self.dust_approx = kwargs.pop("dust_approx", "fast")
        if self.dust_approx not in ("fast", "exact"):
            raise ValueError(f"dust_approx must be 'fast' or 'exact', got '{self.dust_approx}'")

        # Pop the law keys without defaults so we can distinguish between:
        # - Grammar: laws already validated and set by _translate_dust_attenuation
        # - Flat-kwarg: laws unset, apply power_law defaults
        law_bc_explicit = kwargs.pop("dust_law_bc", None)
        law_diff_explicit = kwargs.pop("dust_law_diff", None)
        law_neb_explicit = kwargs.pop("dust_law_neb", None)

        # Grammar builds: dust_law_bc/dust_law_diff are already set by _translate_dust_attenuation
        # (after validation). Flat-kwarg: both None, apply power_law defaults. Single
        # source of truth for this resolution: tengri.parameters._dust_laws (#2224
        # single_component discard fix; #1989 two_component/off/wg00 inheritance
        # unchanged).
        self.dust_law_bc, self.dust_law_diff = resolve_dust_screen_laws(
            self.dust_model, law_bc_explicit, law_diff_explicit
        )

        # Nebular birth-cloud law. None -> inherit the stellar birth cloud
        # (``dust_law_bc``), so the nebular continuum is reddened exactly like
        # the youngest stars (default). Set it to give HII-region emission its
        # own birth-cloud curve while still sharing the diffuse ISM screen.
        self.dust_law_neb = law_neb_explicit

        # Screen-depth parameterization (#3176): the flat twin of the grammar's
        # 'parameterization' key. Only two_component reads it, and tau_v / mu
        # and the native pair never appear together.
        self._init_dust_parameterization(kwargs)

        # chevallard13 is the diffuse-screen law only (#3178): legal as law_diff
        # on a two-screen model, refused on every other slot.
        from tengri.components.dust.laws._registry import refuse_diffuse_only_law

        refuse_diffuse_only_law(self.dust_law_bc, key="dust_law_bc", dust_model=self.dust_model)
        refuse_diffuse_only_law(
            self.dust_law_diff, key="dust_law_diff", dust_model=self.dust_model
        )
        refuse_diffuse_only_law(self.dust_law_neb, key="dust_law_neb", dust_model=self.dust_model)
        if self.dust_model == "age_binned":
            for _screen in self.dust_screens:
                refuse_diffuse_only_law(
                    _screen[0], key="dust_screens[...]", dust_model=self.dust_model
                )

        # Per-source dust-screen choice (#2234 replacement): which screen
        # attenuates the nebular continuum + line catalog, the shock SED, and
        # AGN light (#2260; refused together with agn_norm="cigale_joint",
        # see the cycle-rule check below). One validator for both
        # surfaces: a grammar `dust_attenuation={'nebular_screen': ...}` build
        # and this flat-kwarg build are refused for the same reason.
        # `resolve_screen_choices` returns an entry ONLY for a source the
        # caller actually named, so an untouched model keeps the per-source
        # default (see `_SCREEN_DEFAULTS`) without that default ever being
        # validated as though it were an explicit (and possibly refused)
        # request. Each raw value passes through `_normalize_off_switch`
        # first -- the one place the 'none'/'off' vocabulary lives (groups.py;
        # imported here lazily, as `parameters_to_groups` is below, because
        # groups imports this module) -- so the validator only ever sees the
        # canonical spelling, exactly as the grammar surface hands it.
        from tengri.parameters.groups import _normalize_off_switch

        _screen_given = {
            source: _normalize_off_switch(kwargs.pop(f"dust_{source}_screen", None))
            for source in SCREEN_SOURCES
        }
        _screen_choices = resolve_screen_choices(
            _screen_given, dust_model=self.dust_model, surface="flat"
        )
        self.dust_nebular_screen = _screen_choices.get("nebular", "birth_cloud")
        self.dust_shock_screen = _screen_choices.get("shock", "diffuse")
        self.dust_agn_screen = _screen_choices.get("agn", "none")

        # tau_neb (and, on age_binned, law_neb and the <shape>_neb overrides) are
        # read only by nebular_screen='own': the same refusal as the grammar.
        _own_only = ["dust_tau_neb"] if "dust_tau_neb" in kwargs else []
        if self.dust_model == "age_binned":
            _own_only += [
                name
                for name in (
                    *(short_to_full(f"{stem}_neb") for stem in OVERRIDE_STEMS),
                    "dust_law_neb",
                )
                if name in kwargs or (name == "dust_law_neb" and law_neb_explicit is not None)
            ]
        reject_own_screen_keys(
            self.dust_nebular_screen, _own_only, dust_model=self.dust_model, surface="flat"
        )

        # Per-component law-parameter overrides: {'bc': {law_kwarg: value}, ...,
        # 'neb': {...}}. Empty -> both stellar components share the global
        # dust_slope / dust_bump_strength / dust_delta / dust_Rv, and the
        # nebular birth cloud inherits the stellar birth-cloud params. Set by
        # the builder from slope_bc / delta_diff / slope_neb /…
        self.dust_law_overrides = kwargs.pop("dust_law_overrides", {}) or {}

        # The dust_law_overrides dict is number-only, by design, on both
        # surfaces (#2428): it is the static, build-time-baked route. A
        # Distribution belongs on the declared per-screen parameter name
        # instead (dust_slope_bc=Uniform(...), fully supported on this flat
        # surface too, validated below), never inside this dict.
        for screen, overrides in self.dust_law_overrides.items():
            for law_kwarg, value in overrides.items():
                if isinstance(value, Distribution):
                    # The remedy must always print the canonical
                    # dust_<stem>_<screen> spelling, whatever spelling the
                    # caller used as this dict's own inner key -- this dict
                    # is a raw user-supplied mapping with no key
                    # normalization pass (unlike the grammar's
                    # normalize_dust_group_keys), so a short-form key
                    # (``"slope"``) is exactly as reachable as the
                    # documented full form (``"dust_slope"``).
                    stem_short = law_kwarg.removeprefix("dust_")
                    canonical = f"dust_{stem_short}_{screen}"
                    raise ParameterError(
                        f"dust_law_overrides[{screen!r}][{law_kwarg!r}] is a per-screen "
                        f"law-shape override and cannot take a prior ({value!r} given); "
                        f"it must be a plain number, baked into the compiled model at "
                        f"build time. The per-screen declared parameter spelling is "
                        f"{canonical}=..., which DOES accept a prior/Fixed. "
                        f"See #2428."
                    )

        # Validate flat-form dust shape parameters against the resolved laws.
        # The grammar passes all shape parameters at their registry defaults and has
        # already validated per-screen keys via _reject_per_screen_keys_no_law_reads
        # and shared spellings via _dust_wildcard_scopes. Direct Parameters(...) calls
        # name only what they mean, so this check only runs for them.
        if validate_flat:
            shape_names = tuple(short_to_full(stem) for stem in OVERRIDE_STEMS)
            requests = [(name, None) for name in shape_names if name in kwargs]
            for comp, overrides in self.dust_law_overrides.items():
                for law_kw in overrides:
                    requests.append((law_kw, comp))
            if requests:
                validate_shape_requests(
                    requests,
                    {"bc": self.dust_law_bc, "diff": self.dust_law_diff, "neb": self.dust_law_neb},
                    surface="flat",
                )

            # Per-screen DECLARED parameter names (dust_slope_bc, dust_Rv_neb,
            # ..., #2428) get the SAME "does this screen's law read the
            # stem" check the grammar enforces via
            # _reject_per_screen_keys_no_law_reads -- and the grammar's own
            # message, verbatim (surface="grammar" here is deliberate: the
            # message text names the key/law, not which surface asked, so
            # one wording serves both). Gated on ``two_component``: under
            # ``single_component``/``wg00`` these names are not declared at
            # all (ATTENUATION_TWO_COMPONENT_ONLY), so an unrecognized
            # keyword already raises "Unknown parameter" before this code
            # runs; duplicating that refusal here with a different message
            # would just be a second, competing error for the same mistake.
            # Only a name the caller actually gave a value to is checked --
            # an untouched per-screen name resolves to its Fixed registry
            # default and stays silently inert, exactly like the shared
            # stems (explicit-only by design).
            if self.dust_model == "two_component":
                per_screen_requests = [
                    (short_to_full(stem), screen)
                    for stem in OVERRIDE_STEMS
                    for screen in SCREENS
                    if short_to_full(f"{stem}_{screen}") in kwargs
                ]
                if per_screen_requests:
                    validate_shape_requests(
                        per_screen_requests,
                        {
                            "bc": self.dust_law_bc,
                            "diff": self.dust_law_diff,
                            "neb": self.dust_law_neb,
                        },
                        surface="grammar",
                    )

        # Lyman-limit clip [Å]: zero the attenuation curve below this wavelength
        # (0.0 -> off). Static config, set by the builder from ``lyman_cutoff``.
        self.dust_lyman_cutoff_aa = float(kwargs.pop("dust_lyman_cutoff_aa", 0.0) or 0.0)
        # Absorb ALL stellar LyC by neb_fesc (FSPS/CIGALE) vs young/birth-cloud
        # only (default; bagpipes). See DustSEDComponent.lyc_reprocessed_by.
        # #2529 ("one lyc_ key family"): the retired bare bool is intercepted
        # here too -- the expert flat-kwarg Parameters(...) escape hatch
        # bypasses groups.py's grammar-level rename hint entirely.
        if "dust_lyc_absorb_all" in kwargs:
            _old_value = kwargs.pop("dust_lyc_absorb_all")
            raise ValueError(
                f"dust_lyc_absorb_all={_old_value!r} was renamed 'dust_lyc_reprocessed_by' "
                f"(owner ruling #2529, 'one lyc_ key family'): False -> 'young' (default), "
                f"True -> 'all'. Pass "
                f"dust_lyc_reprocessed_by={'all' if _old_value else 'young'!r} instead."
            )
        # Default: 'all' under Cue, 'young' elsewhere (owner ruling 2026-10-13). Cue counts
        # the ionizing photons of every stellar age and re-emits them as nebular light, so
        # the stellar SED must give up the LyC of every age too; under 'young' the old
        # population's LyC would stay in the SED and be created a second time as lines.
        self.dust_lyc_reprocessed_by_explicit = "dust_lyc_reprocessed_by" in kwargs
        self.dust_lyc_reprocessed_by = str(
            kwargs.pop("dust_lyc_reprocessed_by", self._lyc_reprocessed_by_default())
        )
        # Include the LyC (λ < 912 Å) in the dust energy-balance integral
        # (FSPS/Prospector parity, ~10% higher L_IR for star-forming galaxies,
        # #961) vs the canonical LyC-masked L_absorbed (default; #922, CIGALE).
        if "dust_eb_include_lyc" in kwargs:
            _old_value = kwargs.pop("dust_eb_include_lyc")
            raise ValueError(
                f"dust_eb_include_lyc={_old_value!r} was renamed 'dust_lyc_in_energy_balance' "
                f"(owner ruling #2529, 'one lyc_ key family'): same bool, same default False. "
                f"Pass dust_lyc_in_energy_balance={_old_value!r} instead."
            )
        self.dust_lyc_in_energy_balance = bool(kwargs.pop("dust_lyc_in_energy_balance", False))
        # Young/old split (static, never fittable): the birth-cloud dispersal age
        # [yr] and the dispersal width [dex] of every age edge (0 = hard step).
        # Same validation the grammar layer runs, repeated for the flat surface.
        self.dust_t_birth_yr = float(kwargs.pop("dust_t_birth_yr", 1e7))
        self.dust_transition_width_dex = float(kwargs.pop("dust_transition_width_dex", 0.0))
        if not 0.0 < self.dust_t_birth_yr < float("inf"):
            raise ValueError(
                f"dust_t_birth_yr must be finite and > 0 yr, got {self.dust_t_birth_yr!r}"
            )
        if not 0.0 <= self.dust_transition_width_dex < float("inf"):
            raise ValueError(
                f"dust_transition_width_dex must be finite and >= 0, got "
                f"{self.dust_transition_width_dex!r}"
            )
        self._check_cue_lyc_coupling()
        # Age-selective LyC escape geometry (#2529): whether neb_fesc bypasses
        # the birth-cloud screen through a hole. Same validation the grammar
        # layer (groups.py's _translate_dust_attenuation) runs, repeated here
        # because this flat-kwarg surface bypasses that layer entirely.
        self.dust_lyc_escape_geometry = str(kwargs.pop("dust_lyc_escape_geometry", "screened"))
        if self.dust_lyc_escape_geometry not in ("screened", "birth_cloud_holes", "clear"):
            raise ValueError(
                f"dust_lyc_escape_geometry={self.dust_lyc_escape_geometry!r} must be one of "
                f"('screened', 'birth_cloud_holes', 'clear')."
            )
        if self.dust_lyc_escape_geometry != "screened":
            if self.dust_model not in DUST_TYPES_WITH_BIRTH_CLOUD_SCREEN:
                raise ValueError(
                    f"dust_lyc_escape_geometry={self.dust_lyc_escape_geometry!r} needs a "
                    f"birth-cloud screen distinct from the diffuse-ISM screen (got "
                    f"dust_model={self.dust_model!r}, which has none to put a hole in). "
                    f"Supported: {sorted(DUST_TYPES_WITH_BIRTH_CLOUD_SCREEN)!r}."
                )
            if self.dust_lyc_reprocessed_by == "all":
                _why = (
                    ""
                    if self.dust_lyc_reprocessed_by_explicit
                    else (
                        " ('all' is the default under Cue: it counts every stellar age, so "
                        "'young' also needs neb lyc_max_age_yr <= dust t_birth_yr)"
                    )
                )
                raise ValueError(
                    f"dust_lyc_escape_geometry={self.dust_lyc_escape_geometry!r} with "
                    f"dust_lyc_reprocessed_by='all' is refused: both drive their reduction "
                    f"from the SAME neb_fesc for the young population, and composing them "
                    f"double-counts its escaping photons. 'lyc_escape_geometry' only "
                    f"composes with dust_lyc_reprocessed_by='young'{_why}."
                )
        # Evaluation order of the two-component age mixture: 'grouped' (default
        # for two_component, the exact interval-sum regrouping) or 'per_node'.
        # Other dust models have no age mixture and resolve to 'per_node'.
        # Same validation as the grammar layer, repeated for the flat surface.
        from tengri.components.dust.two_component import AGE_MIXTURES

        _age_mixture_default = "grouped" if self.dust_model == "two_component" else "per_node"
        self.dust_age_mixture = str(kwargs.pop("dust_age_mixture", _age_mixture_default))
        if self.dust_age_mixture not in AGE_MIXTURES:
            raise ValueError(
                f"dust_age_mixture={self.dust_age_mixture!r} must be one of {AGE_MIXTURES}."
            )
        if self.dust_age_mixture != "per_node" and self.dust_model != "two_component":
            raise ValueError(
                f"dust_age_mixture={self.dust_age_mixture!r} is a two_component setting "
                f"(got dust_model={self.dust_model!r})."
            )
        # Opt-in single-pass diffuse-screen attenuation of re-emitted IR dust
        # emission (#2533). When True, emitted photons pass through the diffuse
        # dust screen once (no iteration). Default False (off, bit-identical).
        self.dust_ir_diffuse_screen = bool(kwargs.pop("dust_ir_diffuse_screen", False))
        # Opt-in CMB heating / contrast (da Cunha et al. 2013) of a tabulated
        # dust-emission model (#2766). Default False (off, bit-identical).
        self.dust_ir_cmb = bool(kwargs.pop("dust_ir_cmb", False))
        self.dust_ir_md_over_mh = str(kwargs.pop("dust_ir_md_over_mh", "jones2017"))

        self.dust_emission = kwargs.pop("dust_emission", None)
        if self.dust_emission is not None:
            from tengri.parameters.groups import RETIRED_DUST_EMISSION_TYPES

            if self.dust_emission in RETIRED_DUST_EMISSION_TYPES:
                raise ValueError(
                    f"'{self.dust_emission}' is removed: "
                    f"write '{RETIRED_DUST_EMISSION_TYPES[self.dust_emission]}'."
                )
        self.dl07_grid_path = kwargs.pop("dl07_grid_path", None)

        # Astrodust+PAH (HD23) optional configuration: spinning dust (AME) enable flag
        # and cold-neutral-medium filling fraction. Structural settings, not free
        # parameters; forwarded to component_factory. See #1093.
        self.astrodust_spinning_dust = bool(kwargs.pop("astrodust_spinning_dust", False))
        self.astrodust_f_cnm = float(kwargs.pop("astrodust_f_cnm", 0.28))

    def _lyc_reprocessed_by_default(self) -> str:
        """The default ``dust_lyc_reprocessed_by``.

        ``'young'`` for every nebular backend except Cue. Under Cue, ``'all'`` when Cue
        counts every stellar age, so the stellar SED gives up the LyC of every age Cue
        re-emits; ``'young'`` when ``lyc_max_age_yr`` is finite, the former cut: the
        stellar SED then keeps the LyC of the ages Cue does not count, as it did before
        every age was counted (``'all'`` would remove it and re-emit none of it).
        """
        from tengri.components.nebular.ionizing_spectrum import LYC_ALL_AGES

        if getattr(self, "nebular_mode", None) != "cue":
            return "young"
        return "all" if self.cue_lyc_max_age_yr == LYC_ALL_AGES else "young"

    def _check_cue_lyc_coupling(self) -> None:
        """Refuse the Cue/young pairing that creates the old population's LyC twice.

        Cue re-emits the ionizing photons of every stellar age it counts
        (``neb lyc_max_age_yr``). ``dust_lyc_reprocessed_by='young'`` removes from the
        stellar SED, and credits to the dust, only the LyC of ages below ``t_birth_yr``.
        Older ages counted by Cue then stay in the SED below 912 A AND appear again as
        nebular light: 94-96% of their energy created from nothing for a quiescent
        galaxy. Only a birth-cloud screen reads the split, so only those dust types are
        checked.

        Raises
        ------
        ConfigError
            If ``'young'`` is combined with Cue counting ages above both the young split
            and the 100 Myr cut, or ``'all'`` with a finite ``lyc_max_age_yr`` (the LyC of
            the ages Cue does not count would be removed and never re-emitted).

        Warns
        -----
        UserWarning
            Once per process for ``'young'`` with a cutoff between the split and 100 Myr
            (the 10-100 Myr version of the same gap under the former cut).
        """
        if (
            getattr(self, "nebular_mode", None) != "cue"
            or self.dust_model not in DUST_TYPES_WITH_BIRTH_CLOUD_SCREEN
        ):
            return
        from tengri.components.nebular.ionizing_spectrum import (
            LYC_ALL_AGES,
            MAX_NEB_LOG_AGE,
        )

        cutoff = self.cue_lyc_max_age_yr
        if self.dust_lyc_reprocessed_by == "all":
            if cutoff != LYC_ALL_AGES:
                raise ConfigError(
                    "dust_attenuation lyc_reprocessed_by='all' with neb type 'cue' and "
                    f"lyc_max_age_yr={cutoff:g} loses energy: 'all' removes the LyC of every "
                    "stellar age from the SED, but Cue re-emits only the ages up to "
                    "lyc_max_age_yr, so the older ages' LyC is neither re-emitted nor "
                    "credited to the dust. " + _CUE_LYC_SUPPORTED.format(t=self.dust_t_birth_yr)
                )
            return
        if self.dust_lyc_reprocessed_by != "young":
            return
        former_cut_yr = 10.0**MAX_NEB_LOG_AGE
        if cutoff != LYC_ALL_AGES and cutoff <= self.dust_t_birth_yr:
            return
        if cutoff == LYC_ALL_AGES or cutoff > former_cut_yr:
            raise ConfigError(
                "dust_attenuation lyc_reprocessed_by='young' with neb type 'cue' counting "
                f"stellar ages up to lyc_max_age_yr={cutoff!r} double-counts the old "
                "population's Lyman continuum: only ages below t_birth_yr="
                f"{self.dust_t_birth_yr:g} yr have their LyC removed from the stellar SED "
                "(and credited to the dust), but Cue re-emits the LyC of every counted age "
                "as nebular light, so the older ages' energy is created a second time "
                "(94-96% of it for a quiescent galaxy). "
                + _CUE_LYC_SUPPORTED.format(t=self.dust_t_birth_yr)
            )
        global _CUE_YOUNG_GAP_WARNED
        if not _CUE_YOUNG_GAP_WARNED:
            _CUE_YOUNG_GAP_WARNED = True
            import warnings

            warnings.warn(
                "dust_attenuation lyc_reprocessed_by='young' with neb type 'cue' and "
                f"lyc_max_age_yr={cutoff:g}: ages between t_birth_yr="
                f"{self.dust_t_birth_yr:g} and lyc_max_age_yr keep their LyC in the stellar "
                "SED while Cue also re-emits it (the 10-100 Myr energy gap of the former "
                "100 Myr cut). Use lyc_reprocessed_by='all' to close it, or set "
                "lyc_max_age_yr <= t_birth_yr.",
                UserWarning,
                stacklevel=2,
            )

    def _init_metallicity_config(self, kwargs):
        """Resolve metallicity evolution mode from kwargs.

        Priority:
        1. Explicit ``met_mode="..."`` always wins.
        2. Legacy ``evolving_metallicity=True`` / ``chem_evol=True``
           flags map onto the corresponding mode.
        3. Auto-infer from the metallicity-related parameter keys the
           user passed (e.g. ``met_logzsol_0`` + ``met_logzsol_final``
           implies ``"ramp"``). Inference is data-driven from the
           registry: adding a new mode + its discriminator keys to
           ``met_registry._MET_MODE_DISCRIMINATORS`` is enough.
        4. Default ``"delta"`` if nothing matches.

        Validation: explicit ``met_mode`` that conflicts with the
        keys (e.g. ``met_mode="delta"`` while passing ``met_logzsol_0``
        and ``met_logzsol_final``) raises with a helpful message.
        """
        from tengri.components.stellar.sfh.met_registry import infer_met_mode

        _met_mode_explicit = kwargs.pop("met_mode", None)
        _evolving_met = kwargs.pop("evolving_metallicity", False)
        _chem_evol = kwargs.pop("chem_evol", False)

        # Inference only sees met_/chem_ keys; everything else is irrelevant
        # noise. Some modes share parameter keys (e.g. massmap_box's discriminator
        # is a superset of massmap_lin's), so inference can be genuinely
        # ambiguous: only run it where it is needed and let an explicit
        # ``met_mode`` win over an ambiguous inference.
        if _met_mode_explicit is not None:
            if _evolving_met or _chem_evol:
                raise ValueError(
                    "Cannot use met_mode with evolving_metallicity or chem_evol. "
                    "Use met_mode='ramp' instead of evolving_metallicity=True, "
                    "or met_mode='chem_evol' instead of chem_evol=True."
                )
            # Consistency guard: only flag a conflict when inference resolves
            # *unambiguously* to a different mode. An ambiguous inference (the
            # user already disambiguated by setting met_mode) is not a conflict.
            try:
                _inferred_mode = infer_met_mode(set(kwargs.keys()))
            except ValueError:
                _inferred_mode = _met_mode_explicit
            if _inferred_mode != "delta" and _inferred_mode != _met_mode_explicit:
                raise ValueError(
                    f"met_mode={_met_mode_explicit!r} conflicts with parameter "
                    f"keys that imply met_mode={_inferred_mode!r}. Either remove "
                    f"the conflicting parameters or set met_mode={_inferred_mode!r} "
                    f"explicitly."
                )
            self.met_mode = _met_mode_explicit
        elif _evolving_met and _chem_evol:
            raise ValueError(
                "chem_evol and evolving_metallicity are mutually exclusive. "
                "chem_evol derives Z(t) from SFH; evolving_metallicity uses "
                "a linear Z(t) ramp with met_logzsol_0/met_logzsol_final."
            )
        elif _evolving_met:
            self.met_mode = "ramp"
        elif _chem_evol:
            self.met_mode = "chem_evol"
        else:
            self.met_mode = infer_met_mode(set(kwargs.keys()))

        # Backward-compat properties for sed_model / pipeline
        self.evolving_metallicity = self.met_mode == "ramp"
        self.chem_evol = self.met_mode == "chem_evol"

        self.alpha_fe_evolving = kwargs.pop("alpha_fe_evolving", False)
        self.met_interp = kwargs.pop("met_interp", "smooth")

        # lgmet_scatter was captured and validated at __init__ start for the
        # registration seam fix (#2255). Store it here for SEDModel to access
        # as self.lgmet_scatter (used as fallback when params dict has no
        # met_logzsol_scatter entry).
        lgmet_scatter_value = (
            self._lgmet_scatter_for_fix if self._lgmet_scatter_for_fix is not None else 0.1
        )
        self.lgmet_scatter = float(lgmet_scatter_value)

    @staticmethod
    def _default_cloudy_grid(isochrone_tag: str | None = None) -> str | None:
        """Auto-resolve the default CLOUDY grid (#2426).

        Parameters
        ----------
        isochrone_tag : str or None
            The building SSP's isochrone tag (:func:`_neb_isochrone_tag_from_ssp`),
            or ``None`` when unavailable -- a directly-constructed ``Parameters``
            (the flat-kwarg escape hatch) has no SSP to read at all, so this
            call carries no signal either way.

        Returns
        -------
        str or None
            The resolved grid path, or ``None`` when no ``cloudy_grid_*.h5``
            is reachable (wheel installs, grid not generated) so the caller
            raises the listing error instead.

        Notes
        -----
        **JIT-compatible**: not applicable -- composition-time only.

        Resolution order:

        1. ``isochrone_tag`` given and a ``cloudy_grid_<tag>.h5`` exists:
           use it. The common, silent-success case.
        2. ``isochrone_tag`` given, no match, and it is the ONLY grid
           present: use it anyway (nothing else to try), warning that the
           isochrones differ
           (:class:`~tengri.config.exceptions.CloudyGridIsochroneMismatchWarning`).
        3. ``isochrone_tag`` given, no match, and SEVERAL grids are present:
           refuse -- silently picking among several wrong candidates is the
           #2426 defect, not a fallback worth having.
        4. ``isochrone_tag`` is ``None``: preserve the pre-#2426 default
           (prefer ``cloudy_grid_mist.h5``, else the first grid found) --
           there is no SSP signal to reason a mismatch from, so this path
           does not newly refuse.

        ``_wd`` (dust-depletion) variants are excluded from every auto-selected
        candidate list: ``scripts/convert_fsps_cloudy_grid.py --dust WD`` is an
        explicit opt-in to a different nebular dust-grain physics, orthogonal to
        isochrone choice, and never the unspoken default. Pass an explicit
        ``grid=`` for one.
        """
        from tengri._data_setup import data_dirs

        searched = data_dirs()
        seen: set[str] = set()
        grids = [
            g
            for d in searched
            for g in sorted(d.glob("cloudy_grid_*.h5"))
            if not (g.name in seen or seen.add(g.name)) and not g.stem.endswith("_wd")
        ]
        if not grids:
            return None

        if isochrone_tag is not None:
            matches = [g for g in grids if g.stem == f"cloudy_grid_{isochrone_tag}"]
            if matches:
                return str(matches[0])
            if len(grids) == 1:
                import warnings

                from tengri.config.exceptions import CloudyGridIsochroneMismatchWarning

                found_tag = grids[0].stem.removeprefix("cloudy_grid_")
                warnings.warn(
                    f"No cloudy_grid_{isochrone_tag}.h5 matches the SSP's isochrone "
                    f"({isochrone_tag!r}); falling back to the only grid present, "
                    f"{grids[0]} (isochrone {found_tag!r}). Generate a matching grid "
                    f"with scripts/convert_fsps_cloudy_grid.py --isoc {isochrone_tag}, "
                    f"or pass neb={{'type': 'cloudy', 'grid': ...}} explicitly.",
                    CloudyGridIsochroneMismatchWarning,
                    stacklevel=4,
                )
                return str(grids[0])
            names = ", ".join(str(g) for g in grids)
            raise ValueError(
                f"No CLOUDY grid matches the SSP's isochrone ({isochrone_tag!r}), and "
                f"{len(grids)} grids are present, so which one to use is ambiguous: "
                f"{names}. Pass neb={{'type': 'cloudy', 'grid': 'data/cloudy_grid_"
                f"{isochrone_tag}.h5'}} after generating it with "
                f"scripts/convert_fsps_cloudy_grid.py --isoc {isochrone_tag}, or name "
                f"one of the grids above explicitly."
            )

        # No SSP isochrone signal at all: the pre-#2426 default.
        preferred = [g for g in grids if g.stem == "cloudy_grid_mist"]
        return str(preferred[0] if preferred else grids[0])

    @staticmethod
    def _raise_missing_grid_path():
        """Raise ValueError listing available CLOUDY grids."""
        from tengri._data_setup import data_dirs

        # Repo-level data/: where convert_fsps_cloudy_grid.py writes grids.
        # (An earlier revision listed the packaged src/tengri/data/ directory,
        # which never contains CLOUDY grids, so the listing was always empty.)
        # Listing every searched directory keeps the message honest for users
        # whose grids live under $TENGRI_DATA_DIR (#1431).
        searched = data_dirs()
        seen: set[str] = set()
        grids = [
            g
            for d in searched
            for g in sorted(d.glob("cloudy_grid_*.h5"))
            if not (g.name in seen or seen.add(g.name))
        ]
        # Full paths, not bare names: with several search directories, a bare
        # name no longer says which one the grid came from.
        grid_list = "\n".join(f"  {g}" for g in grids) if grids else "  (none found)"
        where = ", ".join(str(d) for d in searched[:3])
        raise ValueError(
            f"The CLOUDY nebular backend needs a grid file. Pass one via "
            f"neb={{'type': 'cloudy', 'grid': 'data/cloudy_grid_<iso>.h5'}} "
            f"(or the flat kwarg cloudy_grid_path=...). "
            f"Searched {where} (and further ancestors); set $TENGRI_DATA_DIR to "
            f"point elsewhere. Available grids:\n{grid_list}\n"
            f"Generate them with scripts/convert_fsps_cloudy_grid.py, and "
            f"match the grid isochrone to your SSP for consistency."
        )

    @staticmethod
    def _resolve_sfh_type(raw_sfh_type, explicit_stochastic, detected_models=None):
        """Determine mean_sfh_type from user inputs.

        Priority:
        1. Explicit ``mean_sfh_type`` kwarg (highest)
        2. Auto-detected from parameter name prefixes
        3. ``stochastic`` kwarg (adds/removes "field")
        4. No type and no ``sfh_*`` names: raises, no model is assumed
        """
        if detected_models is None:
            detected_models = set()

        if raw_sfh_type is not None:
            result = [raw_sfh_type] if isinstance(raw_sfh_type, str) else list(raw_sfh_type)

            # Honor stochastic kwarg
            if explicit_stochastic is True and "field" not in result:
                result.append("field")
            elif explicit_stochastic is False and "field" in result:
                result = [s for s in result if s != "field"]

            return result

        # ``stochastic`` adds or removes the field; it does not name a mean history.
        from tengri.parameters.groups import _valid_sfh_types

        return require_model(
            None,
            "star formation history",
            "mean_sfh_type=...",
            sorted(_valid_sfh_types()),
            "tengri.list_sfh_models()",
        )

    def _selected_grid_components(self) -> list[tuple[str, str]]:
        """``(selector, name)`` pairs for the template-backed components in play.

        Returns
        -------
        list of (str, str)
            Selectors spelled as in the build grammar, e.g.
            ``[("dust.emission", "themis")]``. AGN blocks are excluded: they are
            checked by ``validate_block_recipe``, which carries the extra
            AGN-only rules and its own message framing.

        Notes
        -----
        **JIT-compatible**: not applicable -- composition-time only.
        """
        selected: list[tuple[str, str]] = []
        dust_em = getattr(self, "dust_emission", None)
        if isinstance(dust_em, str):
            # Pass the selected name through verbatim. The registry carries
            # every selectable spelling, including aliases, so no normalization
            # happens here: an earlier draft stripped a "_tabulated" suffix
            # and thereby missed "draine_li2007" entirely.
            selected.append(("dust.emission", dust_em))
        # ("neb", <mode>) (#2460): "off"/"ssp"/"cue" have no GRID_SUPPORT
        # entry and check_grid_support silently skips them, so this need not
        # filter by mode itself.
        neb = getattr(self, "neb", None)
        if isinstance(neb, str):
            selected.append(("neb", neb))
        # WG00 attenuation is a template-backed screen (#2862): its tau_v axis is
        # clipped onto the stored grid, so a prior past it warns here.
        if getattr(self, "dust_model", None) == "wg00":
            selected.append(("dust.attenuation", "wg00"))
        # The shock library's velocity, density, B and metallicity axes are clipped too.
        if getattr(self, "shock", False):
            selected.append(("shock", self.shock_model))
        # A self-contained AGN model; "composable" has no entry of its own.
        agn_model = getattr(self, "agn_model", None)
        if isinstance(agn_model, str):
            selected.append(("agn", agn_model))
        return selected

    def _provenance_label(
        self, name: str, provenance: dict[str, str], tags: dict[str, str]
    ) -> str:
        """The Source column text for one parameter in :meth:`summary`.

        A parameter resolved to a backend's grid support reads
        ``[resolved to <backend> grid: lo..hi]`` (#2626), so the printed prior
        shows the range the backend evaluates, not the declaration it replaced.

        Parameters
        ----------
        name : str
            Parameter name.
        provenance : dict of str to str
            Resolution tag per parameter.
        tags : dict of str to str
            Tag text per resolution tag.

        Returns
        -------
        str
            The label for the Source column.

        Notes
        -----
        **JIT-compatible**: not applicable -- display only.
        """
        resolution = (getattr(self, "_grid_resolution", None) or {}).get(name)
        if resolution is not None:
            return f"[resolved to {resolution}]"
        return tags.get(provenance.get(name, "registry_default"), "")

    def _warn_on_grid_overhang(
        self, param_support: dict[str, tuple[float, float]], *, grammar_validated: bool = False
    ) -> None:
        """Refuse or warn about a reachable range that overhangs the grid consuming it.

        Parameters
        ----------
        param_support : dict of str to (float, float)
            ``{param_name: (lo, hi)}`` each parameter can actually take.
        grammar_validated : bool, optional
            ``True`` when :func:`~tengri.parameters.groups.parse_groups` built
            this spec. It has already resolved declaration-sourced free priors
            and refused explicit overhang with the provenance it holds, so this
            method only warns. A direct flat ``Parameters(...)`` build has no
            such pass, so an explicit ``Fixed`` or ``Uniform`` that overhangs is
            refused here, from ``_flat_provenance``.

        Raises
        ------
        ParameterError
            For a direct flat build whose explicit value or prior lies outside a
            non-extrapolating component's grid (#2626), or that leaves a parameter
            free on a grid holding one value of it.

        Notes
        -----
        **JIT-compatible**: not applicable -- composition-time only.

        Covers every template-backed component except the AGN blocks, whose
        equivalent check lives in ``validate_block_recipe`` (#1586).
        """
        import warnings

        from tengri.components.grid_support import (
            EXTRAPOLATING_SUPPORT,
            check_grid_support,
            grid_refusal_message,
            support_shift,
        )
        from tengri.config.exceptions import GridSupportWarning, ParameterError

        settings = {"cue_nitrogen": self.cue_nitrogen}
        findings = check_grid_support(self._selected_grid_components(), param_support, settings)
        for selector, name, pname, detail, (g_lo, g_hi) in findings:
            explicit = self._flat_provenance.get(pname) in ("user_fixed", "user_prior")
            # A grid holding one value cannot serve a free parameter, declared or explicit.
            if (
                not grammar_validated
                and (explicit or g_lo == g_hi)
                and (selector, name) not in EXTRAPOLATING_SUPPORT
            ):
                raise ParameterError(
                    grid_refusal_message(selector, name, pname, detail, (g_lo, g_hi))
                )
            if (selector, name) in EXTRAPOLATING_SUPPORT:
                # No jnp.clip here (a smooth emulator, not a grid): the SED is
                # NOT bit-identical and the gradient is NOT exactly zero past
                # the trained footprint, so the grid-clip framing below would
                # be a false claim for this (selector, name).
                consequence = (
                    "The prediction there is live but untrustworthy -- it is "
                    "extrapolating past where the model was validated."
                )
                s_lo, s_hi = support_shift(selector, name, pname, param_support, settings)
                remedy = f"Narrow {pname} to [{g_lo - s_lo:g}, {g_hi - s_hi:g}]."
            else:
                consequence = (
                    "The SED there is bit-identical to the edge node and the "
                    "gradient is exactly zero, so a fit cannot move it."
                )
                remedy = (
                    f"Narrow {pname} to [{g_lo:g}, {g_hi:g}], or select a "
                    f"{selector} component with no template grid."
                )
            warnings.warn(
                f"{selector}={name!r}: {pname}: {detail}. {consequence} {remedy}",
                GridSupportWarning,
                stacklevel=3,
            )

    def _effective_distributions(self) -> dict[str, Distribution]:
        """The distributions with every tied target carrying its source's."""
        ties: dict[str, Distribution] = {}
        for target, source in self._mirrors.items():
            if source not in self._distributions:
                raise ParameterError(
                    f"Parameter '{target}' is tied to '{source}', "
                    f"but '{source}' is not a parameter of this model. "
                    f"Tie to another parameter or give it a prior."
                )
            ties[target] = self._distributions[source]
        return {**self._distributions, **ties}

    def _validate_bounds(self):
        """Check that distribution bounds respect physical constraints."""
        for name, dist in self._effective_distributions().items():
            if dist.is_fixed:
                lo = hi = dist.bounds[0]
            else:
                lo, hi = dist.bounds

            desc, check_fn, err_msg = self._param_registry[name]
            if not check_fn(lo, hi):
                raise ValueError(
                    f"Parameter '{name}' ({desc}): bounds ({lo}, {hi}) "
                    f"violate physical constraint: {err_msg}"
                )
        self._validate_orderings()
        self._validate_sfr_pole()

    #: Pairs that must stay ordered ``greater > lesser`` in LOOKBACK time, with the
    #: physical reason. ``bound_check`` above is strictly per-parameter and cannot
    #: express this, which is why an inverted pair passed validation and produced a
    #: silent zero-mass galaxy (#1277).
    _ORDERED_PAIRS: tuple[tuple[str, str, str], ...] = (
        (
            "sfh_const_start_gyr",
            "sfh_const_end_gyr",
            "star formation cannot stop before it starts: 'start_gyr' is the lookback "
            "to SF ONSET and 'end_gyr' the lookback to SF CESSATION, so start_gyr must "
            "be the LARGER number. The names read backwards on purpose (they are "
            "chronological, the axis is lookback), which is exactly why this is easy "
            "to invert by accident",
        ),
        (
            "sfh_dpl_lookback_age_gyr",
            "sfh_dpl_lookback_end_gyr",
            "star formation cannot stop before it starts: 'age_gyr' is the lookback "
            "to the OLDER truncation (SF onset) and 'end_gyr' the lookback to the "
            "YOUNGER truncation (SF cessation), so age_gyr must be the LARGER "
            "number, same convention as sfh_const_start_gyr/sfh_const_end_gyr "
            "(#2247)",
        ),
        (
            "sfh_trunc_exp_age_gyr",
            "sfh_trunc_exp_end_gyr",
            "star formation cannot stop before it starts: 'age_gyr' is the lookback "
            "time of formation (SF onset) and 'end_gyr' the lookback at which SF "
            "ceases, so age_gyr must be the LARGER number, same convention as "
            "sfh_const_start_gyr/sfh_const_end_gyr (#2247)",
        ),
    )

    def _validate_orderings(self):
        """Reject parameter pairs whose ordering is physically contradictory.

        An inverted ``const`` window makes the top-hat empty, so the requested
        ``log_total_mass`` is silently discarded and the galaxy has zero flux: and
        because the shape is identically zero, the gradient w.r.t. both bounds is
        zero too, giving a gradient sampler an absorbing basin with no way out
        (#1277). Free priors are rejected when their supports *overlap*, since an
        overlap means the sampler can reach the dead region: measured at 21.8 % of
        prior draws for ``start_frac=Uniform(0.0362663, 0.725327)``, ``end_gyr=Uniform(0, 5)``.
        """
        dists = self._effective_distributions()
        for greater, lesser, reason in self._ORDERED_PAIRS:
            if greater not in dists or lesser not in dists:
                continue
            # Lowest value ``greater`` can reach vs highest ``lesser`` can reach:
            # the only pair that can violate the ordering. ``bounds`` is a 1-tuple
            # for Fixed and (lo, hi) for a prior, so [0]/[-1] covers both.
            g_lo = dists[greater].bounds[0]
            l_hi = dists[lesser].bounds[-1]
            if g_lo > l_hi:
                continue  # every reachable pair is correctly ordered
            both_fixed = dists[greater].is_fixed and dists[lesser].is_fixed
            if both_fixed:
                raise ValueError(
                    f"'{greater}' ({g_lo}) must be greater than '{lesser}' ({l_hi}): {reason}."
                )
            raise ValueError(
                f"The priors on '{greater}' (reaching down to {g_lo}) and '{lesser}' "
                f"(reaching up to {l_hi}) overlap, so the sampler can reach "
                f"{greater} <= {lesser}, where {reason}. That region returns a "
                "zero-mass galaxy with an exactly-zero gradient, which a gradient-based "
                f"sampler cannot escape. Give them non-overlapping supports (raise the "
                f"lower bound of '{greater}' above the upper bound of '{lesser}', or "
                "lower the latter), or fix one of them."
            )

    #: The current-episode sSFR form (#3177): ``psi_S = 10**log_ssfr`` [yr^-1] and the
    #: episode duration, whose product must stay below the pole at 1.
    _SSFR_POLE_PARAMS = ("sfh_recent_ssfr_log_ssfr", "sfh_recent_ssfr_timescale_myr")

    def _validate_sfr_pole(self):
        """Refuse a ``recent_ssfr`` prior that can reach the sSFR pole (#3177).

        The joint upper bound ``10**hi(log_ssfr) * hi(timescale) * 1e6`` is taken
        from the declared or user-given bounds: a ``Fixed`` value is its own bound,
        a prior contributes its upper edge. The check itself is
        :func:`~tengri.components.stellar.sfh.check_specific_sfr_pole`; a violation
        is re-raised as :exc:`ParameterError` so it reads like the other build
        refusals.
        """
        from tengri.components.stellar.sfh import check_specific_sfr_pole

        dists = self._effective_distributions()
        ssfr_name, dt_name = self._SSFR_POLE_PARAMS
        if ssfr_name not in dists or dt_name not in dists:
            return
        log_hi = dists[ssfr_name].bounds[-1]
        dt_hi_yr = dists[dt_name].bounds[-1] * 1e6
        try:
            check_specific_sfr_pole(log_hi, dt_hi_yr)
        except ValueError as exc:
            product = 10.0**log_hi * dt_hi_yr
            # psi_S * dt < 1 needs log10 psi_S < -log10(dt) and dt < 10**-log10(psi_S).
            max_log_ssfr = -math.log10(dt_hi_yr)
            max_dt_myr = 10.0 ** (-log_hi) / 1e6
            raise ParameterError(
                f"the joint prior box reaches the sSFR pole psi_S*dt = 1: "
                f"{ssfr_name} upper bound {log_hi:g} with {dt_name} upper bound "
                f"{dt_hi_yr / 1e6:g} Myr gives psi_S*dt = {product:.3g} >= 1 (the episode "
                f"would need more than the total formed mass). Narrow {ssfr_name} to below "
                f"{max_log_ssfr:.3g}, or {dt_name} to below {max_dt_myr:.3g} Myr."
            ) from exc

    # ── Properties ────────────────────────────────────────────────────

    @property
    def stochastic(self) -> bool:
        """Whether the model includes a GP field component.

        Returns
        -------
        bool
            True if 'field' is in mean_sfh_type, False otherwise.
        """
        return "field" in self._mean_sfh_type

    @property
    def n_grid(self) -> int:
        """GP grid size (only relevant when stochastic=True).

        Returns
        -------
        int
            Number of latent dimensions for stochastic SFH field.
        """
        return self._n_grid

    @property
    def mean_sfh_type(self) -> list[str]:
        """SFH model type(s) as a list of strings.

        Returns
        -------
        list[str]
            Normalized, sorted list of active SFH model names
            (e.g., ['dpl', 'field']).
        """
        return list(self._mean_sfh_type)

    @property
    def all_params(self) -> list[str]:
        """All parameter names (sorted, excludes settings).

        Returns
        -------
        list[str]
            Sorted list of all fittable and fixed parameters
            (free_params + fixed_params).
        """
        return sorted(self._distributions.keys())

    def _settle_screened_ir_frac(self) -> None:
        """Refuse a caller-set fracAGN beside a screened AGN; fix a default-freed one at 0.0.

        Raises
        ------
        ConfigError
            If the caller set ``agn_ir_frac``: Fixed above 0, a prior other than its declared
            one, or ``FREE`` written by name.

        Warns
        -----
        AdvisoryWarning
            If ``agn_ir_frac`` is free only through its declared prior because nothing named
            it (a flat spec that leaves it out, an ``all_params: FREE`` wildcard); it is fixed
            at 0.0.
        """
        dist = self._effective_distributions().get("agn_ir_frac")
        if dist is None:
            return
        if dist.is_fixed:
            if float(dist.value) > 0.0:
                raise ConfigError(screened_fracagn_message(self.agn_norm, self.dust_agn_screen))
            return
        default = self._defaults.get("agn_ir_frac")
        same_as_declared = (
            default is not None
            and not default.is_fixed
            and type(dist) is type(default)
            and tuple(dist.bounds) == tuple(default.bounds)
        )
        named = "agn_ir_frac" in self._user_provided and "agn_ir_frac" not in self._wildcard_freed
        if named or not same_as_declared:
            raise ConfigError(screened_fracagn_message(self.agn_norm, self.dust_agn_screen))
        warnings.warn(
            f"agn_ir_frac is free only through its declared prior, but dust_agn_screen="
            f"{self.dust_agn_screen!r} puts the AGN before the dust, so the fracAGN coupling "
            "has no absorbed power to read and agn_ir_frac would change nothing. It is fixed "
            "at 0.0 and dropped from the free parameters. To keep the coupling, drop the screen "
            "(dust_attenuation={'agn_screen': 'none'}); to state the torus, use agn_torus_frac.",
            AdvisoryWarning,
            stacklevel=3,
        )
        self._distributions["agn_ir_frac"] = Fixed(0.0)

    @property
    def free_params(self) -> list[str]:
        """Names of free (non-fixed) parameters.

        Returns
        -------
        list[str]
            Sorted list of parameter names that are not fixed
            (vary during sampling and inference).
        """
        return sorted(k for k, d in self._distributions.items() if not d.is_fixed)

    @property
    def fixed_params(self) -> list[str]:
        """Names of fixed parameters.

        Returns
        -------
        list[str]
            Sorted list of parameter names with constant values
            (not varied during sampling or inference).
        """
        return sorted(k for k, d in self._distributions.items() if d.is_fixed)

    @property
    def n_free(self) -> int:
        """Number of free parameters (excludes sfh_field_xi).

        Returns
        -------
        int
            Count of all non-fixed parameters available for inference.
        """
        return len(self.free_params)

    @property
    def n_latent(self) -> int:
        """Flattened dimensionality of all free parameters.

        Sum of each free parameter's flattened size, including vector latents
        (e.g., sfh_field_xi). This is the true sampled dimension for MCMC/VI
        (what samplers actually see), as opposed to n_free which counts named
        parameters only.

        Returns
        -------
        int
            Flattened size of the free-parameter pytree. Equals n_free for
            scalar-only specs; exceeds n_free when vector latents are present
            (e.g., stochastic SFH fields).
        """
        import numpy as np

        get_shape = getattr(self, "param_init_shape", lambda _n: ())
        total = 0
        for name in self.free_params:
            shape = get_shape(name)
            total += int(np.prod(shape)) if shape else 1
        if self.stochastic:
            psd_shape = getattr(self, "psd_xi_init_shape", None) or (self.n_grid,)
            if callable(psd_shape):
                psd_shape = psd_shape()
            total += int(np.prod(psd_shape))
        return total

    @property
    def valid_param_names(self) -> frozenset:
        """Set of valid parameter names for this model configuration.

        Returns
        -------
        frozenset
            Immutable set of all parameter names allowed for this configuration,
            excluding settings and model configuration keys.
        """
        return self._valid_param_names

    @property
    def mirrors(self) -> dict[str, str]:
        """Parameter mirrors: {target_name: source_name}.

        Returns
        -------
        dict[str, str]
            Mapping of tied parameter names to their source parameters.
            When resolved, the target takes the value of the source.
        """
        return dict(self._mirrors)

    def untied(self) -> Parameters:
        """A copy in which every tied parameter carries its source's distribution.

        A tie ``target="source"`` is stored as a ``Fixed(0.0)`` placeholder plus an
        entry in :attr:`mirrors`, so a build-time read of the spec (fixed values,
        free sets, table axes) sees the placeholder, not the tied value. This
        returns a shallow copy whose ``_distributions`` maps every tie target to
        the source's distribution and whose ``_mirrors`` is empty; the original
        is unchanged. A target whose source is free is free with the source's
        prior; a target whose source is Fixed is Fixed at that value. Ties are
        direct only (chains are refused at construction), so one lookup per
        target suffices.

        Returns
        -------
        Parameters
            ``self`` when there are no ties; otherwise the untied copy.
        """
        if not self._mirrors:
            return self
        new_spec = copy.copy(self)
        object.__setattr__(new_spec, "_distributions", self._effective_distributions())
        object.__setattr__(new_spec, "_mirrors", {})
        return new_spec

    # ── Public API ────────────────────────────────────────────────────

    def to_groups(self) -> dict:
        """Convert this Parameters to nested-dict form.

        Inverts :func:`tengri.parse_groups` by reconstructing the nested-dict
        structure that would reproduce this Parameters when re-parsed. Uses
        provenance metadata to collapse wildcard-expanded parameters and
        preserve explicit overrides.

        Returns
        -------
        dict
            Nested-dict suitable for re-passing to
            ``tengri.parse_groups(**result)`` or ``SEDModel.build(ssp, **result)``.

        See Also
        --------
        tengri.parse_groups : The inverse operation.
        tengri.SEDModel.build : End-to-end model construction from nested dicts.

        Notes
        -----
        **Provenance-aware collapsing**: If this Parameters was built via
        ``parse_groups``, provenance tags are used to collapse parameters that
        shared the same wildcard marker (``FREE`` or ``Fixed(DEFAULT)``) back
        into a single wildcard entry, with explicit overrides listed
        separately.

        **Wildcard emission convention**: per-parameter entries are emitted
        first, then the wildcard LAST. It is spelled ``'all_params'`` when it
        is the group's only parameter directive, and ``'other_params'`` when
        explicit per-param entries coexist beside it -- reading as "the
        others" after the named overrides. Both spellings are exact synonyms
        on input; this only governs which spelling and position ``to_groups``
        produces.

        **Flat-built fallback**: If this Parameters was built via flat-kwarg
        ``Parameters(...)``, parameters are listed explicitly (no wildcard).

        **Untouched defaults that act by being declared** (the metallicity
        scatter, ``dust_log_L_ir``, the attenuation-curve shapes) are left out
        unless this Parameters declares them: writing one out would switch its
        effect on in the rebuilt model.

        **Roundtrip guarantee**: The output dict, when passed to
        ``parse_groups(**output)``, produces a Parameters with identical
        free/fixed partitions and distributions, *and* identical structural
        settings: including every group's ``type``.

        Examples
        --------
        A bare ``'all_params': Fixed(DEFAULT)`` genuinely collapses to the
        sole-directive spelling. (``'all_params': FREE`` on a bare ``sfh``
        group would not collapse this cleanly: ``groups["sfh"]`` would list its
        met_* parameters explicitly instead.)

        >>> from tengri import parse_groups, Fixed, DEFAULT
        >>> spec = parse_groups(
        ...     sfh={"type": "dpl", "all_params": Fixed(DEFAULT)},
        ...     redshift=Fixed(0.05),
        ... )
        >>> groups = spec.to_groups()
        >>> groups["sfh"] == {"type": "dpl", "all_params": Fixed(DEFAULT)}  # sole directive
        True
        >>> roundtripped = parse_groups(**groups)
        >>> spec.free_params == roundtripped.free_params
        True
        """
        from tengri.parameters.groups import parameters_to_groups

        return parameters_to_groups(self)

    @property
    def agn_disc_oa_at_default(self) -> bool:
        """Whether the AGN disc stays at its own default opening angle.

        True when nobody gave ``agn_oa_deg`` and the disc's default differs from the torus's.
        A copy of this spec that carries another ``agn_oa_deg`` gives the angle, so it is
        False there.
        """
        kept = self._agn_oa_not_given
        return kept is not None and self._distributions.get("agn_oa_deg") is kept

    def with_params(self, **kwargs) -> Parameters:
        """Return a new Parameters with additional parameters merged in.

        Creates an independent copy of this Parameters with extra parameters
        added (usually observation-level parameters like calibration or noise).
        User-defined parameters take precedence; if a name already exists in
        this spec, the new value is silently skipped (user intent is preserved).

        Typically used internally by ``SEDModel`` to auto-inject noise and
        calibration parameters into the specification.

        Parameters
        ----------
        **kwargs
            Parameter name → Distribution (or scalar/tuple shorthand).
            Only params not already explicitly provided by the user are added.

        Returns
        -------
        Parameters
            New instance with merged parameters. The original is not modified
            (immutable pattern).

        Notes
        -----
        **Immutability**: The original Parameters object is never modified.

        **Parameter priority**: User-provided parameters (via __init__) take
        absolute precedence. Auto-merged parameters are added only if their
        name is not in the user-provided set.

        Examples
        --------
        >>> from tengri import Parameters, Uniform
        >>> spec = Parameters(mean_sfh_type="dpl", redshift=0.1)
        >>> # Merge in observation-level calibration parameters
        >>> spec_aug = spec.with_params(
        ...     cal_offset_aper=Uniform(-0.1, 0.1),
        ...     noise_frac=Uniform(0, 0.05),
        ... )
        >>> print(sorted(set(spec_aug.all_params) - set(spec.all_params)))
        ['cal_offset_aper', 'noise_frac']
        """
        if not kwargs:
            return self

        new_spec = copy.copy(self)
        # Deep-copy mutable internals so the original is untouched
        new_distributions = dict(self._distributions)
        new_registry = dict(self._param_registry)
        new_defaults = dict(self._defaults)

        merged_provenance = dict(self._flat_provenance)
        for name, val in kwargs.items():
            if name in self._user_provided:
                # User explicitly set this param: their definition wins
                continue
            dist = resolve_shorthand(val)
            new_distributions[name] = dist
            new_registry[name] = (
                f"Auto-merged from Observation ({name})",
                lambda lo, hi: True,
                "",
            )
            new_defaults[name] = dist
            merged_provenance[name] = "user_fixed" if dist.is_fixed else "user_prior"

        object.__setattr__(new_spec, "_distributions", new_distributions)
        object.__setattr__(new_spec, "_param_registry", new_registry)
        object.__setattr__(new_spec, "_defaults", new_defaults)
        object.__setattr__(
            new_spec,
            "_valid_param_names",
            frozenset(new_registry.keys()),
        )
        # Preserve user_provided set: auto-merged params are NOT user-provided
        object.__setattr__(new_spec, "_user_provided", self._user_provided)
        object.__setattr__(new_spec, "_wildcard_freed", self._wildcard_freed)
        object.__setattr__(new_spec, "_flat_provenance", types.MappingProxyType(merged_provenance))
        return new_spec

    def resolve_mirrors(self, params: dict) -> dict:
        """Copy mirrored parameter values from source to target.

        For each mirror ``target → source``, copies the sampled source value
        to the target parameter. Used after sampling to ensure tied parameters
        have identical values. Returns a new dict (immutable pattern).

        Parameters
        ----------
        params : dict[str, ndarray]
            Parameter name → sampled value. Must include all source parameters.

        Returns
        -------
        dict[str, ndarray]
            New dict with mirrored values filled in. For each target, the
            sampled value of the source parameter is assigned. Non-mirrored
            parameters are unchanged.

        Notes
        -----
        **Parameter tying**: Mirrors are specified in __init__ by passing
        a source parameter name as a string instead of a distribution::

            Parameters(
                neb_logZ_gas="met_logzsol",  # Gas Z tied to stellar Z
                ...
            )

        Examples
        --------
        >>> from tengri import Parameters
        >>> spec = Parameters(  # doctest: +SKIP
        ...     mean_sfh_type="dpl",
        ...     met_logzsol=(-2, 0.5),
        ...     neb_logZ_gas="met_logzsol",  # Mirror: neb → met
        ... )
        >>> params = {"met_logzsol": -0.3, "neb_logZ_gas": 0.0}  # doctest: +SKIP
        >>> resolved = spec.resolve_mirrors(params)  # doctest: +SKIP
        >>> print(resolved["neb_logZ_gas"])  # doctest: +SKIP
        -0.3
        """
        if not self._mirrors:
            return params
        out = dict(params)
        for target, source in self._mirrors.items():
            out[target] = out[source]
        return out

    def get_distribution(self, name: str) -> Distribution:
        """Get the prior distribution object for a parameter.

        Parameters
        ----------
        name : str
            Parameter name.

        Returns
        -------
        Distribution
            The prior distribution object (Uniform, Gaussian, LogUniform, etc.)
            or Fixed for non-free parameters.

        Raises
        ------
        KeyError
            If parameter name is not valid for this model configuration.

        Notes
        -----
        For fixed parameters, the returned Distribution has ``is_fixed=True``.
        A tied parameter (:attr:`mirrors`) returns its source's distribution.
        For free parameters, the returned Distribution is one of Uniform,
        Gaussian, LogUniform, LogNormal, StudentT, or other prior types.

        Examples
        --------
        >>> from tengri import Parameters, Uniform
        >>> spec = Parameters(
        ...     mean_sfh_type="dpl",
        ...     dust_tau_bc=Uniform(0, 4),
        ...     redshift=0.1,
        ... )
        >>> prior = spec.get_distribution("dust_tau_bc")
        >>> print(prior)
        Uniform(0.0, 4.0)
        """
        if name not in self._distributions:
            raise KeyError(f"Unknown parameter '{name}'")
        return self._distributions[self._mirrors.get(name, name)]

    def get_fixed_values(self) -> dict[str, float]:
        """Extract all numeric fixed parameter values as a dict.

        Fixed (non-free) parameters are constants that do not vary during
        inference. This method returns only the numeric ones; categorical
        Fixed parameters (strings) are excluded.

        Parameters
        ----------
        None

        Returns
        -------
        dict[str, float]
            Mapping of numeric fixed parameter names to their constant values.
            String-valued Fixed parameters are not included because they cannot
            be represented as float.

        Notes
        -----
        A parameter tied to a Fixed source has the source's value; one tied to a
        free source is left out, because its value is sampled (:meth:`resolve_mirrors`).

        This is useful for freezing parameters before optimization, or for
        passing to upstream code that requires a flat parameter vector.

        Examples
        --------
        >>> from tengri import Parameters
        >>> spec = Parameters(
        ...     mean_sfh_type="dpl",
        ...     redshift=0.1,
        ...     dust_tau_bc=(0, 4),
        ... )
        >>> fixed = spec.get_fixed_values()
        >>> fixed["redshift"]
        0.1
        """
        result: dict[str, float] = {}
        for name in self._distributions:
            dist = self.get_distribution(name)
            if dist.is_fixed:
                v = dist.bounds[0]
                if v is not None:
                    result[name] = float(v)
        return result

    def is_fixed(self, name: str) -> bool:
        """Check whether a parameter is fixed (non-free).

        Parameters
        ----------
        name : str
            Parameter name (e.g., ``"redshift"``, ``"met_logzsol"``).

        Returns
        -------
        bool
            ``True`` if the parameter is fixed; ``False`` if free.

        Raises
        ------
        KeyError
            If the parameter name is not in the specification.

        Examples
        --------
        >>> from tengri import Parameters, Uniform, Fixed
        >>> spec = Parameters(
        ...     mean_sfh_type="dpl",
        ...     redshift=Fixed(0.1),
        ...     dust_tau_bc=Uniform(0, 4),
        ... )
        >>> spec.is_fixed("redshift")
        True
        >>> spec.is_fixed("dust_tau_bc")
        False
        """
        if name not in self._distributions:
            raise KeyError(f"Unknown parameter '{name}'")
        return self.get_distribution(name).is_fixed

    def fixed_value(self, name: str) -> float | str | None:
        """Get the fixed value of a parameter.

        Parameters
        ----------
        name : str
            Parameter name (e.g., ``"redshift"``).

        Returns
        -------
        float | str | None
            The fixed value. Numeric values are returned as float;
            string-valued enums as str; None if the parameter is not fixed
            or if the fixed value is None.

        Raises
        ------
        KeyError
            If the parameter name is not in the specification.
        ValueError
            If the parameter is not fixed.

        Examples
        --------
        >>> from tengri import Parameters, Fixed
        >>> spec = Parameters(mean_sfh_type="dpl", redshift=Fixed(0.1))
        >>> spec.fixed_value("redshift")
        0.1
        """
        if name not in self._distributions:
            raise KeyError(f"Unknown parameter '{name}'")
        dist = self.get_distribution(name)
        if not dist.is_fixed:
            raise ValueError(f"Parameter '{name}' is not fixed")
        v = dist.bounds[0]
        # Try to convert to float if numeric; return as-is if string or None
        try:
            return float(v)
        except (TypeError, ValueError):
            return v

    def merge_observation_params(self, **extra_params: Distribution) -> Parameters:
        """Return a copy augmented with extra observation-level parameters.

        Adds observation-level parameters such as emission-line amplitudes.

        Parameters
        ----------
        **extra_params : Distribution
            Mapping of parameter name → Distribution to add (e.g.,
            ``eline_EW_Halpha=Uniform(0, 1000)``).

        Returns
        -------
        Parameters
            New Parameters instance with ``extra_params`` included in
            ``free_params``. The original instance is not modified
            (immutable pattern).

        Notes
        -----
        This is distinct from ``with_params()`` in that all extra parameters
        are unconditionally added, whereas with_params() respects user-provided
        settings.

        Examples
        --------
        >>> from tengri import Parameters, Uniform
        >>> spec = Parameters(mean_sfh_type="dpl", redshift=0.1)
        >>> spec_aug = spec.merge_observation_params(
        ...     eline_EW_Halpha=Uniform(0, 1000),
        ...     eline_EW_OIII=Uniform(0, 500),
        ... )
        >>> print(spec_aug.n_free - spec.n_free)
        2
        """
        new_spec = copy.copy(self)
        new_distributions = {**self._distributions, **extra_params}
        merged_provenance = dict(self._flat_provenance)
        for name, dist in extra_params.items():
            merged_provenance[name] = "user_fixed" if dist.is_fixed else "user_prior"
        object.__setattr__(new_spec, "_distributions", new_distributions)
        new_valid_names = self._valid_param_names | frozenset(extra_params.keys())
        object.__setattr__(new_spec, "_valid_param_names", new_valid_names)
        object.__setattr__(new_spec, "_flat_provenance", types.MappingProxyType(merged_provenance))
        return new_spec

    def with_fixed_value(self, name: str, value: float) -> Parameters:
        """Return a copy in which the Fixed parameter ``name`` is pinned to ``value``.

        Parameters
        ----------
        name : str
            Name of a parameter that is currently Fixed.
        value : float
            The new constant.

        Returns
        -------
        Parameters
            New instance; the original is not modified. Unchanged (``self``)
            when ``value`` already equals the current constant, unless ``name`` is an
            ``agn_oa_deg`` nobody gave: pinning it gives it, so the disc leaves its own default.

        Raises
        ------
        ParameterError
            If ``name`` is unknown, is tied to another parameter, or is a free
            parameter (a free parameter has a prior, not a constant, so there is
            nothing to re-pin), or if an
            ``agn_oa_deg`` lies outside the library range of the blocks that read it.

        Notes
        -----
        Gives the same model at a different constant without touching the caller's spec
        (e.g. the ``Fitter``'s ``params_override={"redshift": z}``).
        **JIT-compatible**: build-time only.
        """
        if name not in self._distributions:
            raise ParameterError(f"Unknown parameter {name!r}.")
        if name in self.mirrors:
            source = self.mirrors[name]
            raise ParameterError(
                f"Parameter {name!r} is tied to {source!r} and always takes that value. Set "
                f"{source!r}, or build the model without the tie."
            )
        current = self._distributions[name]
        if not current.is_fixed:
            raise ParameterError(
                f"Parameter {name!r} is free; with_fixed_value re-pins a Fixed parameter only."
            )
        if name == "agn_oa_deg":
            from tengri.parameters.opening_angle import check_opening_prior

            check_opening_prior(self._opening_owner, Fixed(float(value)), self.agn_disc_block)
        # An angle nobody gave is not the same constant: the disc sits at its own default.
        not_given = name == "agn_oa_deg" and self.agn_disc_oa_at_default
        if (
            not not_given
            and current.bounds[0] is not None
            and float(current.bounds[0]) == float(value)
        ):
            return self
        if name == "redshift" and getattr(self, "_parse_inputs", None) is not None:
            return self._reparsed_at_fixed_redshift(float(value))
        new_spec = copy.copy(self)
        new_distributions = {**self._distributions, name: Fixed(float(value))}
        object.__setattr__(new_spec, "_distributions", new_distributions)
        return new_spec

    def _reparsed_at_fixed_redshift(self, value: float) -> Parameters:
        """Re-run the spec construction at ``redshift=Fixed(value)``.

        ``parse_groups`` derives quantities from the declared redshift at parse
        time (onset/age prior ceilings at ``age_at_z(z)``, nonparametric bin
        edges scaled to ``age(z)``), so re-pinning the constant alone would keep
        the first build's parameter space. The same inputs are re-parsed at the
        new redshift instead. Anything this spec carries that a fresh parse does
        not reproduce (parameters merged in after the parse, or priors replaced
        after it) is detected by re-parsing at the CURRENT redshift and carried
        over unchanged.
        """
        import warnings

        from tengri.parameters.groups import parse_groups

        inputs = dict(self._parse_inputs)
        cur = self._distributions["redshift"].bounds[0]
        # Warnings (free-redshift advisories, silently-fixed notices) were
        # already raised when the model was first built.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            at_cur = parse_groups(**{**inputs, "redshift": Fixed(float(cur))})
            fresh = parse_groups(**{**inputs, "redshift": Fixed(value)})
        # An angle given after the parse can equal the torus's default, which repr cannot tell
        # from an angle nobody gave.
        angle_given = at_cur.agn_disc_oa_at_default and not self.agn_disc_oa_at_default
        carried = {
            n: d
            for n, d in self._distributions.items()
            if n != "redshift"
            and (
                n not in at_cur._distributions
                or repr(at_cur._distributions[n]) != repr(d)
                or (n == "agn_oa_deg" and angle_given)
            )
        }
        return fresh.merge_observation_params(**carried) if carried else fresh

    def sample(self, key: jax.Array) -> dict[str, jnp.ndarray]:
        """Draw one random sample from free parameter prior distributions.

        Samples free parameters from their priors and (if stochastic) generates
        the latent field ξ ~ N(0,I). Fixed parameters are **not** included.
        Mirrors are resolved (target ← source value).

        A params dict carries free parameters only; fixed parameters
        are read from :meth:`get_fixed_values` or :attr:`Posterior.fixed_values`.

        Parameters
        ----------
        key : jax.Array (PRNGKey)
            Random key for sampling.

        Returns
        -------
        dict[str, ndarray]
            Free parameter name → sampled value. Sampled from their prior
            distributions. If stochastic, ``sfh_field_xi`` is an array of
            shape ``(n_grid,)``. Dictionary is immutable-ready (no direct
            mutation of values).

        Notes
        -----
        **JIT-compatible**: yes, safe to call inside :func:`jax.jit` on the
        key and parameters only (not on branching logic).

        **Stochastic SFH**: When the model includes a GP field, ``sfh_field_xi``
        is an independent N(0,1) vector of length n_grid. The SED model uses
        this to generate the stochastic log-SFR perturbations.

        Examples
        --------
        >>> import jax.random
        >>> from tengri import Parameters, Uniform, Fixed
        >>> spec = Parameters(
        ...     sfh_dpl_alpha=Uniform(0.5, 3.0),
        ...     sfh_dpl_beta=Uniform(0.5, 3.0),
        ...     redshift=Fixed(0.1),
        ... )
        >>> key = jax.random.PRNGKey(42)
        >>> samples = spec.sample(key)
        >>> {"sfh_dpl_alpha", "sfh_dpl_beta"} <= set(samples)
        True

        Per-parameter substreams
        ------------------------
        Each parameter is drawn from a substream derived from its **name**
        (``fold_in(key, crc32(name))``), not from its position in a
        ``jax.random.split``. This guarantees that a given parameter samples
        to the same value for a given ``key`` **regardless of which other
        parameters are free in the spec**.

        Without this, two specs sharing a free parameter but differing in
        their free-parameter set (e.g. one adds ``dust_emission`` →
        free ``dust_T``/``dust_beta_ir``) would split the key differently and
        draw the *shared* parameter to different values. crc32 (not the salted
        built-in ``hash``) keeps the mapping reproducible across processes.
        """
        params = {}
        # Only sample free parameters; fixed parameters are omitted.
        for name in sorted(self.free_params):
            subkey = jax.random.fold_in(key, _stable_param_seed(name))
            params[name] = self._distributions[name].sample(subkey)

        if self.stochastic:
            xi_key = jax.random.fold_in(key, _stable_param_seed("sfh_field_xi"))
            params["sfh_field_xi"] = jax.random.normal(xi_key, shape=(self._n_grid,))

        # A target tied to a Fixed parameter is itself fixed, so it is omitted too.
        return {**params, **{t: params[s] for t, s in self._mirrors.items() if s in params}}

    def sample_batch(self, key: jax.Array, n: int) -> dict[str, jnp.ndarray]:
        """Draw n random samples from all parameter prior distributions.

        Vectorized sampling via :func:`jax.vmap`. Each parameter becomes
        a batch of n independent samples.

        Parameters
        ----------
        key : jax.Array (PRNGKey)
            Random key for sampling.
        n : int
            Number of independent samples to draw.

        Returns
        -------
        dict[str, ndarray]
            Parameter name → array of samples. Each entry has shape:

            - ``(n,)`` for scalar parameters
            - ``(n, n_grid)`` for ``sfh_field_xi`` (stochastic SFH only)

        Notes
        -----
        **JIT-compatible**: yes.

        **Memory**: n=1000 draws of a 20-parameter stochastic model with the
        default n_grid=256 hold 1000 x (20 + 256) values, about 2.2 MB in
        float64.

        Examples
        --------
        >>> import jax.random
        >>> from tengri import Parameters, Uniform
        >>> spec = Parameters(
        ...     sfh_dpl_alpha=Uniform(0.5, 3.0),
        ...     dust_tau_bc=Uniform(0, 4),
        ... )
        >>> key = jax.random.PRNGKey(0)
        >>> batch = spec.sample_batch(key, n=100)
        >>> print(batch["sfh_dpl_alpha"].shape)
        (100,)
        """
        keys = jax.random.split(key, n)
        return jax.vmap(self.sample)(keys)

    def validate(self, params: dict[str, jnp.ndarray]) -> None:
        """Check that all parameter values respect their distribution bounds.

        Useful before inference or after optimization to ensure no parameter
        has drifted outside its valid range.

        Parameters
        ----------
        params : dict[str, ndarray or float or str]
            Parameter name → value (sampled or optimized).

        Returns
        -------
        None
            Returns nothing. Raises an exception if validation fails.

        Raises
        ------
        ValueError
            If any parameter is outside its bounds. Fixed parameters are
            always valid.

        Notes
        -----
        Missing parameters (not in dict) are silently ignored; this allows
        checking partial parameter sets.

        Examples
        --------
        >>> from tengri import Parameters, Uniform
        >>> spec = Parameters(mean_sfh_type="dpl", dust_tau_bc=Uniform(0, 4))
        >>> params_valid = {"dust_tau_bc": 2.0}
        >>> spec.validate(params_valid)  # OK
        >>> params_bad = {"dust_tau_bc": 5.0}
        >>> spec.validate(params_bad)  # Raises ValueError
        Traceback (most recent call last):
            ...
        ValueError: Parameter 'dust_tau_bc' = 5.0 is outside bounds [0.0, 4.0]
        """
        for name, dist in self._distributions.items():
            if name not in params:
                continue
            val = float(params[name])
            lo, hi = dist.bounds
            if not dist.is_fixed and not (lo <= val <= hi):
                raise ValueError(f"Parameter '{name}' = {val} is outside bounds [{lo}, {hi}]")

    def summary_str(self) -> str:
        """Return the summary as a string (e.g. for logging or tests)."""
        return self._build_summary_str()

    def summary(self) -> None:
        """Print a human-readable summary of the model configuration.

        Displays SFH type, enabled components (nebular, dust, AGN, etc.),
        dimensionality, and a table of all parameters grouped by category
        (free first, then fixed). Useful for printing model status before fitting.

        Use :meth:`summary_str` if you need the underlying string (e.g. for
        logging); :meth:`summary` itself prints and returns ``None``,
        matching the rest of the discovery API
        (:func:`tengri.summary`, :func:`tengri.help`, etc.).

        Parameters
        ----------
        None

        Returns
        -------
        None
            Output is printed to stdout.

        Notes
        -----
        Output includes:

        - SFH type and composition
        - Dimensions (n free, latent ξ, mirrored, fixed)
        - Enabled optional modules (nebular, dust_emission, AGN, etc.)
        - Tabular list of parameters with their distributions/values

        Examples
        --------
        >>> from tengri import Parameters, Uniform
        >>> spec = Parameters(
        ...     mean_sfh_type="dpl",
        ...     sfh_dpl_alpha=Uniform(0.5, 3),
        ...     dust_tau_bc=Uniform(0, 4),
        ... )
        >>> spec.summary()  # doctest: +ELLIPSIS
        Parameters  SFH: dpl
        ...
        """
        lines: list[str] = []
        sep = "─" * 66

        # Header
        sfh_label = "+".join(self._mean_sfh_type)
        lines.append(f"Parameters  SFH: {sfh_label}")
        lines.append(sep)

        # Dimensionality
        n_free = self.n_free
        n_mirror = len(self._mirrors)
        n_fixed = len(self.fixed_params) - n_mirror
        dim_parts = [f"{n_free} free"]
        if self.stochastic:
            dim_parts.append(f"+ {self._n_grid} latent (ξ)")
        if n_mirror:
            dim_parts.append(f"+ {n_mirror} mirrored")
        dim_parts.append(f"+ {n_fixed} fixed")
        lines.append(f"  Dimensions:  {', '.join(dim_parts)}")

        # Enabled modules
        modules: list[str] = []
        if self.nebular_mode != "off":
            modules.append(f"nebular={self.nebular_mode}")
        dust_em = getattr(self, "dust_emission", None)
        if dust_em:
            modules.append(f"dust_emission={dust_em}")
        agn = getattr(self, "agn_model", None)
        if agn:
            if agn == "composable":
                # Surface the composable block selectors + cross-block
                # normalization policy so the energy-balance choice is visible
                # in the model description (not buried in source).
                _blocks = [
                    f"disc={getattr(self, 'agn_disc_block', 'none')}",
                    f"torus={getattr(self, 'agn_torus_block', 'none')}",
                ]
                _norm = getattr(self, "agn_norm", "cigale_joint")
                _polar = getattr(self, "agn_polar_law", "smc")
                if getattr(self, "agn_attenuation_block", "none") == "polar_dust":
                    _blocks.append(f"polar_law={_polar}")
                modules.append(f"agn=composable[{', '.join(_blocks)}, norm={_norm}]")
            else:
                modules.append(f"agn={agn}")
        if getattr(self, "apply_igm", False):
            modules.append("igm")
        if getattr(self, "dla", False):
            modules.append("dla")
        if getattr(self, "radio", False):
            modules.append("radio")
        if getattr(self, "xray", False):
            modules.append("xray")
        if getattr(self, "shock", False):
            modules.append("shock")
        if getattr(self, "agb_dust", False):
            modules.append(f"agb_dust={getattr(self, 'agb_dust_model', 'fsps_shell')}")
        dust_mdl = getattr(self, "dust_model", "two_component")
        if dust_mdl == "single_component":
            dust_law = getattr(self, "dust_law_bc", "power_law")
            modules.append(f"dust_attenuation=single_component({dust_law})")
        else:
            dust_bc = getattr(self, "dust_law_bc", "power_law")
            dust_diff = getattr(self, "dust_law_diff", None) or dust_bc
            if dust_bc != "power_law" or dust_diff != "power_law":
                # Collapse agreeing screens to one law, matching what the
                # grammar accepts and what to_groups() emits. Printing
                # "calzetti/calzetti" for a config written as law='calzetti'
                # shows the reader a key they did not write.
                shown = dust_bc if dust_bc == dust_diff else f"{dust_bc}/{dust_diff}"
                modules.append(f"dust_attenuation_law={shown}")
        met_mode = getattr(self, "met_mode", "delta")
        if met_mode != "delta":
            modules.append(f"met={met_mode}")
        if modules:
            lines.append(f"  Modules:     {', '.join(modules)}")
        if dust_mdl in ("single_component", "wg00"):
            lines.append("  LyC reprocessed by: n/a (no young/old split)")
        elif self.nebular_mode == "cue" and dust_mdl in DUST_TYPES_WITH_BIRTH_CLOUD_SCREEN:
            _origin = (
                "[user]"
                if getattr(self, "dust_lyc_reprocessed_by_explicit", False)
                else (
                    "[default: 'all' for cue]"
                    if self.dust_lyc_reprocessed_by == "all"
                    else "[default: 'young' for cue with a finite lyc_max_age_yr]"
                )
            )
            lines.append(f"  LyC reprocessed by: {self.dust_lyc_reprocessed_by!r} {_origin}")
        lines.append("")

        # Provenance tagging (only present when built via parse_groups)
        provenance = getattr(self, "_group_provenance", None)
        _TAGS = {
            "user_prior": "[user]",
            "user_fixed": "[user]",
            "user_free": "[user FREE]",
            "wildcard_free": f"[{WILDCARD_ALIAS} FREE]",
            "wildcard_fixed": f"[{WILDCARD_ALIAS} Fixed(DEFAULT)]",
            # Block-scoped wildcard (e.g. AGN sub-block not selected by the
            # active variant): the param stays declared-but-Fixed rather than
            # being freed by the group's wildcard. See _resolve_value's
            # wildcard_active=False branch in parameters/groups.py.
            "wildcard_fixed_inactive": f"[{WILDCARD_ALIAS} Fixed(DEFAULT) -> inactive]",
            "registry_default": "[default]",
            # A default the selected component frees (#4129: an AGNfitter-rX library
            # torus leaves the disc's own reddening free, as AGNfitter-rX does).
            "registry_default_library_free": "[default FREE for this torus]",
            # The "_grid" suffix marks a declared free prior that was
            # intersected with the selected component's template grid, whose
            # axes it overhung. Shown, never silent: the printed range is then
            # not the one the declaration carries (#1586).
            "user_free_grid": "[user FREE -> grid]",
            "wildcard_free_grid": f"[{WILDCARD_ALIAS} FREE -> grid]",
            # A wildcard-FREE that found no declared prior. The parameter stays
            # Fixed, so reporting the request would put a row reading FREE
            # inside the Fixed block (#1726). The remedy is in the tag: give it
            # a prior explicitly.
            "wildcard_free_pinned": f"[{WILDCARD_ALIAS} FREE -> pinned, no prior]",
        }

        # Parameter table
        if provenance:
            hdr = f"  {'Parameter':<32s} {'Prior':<26s} {'Bounds':<22s} {'Source'}"
        else:
            hdr = f"  {'Parameter':<32s} {'Prior':<26s} {'Bounds'}"
        lines.append(hdr)
        lines.append("  " + "─" * (90 if provenance else 64))

        # Group: free parameters first, then fixed
        for name in self.free_params:
            dist = self._distributions[name]
            lo, hi = dist.bounds
            prior_str = repr(dist)
            bounds_str = f"[{lo:.4g}, {hi:.4g}]"
            if provenance:
                tag = self._provenance_label(name, provenance, _TAGS)
                lines.append(f"  {name:<32s} {prior_str:<26s} {bounds_str:<22s} {tag}")
            else:
                lines.append(f"  {name:<32s} {prior_str:<26s} {bounds_str}")

        if self.fixed_params:
            lines.append("  " + "─" * (90 if provenance else 64))
            for name in self.fixed_params:
                if name in self._mirrors:
                    continue
                dist = self._distributions[name]
                val = dist.bounds[0]
                if provenance:
                    tag = self._provenance_label(name, provenance, _TAGS)
                    val_str = f"{val:.4g}"
                    if name == "agn_polar_oa" and val == 0.0:
                        from tengri.parameters.opening_angle import (
                            HIDDEN_MASK_THETA_DEFAULT,
                            OPENING_ANGLE,
                        )

                        val_str = "follows torus"
                        cone = (
                            "torus opening angle, agn_oa_deg"
                            if self.agn_torus_block in OPENING_ANGLE
                            else f"{HIDDEN_MASK_THETA_DEFAULT:g} deg, torus has no opening angle"
                        )
                        tag = f"{tag} polar cone = {cone}"
                    lines.append(f"  {name:<32s} {'Fixed':<26s} {val_str:<22s} {tag}")
                else:
                    lines.append(f"  {name:<32s} {'Fixed':<26s} {val:.4g}")

        if self._mirrors:
            lines.append("  " + "─" * 64)
            for target, source in self._mirrors.items():
                mirror_str = f"Mirror({source})"
                lines.append(f"  {target:<32s} {mirror_str:<26s} ──►")

        lines.append(sep)
        _display("\n".join(lines))

    def _build_summary_str(self) -> str:
        """Build the same multi-line summary, returned as a string."""
        # Reuse summary() logic by capturing stdout: simpler than refactor
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.summary()
        return buf.getvalue().rstrip("\n")

    def cache_key(self) -> tuple:
        """Return a hashable cache key for this parameter specification.

        Returns
        -------
        tuple
            Cache key derived from all parameter attributes.

        Notes
        -----
        The key changes when the set of fixed or free parameters changes.
        """
        # Fixed/free structure is critical: changing which params are free moves the key
        fixed_names = tuple(sorted(self.fixed_params))
        free_names = tuple(sorted(self.free_params))
        tail = (("fixed_names", fixed_names), ("free_names", free_names))
        from tengri.components.dust.emission.templates.themis import MD_OVER_MH_MODELS

        # The dust-to-H ratio changes only a THEMIS model; keyed only then (#4243).
        if self.dust_emission in MD_OVER_MH_MODELS:
            tail = (*tail, ("dust_ir_md_over_mh", self.dust_ir_md_over_mh))
        # The molecular H2 settings change only a model that has the component (#4243).
        if self.molecular_h2:
            tail = (*tail, *((k, getattr(self, k)) for k in _H2_KEYED))
        # The disc's own opening angle changes the emitted SED.
        if self.agn_disc_oa_at_default:
            tail = (*tail, ("agn_disc_oa_at_default", True))
        return derive_key(self, _PARAMETERS_CACHE_KEY_POLICY, tail=tail)

    def __repr__(self) -> str:
        lines = [f"Parameters(mean_sfh_type={self._mean_sfh_type},"]
        for name in sorted(self._distributions.keys()):
            dist = self._distributions[name]
            lines.append(f"    {name:30s} = {dist!r},")
        if self.stochastic:
            lines.append(f"    {'n_grid':30s} = {self._n_grid},")
        lines.append(")")
        return "\n".join(lines)


#: Molecular H2 settings, keyed into ``cache_key`` only when ``molecular_h2`` is on (#4243).
_H2_KEYED = ("molecular_h2", "h2_t_low", "h2_t_eq", "h2_t_high", "h2_geometry", "h2_rates")

_PARAMETERS_CACHE_KEY_POLICY: KeyPolicy = {
    # Structural settings: which components are enabled
    "_mean_sfh_type": content("SFH model selection determines parameters"),
    "_n_grid": content("grid size for stochastic SFH determines parameters"),
    "_nebular_cb19": content("nebular backend selection determines parameters"),
    "_nebular_gutkin16": content("nebular backend selection determines parameters"),
    "_nebular_explicit": content(
        "owner-flagged: a build-time flag that selects an advisory branch. True "
        "when the caller stated a nebular disposition (any of the three neb "
        "kwargs present), which silences BakedInBackend's baked-in-emission "
        "advisory in SEDModel._init_nebular (R49). It reaches no kernel, so "
        "content only costs an extra compile slot for two otherwise-identical "
        "models -- the fail-safe direction, and the same classification "
        "SIGNATURE_POLICY gives _needs_agn_lbol_flat_check for the same shape."
    ),
    "_nebular_mappings": content("nebular backend selection determines parameters"),
    "_nebular_mappings_agn": content("nebular backend selection determines parameters"),
    "age_kernel": content("age kernel type (CIC vs DSPS) affects SFH integration"),
    "agb_dust": content("AGB dust-shell component flag determines parameters"),
    "agb_dust_model": content("AGB dust-shell model determines parameters"),
    "agn_attenuation_block": content("AGN attenuation type determines parameters"),
    "agn_axis_grids": content("AGN axis grids determine parameters"),
    "agn_blr_block": content("AGN BLR type determines parameters"),
    "agn_disc_block": content("AGN disc type determines parameters"),
    "agn_feii_block": content("AGN FeII type determines parameters"),
    "agn_model": content("AGN model selection determines parameters"),
    "agn_nlr_block": content("AGN NLR type determines parameters"),
    "agn_norm": content("AGN normalization mode determines parameters"),
    "agn_polar_law": content("polar-dust extinction law changes the emitted SED"),
    "agn_ir_frac_window": content("CIGALE lambda_fracAGN window changes the AGN dust power"),
    "agn_torus_block": content("AGN torus type determines parameters"),
    "_agn_oa_not_given": exclude(
        "cache_key adds agn_disc_oa_at_default, read from it, to the tail"
    ),
    "_opening_owner": exclude(
        "derived: the opening-angle table entry chosen from agn_model, agn_torus_block and "
        "agn_disc_block, each already content in the key"
    ),
    "alpha_fe_evolving": content("metallicity evolution choice determines parameters"),
    "apply_igm": content("IGM application affects forward model"),
    "astrodust_f_cnm": content("astrodust model variant determines parameters"),
    "astrodust_spinning_dust": content("astrodust model variant determines parameters"),
    "bin_edges_gyr": content("bin edges for binned SFH model determine parameters"),
    "met_bin_edges_log_yr": content("bin edges for binned metallicity model determine parameters"),
    "chem_evol": content("chemical evolution model determines parameters"),
    "cloudy_grid_path": content("CLOUDY grid path determines available parameters"),
    "cue_full_catalog": content("CUE full catalog setting determines parameters"),
    "cue_publish_line_fraction": content(
        "publishing the Cue line share changes what the nebular component computes"
    ),
    "cue_nitrogen": content(
        "CUE gas_logno meaning (relation offset or absolute) changes the forward"
    ),
    "cue_lyc_max_age_yr": content(
        "oldest stellar age whose ionizing photons Cue counts changes Q_H and the shape"
    ),
    "cue_ionizing_combine": content(
        "how Cue groups stellar ages into calls (composite, young_old, per_age) changes the lines"
    ),
    "cue_balmer_series_n_max": content(
        "highest Balmer level Cue appends above H10 changes the published line catalog"
    ),
    "cue_weights_path": content("CUE weights path affects model"),
    "dla": content("DLA model determines parameters"),
    "dl07_grid_path": content("DL07 grid path determines available parameters"),
    "dust_approx": content("dust approximation type determines parameters"),
    "dust_lyc_in_energy_balance": content("dust LyC treatment determines parameters"),
    "dust_ir_diffuse_screen": content("opt-in diffuse-screen attenuation of IR emission (#2533)"),
    "dust_ir_cmb": content("opt-in CMB heating/contrast of tabulated IR emission (#2766)"),
    "dust_ir_md_over_mh": exclude(
        "keyed in cache_key's tail only when the dust emission reads it (THEMIS), so a spec "
        "without THEMIS keeps its key and its model's compile signature (#4243)"
    ),
    "dust_emission": content("dust emission model selection determines parameters"),
    "dust_law_bc": content("birth cloud dust law determines parameters"),
    "dust_law_diff": content("diffuse dust law determines parameters"),
    "dust_law_neb": content("nebular dust law determines parameters"),
    "dust_nebular_screen": content("which screen the nebular light passes through (#2234)"),
    "dust_parameterization": content(
        "screen-depth parameterization: 'tauv_mu' declares dust_tau_v and dust_mu in place "
        "of dust_tau_bc and dust_tau_diff, which changes the parameter set (#3176)"
    ),
    "dust_shock_screen": content("which screen the shock SED passes through (#2234)"),
    "dust_agn_screen": content(
        "which screen AGN light passes through; also moves AGN before dust "
        "in the component chain when != 'none' (#2260)"
    ),
    "dust_law_overrides": content("dust law parameter overrides determine parameters"),
    "dust_lyc_reprocessed_by": content("dust LyC absorption flag determines parameters"),
    "dust_lyc_reprocessed_by_explicit": content(
        "build-time flag: True when the caller stated lyc_reprocessed_by. It selects "
        "whether an incoherent Cue pairing raises or the backend default applies, and "
        "drives spec.summary() provenance and to_groups() emission; the resolved "
        "dust_lyc_reprocessed_by is keyed above. It reaches no kernel, so content only "
        "costs a compile slot for two otherwise-identical specs (as _nebular_explicit)."
    ),
    "dust_lyc_escape_geometry": content("dust LyC escape geometry (#2529) determines parameters"),
    "dust_age_mixture": content("two-component age-mixture evaluation order changes the graph"),
    "dust_t_birth_yr": content("birth-cloud dispersal age sets the young/old mass split"),
    "dust_transition_width_dex": content("dispersal width of the young/old split (0 = step)"),
    "dust_lyman_cutoff_aa": content("Lyman cutoff wavelength affects model"),
    "dust_model": content("dust model type determines parameters"),
    "dust_screens": content(
        "age_binned (#2528) screen list (law, log-age window per screen) "
        "determines the indexed per-screen parameters"
    ),
    "dust_wg00_curve": content("WG00 dust curve type determines parameters"),
    "dust_wg00_geometry": content("WG00 dust geometry determines parameters"),
    "dust_wg00_structure": content("WG00 dust structure determines parameters"),
    "eline_groups": content("kinematic group names determine the line parameters"),
    "eline_mode": content("emission line fitting mode determines parameters"),
    "evolving_metallicity": content("metallicity evolution choice determines parameters"),
    "field_centering": content("field centering parameter affects SFH model"),
    "foreground_ebmv_mw": content("foreground dust affects model"),
    "foreground_law": content("foreground extinction law determines parameters"),
    "foreground_rv": content("foreground RV affects model"),
    "igm_cgm_logistic": exclude(
        "True exactly when igm_z_mid, igm_dz and igm_log_nhi are registered, and the "
        "fixed_names/free_names tail of cache_key carries those"
    ),
    "igm_model": content("IGM model selection determines parameters"),
    "igm_patchy": content("patchy IGM affects model"),
    "lgmet_scatter": content("metallicity scatter determines model behavior"),
    "met_interp": content("metallicity interpolation method determines parameters"),
    "met_mode": content("metallicity mode determines parameters"),
    "neb_ionization": content("nebular ionization source determines parameters"),
    "nebular": content("nebular emission backend determines parameters"),
    "nebular_cb19_grid_path": content("cb19 grid path determines available parameters"),
    "nebular_gutkin16_grid_path": content("gutkin16 grid path determines available parameters"),
    "nebular_gutkin16_mup": content("gutkin16 upper mass cutoff selects a different table slice"),
    "nebular_gutkin16_continuum": content("gutkin16 continuum switch changes the emitted SED"),
    "nebular_mappings_agn_density": content("MAPPINGS AGN density determines parameters"),
    "nebular_mappings_agn_grid_path": content("MAPPINGS AGN grid path determines parameters"),
    "nebular_mappings_agn_ionizing_source_warning": content(
        "MAPPINGS AGN ionizing source affects model"
    ),
    "nebular_mappings_density": content("MAPPINGS density determines parameters"),
    "nebular_mappings_grid_path": content("MAPPINGS grid path determines parameters"),
    "nebular_mappings_ionizing_source_warning": content("MAPPINGS ionizing source affects model"),
    "nebular_mappings_model": content("MAPPINGS model determines parameters"),
    "nebular_mode": content("nebular mode determines which parameters are used"),
    "neb": content(
        "mirrors nebular_mode (same value, set from it) so GRID_SUPPORT's "
        "generic (selector, name) lookup has a 'neb' attribute to read the "
        "same way 'dust_emission' already does (#2460); classified alongside "
        "nebular_mode rather than excluded so a future edit that lets the two "
        "diverge is caught by a key change, not silently absorbed"
    ),
    "radio": content("radio component flag determines parameters"),
    "radio_agn_model": content("radio AGN model determines parameters"),
    "radio_include_freefree": content("thermal free-free on/off changes the emitted radio SED"),
    "radio_ir_window": content("IR band L_IR is integrated over changes the radio normalization"),
    "radio_sf_nu_ref": content("synchrotron anchor frequency changes the emitted radio SED"),
    "radio_agn_loudness_ref": content("AGN loudness anchor changes the emitted radio SED"),
    "radio_sfr_mode": content("radio SFR mode determines parameters"),
    "shock": content("shock component flag determines parameters"),
    "shock_model": content("shock grid library determines parameters"),
    "shock_abundance": content("shock abundance setting determines parameters"),
    "shock_component": content("shock component type determines parameters"),
    "shock_norm": content("shock normalization determines parameters"),
    "molecular_h2": exclude("keyed in cache_key's tail only when molecular_h2 is on (#4243)"),
    "h2_t_low": exclude("keyed in cache_key's tail only when molecular_h2 is on (#4243)"),
    "h2_t_eq": exclude("keyed in cache_key's tail only when molecular_h2 is on (#4243)"),
    "h2_t_high": exclude("keyed in cache_key's tail only when molecular_h2 is on (#4243)"),
    "h2_geometry": exclude("keyed in cache_key's tail only when molecular_h2 is on (#4243)"),
    "h2_rates": exclude("keyed in cache_key's tail only when molecular_h2 is on (#4243)"),
    "xray": content("X-ray component flag determines parameters"),
    "xray_model": content("X-ray model determines parameters"),
    "xray_alpha_ox_mode": content("which alpha_ox declaration the corona reads"),
    # Priors and distributions: which parameters are free vs fixed
    "_defaults": content("default values determine fixed parameter values"),
    "_parse_inputs": exclude(
        "the raw parse_groups inputs, kept only so a rebuild at another Fixed redshift can "
        "re-derive z-dependent bounds; everything they determine is already in the keyed "
        "distributions, structure and provenance"
    ),
    "_flat_provenance": content("parameter provenance (name, group origin) determines structure"),
    "_group_provenance": content(
        "grammar builds attach it via parse_groups; it decides which shape parameters reach "
        "the laws"
    ),
    "_mirrors": content("parameter mirror relationships determine structure"),
    "_user_provided": content("user-provided parameters determine parameter source"),
    "_wildcard_freed": exclude(
        "the names a grammar wildcard freed, read once at construction to settle a screened "
        "fracAGN; what it decides is in the keyed provenance and the free/fixed structure"
    ),
    "_valid_param_names": content("valid parameter names define scope"),
    # Excluded: these are derived or runtime-only
    "_distributions": exclude(
        "prior bounds and values are runtime inputs of the Fitter engine (#1972)"
    ),
    "_lgmet_scatter_for_fix": exclude(
        "construction-time stash of the lgmet_scatter kwarg (#2255); lgmet_scatter "
        "(content) mirrors every behavioral state -- None and an explicit 0.1 both "
        "yield lgmet_scatter=0.1 with the same registered met_logzsol_scatter default"
    ),
    "_ssp_isochrone_tag": exclude(
        "construction-time-only input to _default_cloudy_grid (#2426), consulted "
        "once inside __init__ and never read again; every behavioral consequence "
        "is already the resolved cloudy_grid_path (content, keyed above), so two "
        "builds that resolve to the same grid via different tags (or no tag) are "
        "functionally identical and should not get different cache keys"
    ),
    "_param_registry": exclude(
        "registry is a pure function of parameter names (keyed) and installed registry"
    ),
    "_grid_resolution": exclude(
        "display label only (#2626): maps a parameter whose free prior was resolved to "
        "its grid support to the text shown in the Source column of the summary; it is "
        "read only by that renderer and reaches no kernel. The resolved bounds are in "
        "the keyed distributions and the resolution is recorded in the keyed provenance"
    ),
}
