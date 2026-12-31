# SPDX-License-Identifier: BSD-3-Clause
"""Unified observation configuration for tengri SED fitting.

Bundles photometric and/or spectroscopic setup with noise configuration
into a single declarative object. Follows the same Instrument pattern as
Synthesizer, in tengri's JAX/differentiable inference context.

The Observation class is a frozen configuration container, it never
enters JAX-traced code. It configures what the Model precomputes and
what the Fitter dispatches.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from tengri._cache_keys import KeyPolicy, content, derive_key
from tengri.config.exceptions import ParameterError
from tengri.observation.line_flux_data import LineFluxData
from tengri.observation.line_ratio_data import LineRatioData
from tengri.observation.line_treatment import LineTreatment
from tengri.observation.noise_model import NoiseModel
from tengri.observation.photometry_config import Photometry
from tengri.observation.spectral_indices import SpectralIndexData
from tengri.observation.spectroscopy import Spectroscopy, static_redshift
from tengri.observation.zero_points import apply_zero_points, zero_point_params
from tengri.parameters.priors import Distribution
from tengri.parameters.resolve import require_redshift
from tengri.utils.scale import (
    ZERO_PEAK_DIMMING,
    add_sed_unit,
    apply_log10_scale,
    log10_flux_scale,
    unit_distance,
)

_OBSERVATION_DEPRECATION_WARNED = False


def _restband_lnu(state) -> jnp.ndarray:
    r"""Total rest-frame band luminosity for ``phot_rest_fnu`` (#1148).

    ``phot_rest_fnu`` (and so ``Observables.mag_absolute``) is the SED reprojected
    at :math:`z=0`, :math:`d_L=10\,{\rm pc}`: *the galaxy as it is*. The filter
    therefore sits in the **rest** frame and samples the rest SED at its own pivot.

    The LUT used to reuse ``total_lnu``, the **observed**-band sum, which samples
    rest :math:`\lambda_{\rm eff}/(1+z)`. Those are different physical quantities:
    against the exact path the LUT ran 769 % out in ``des_g`` at z=0.5 and orders of
    magnitude out in the blue, so an object's *absolute* magnitude depended on its
    redshift and on which ``approx`` was passed.

    Assembled from the ``*_restband_lnu_precomp`` family, **auto-discovered** exactly
    as ``predict_via_precomp`` discovers the observed ``*_phot_lnu_precomp`` family,
    so a new emitter gets rest-frame photometry for free and cannot silently drop out
    of it, which is how the fast path lost AGN and nebular emission once already
    (#737/#740).

    The galaxy's own dust stays (it is part of the SED); the IGM does not (it is a
    line-of-sight absorber between us and the source, #1115).

    Parameters
    ----------
    state : PipelineState
        Carrying the ``*_restband_lnu_precomp`` family and the rest-band dust screens.

    Returns
    -------
    ndarray, shape (n_filters,)
        Rest-frame band luminosity [erg/s/Hz].

    Notes
    -----
    **JIT-compatible**: yes, pure JAX.

    Falls back to the observed-band sum when no emitter published a rest-band tensor
    (a model built without ``WavePrecomp``, whose ``phot_rest_fnu`` the exact
    projector computes instead).
    """
    keys = [k for k in state.derived.field_names() if k.endswith("_restband_lnu_precomp")]
    contribs = [state.derived.get(k) for k in keys]
    contribs = [c for c in contribs if c is not None]
    if not contribs:
        # No rest-band LUT (e.g. n_subbands / WavePrecomp off). The caller's
        # observed-band sum is the pre-#1148 behavior; keep it rather than return
        # zeros, so this can never silently blank out a channel.
        return state.derived.get("stellar_phot_lnu_precomp")

    total = contribs[0]
    for c in contribs[1:]:
        total = total + c

    # Dust reddens the stellar + nebular + shock bucket, exactly as in the
    # observed band. Everything else (AGN, radio, X-ray) carries its own
    # attenuation already. Shock rides with nebular rather than in the
    # unattenuated remainder because the exact path sums sed_shock into
    # sed_intrinsic *before* dust, so it is reddened there too (#1375).
    stellar = state.derived.get("stellar_restband_lnu_precomp")
    nebular = state.derived.get("nebular_restband_lnu_precomp")
    shock = state.derived.get("shock_restband_lnu_precomp")
    stellar = stellar if stellar is not None else jnp.zeros_like(total)
    nebular = nebular if nebular is not None else jnp.zeros_like(total)
    # Shock kept separately as well as summed in: the sum defines the screened bucket
    # that ``unattenuated`` is the complement of, but only nebular has an exact
    # band-integrated screen (#1738), so the two halves are reddened differently below.
    shock_only = shock if shock is not None else jnp.zeros_like(total)
    nebular = nebular + shock_only
    unattenuated = total - stellar - nebular

    a_bc = state.derived.get("dust_bc_restband_attenuation_precomp")
    a_diff = state.derived.get("dust_diff_restband_attenuation_precomp")
    a_single = state.derived.get("dust_restband_attenuation_precomp")
    sub_per_age = state.derived.get("stellar_restband_lnu_per_age_subband_precomp")
    y_age = state.derived.get("dust_young_indicator")

    if a_bc is not None and a_diff is not None:
        # Two-component (Charlot & Fall): each SSP node mixes the young population
        # (birth cloud + diffuse) and the old one (diffuse only) by the node's young
        # mass fraction y(a): T(a, λ) = y·T_diff·T_bc + (1 - y)·T_diff.
        a_bc_sub = state.derived.get("dust_bc_restband_attenuation_subband_precomp")
        a_diff_sub = state.derived.get("dust_diff_restband_attenuation_subband_precomp")
        if a_bc_sub is not None and sub_per_age is not None and y_age is not None:
            # K-point quadrature across the rest band, the screen is EVALUATED at
            # each node, not extrapolated from the pivot (#1122).
            y3 = y_age[:, None, None]
            t_sub = a_diff_sub * (y3 * a_bc_sub + (1.0 - y3))
            stellar_att = jnp.sum(sub_per_age * t_sub, axis=(0, 2))
        else:
            stellar_att = a_diff * a_bc * stellar
        # Nebular arises in the HII regions around the youngest stars, so it sees the
        # full young-limit screen (y=1), matching the exact path. Where the dust
        # component published the reddened continuum integrated through the rest band,
        # prefer it: sampling the screen at the pivot is only correct where the screen
        # is flat across the filter, and nebular emission is line-dominated (#1738).
        nebular_exact = state.derived.get("nebular_restband_lnu_attenuated_precomp")
        if nebular_exact is not None:
            return stellar_att + nebular_exact + a_diff * a_bc * shock_only + unattenuated
        return stellar_att + a_diff * a_bc * nebular + unattenuated

    if a_single is not None:
        a_sub = state.derived.get("dust_restband_attenuation_subband_precomp")
        if a_sub is not None and sub_per_age is not None:
            stellar_att = jnp.sum(sub_per_age * a_sub, axis=(0, 2))
        else:
            stellar_att = a_single * stellar
        nebular_exact = state.derived.get("nebular_restband_lnu_attenuated_precomp")
        if nebular_exact is not None:
            return stellar_att + nebular_exact + a_single * shock_only + unattenuated
        return stellar_att + a_single * nebular + unattenuated

    return total


#: The ``state.derived`` keys that make up the instrument-only group.
_INSTRUMENT_ONLY_KEYS = (
    "sed_nebular",
    "sed_shock",
    "sed_agn_lines_attenuated",
    "sed_line_contrib",
)


def _has_instrument_only_group(state) -> bool:
    """Whether a component publishes instrument-only light, decided at trace time.

    An absent key contributes nothing, as in :func:`_instrument_only_rest_sed`. A
    published array counts even when it is all zeros, because its values are traced and
    cannot be inspected here.
    """
    return any(key in state.derived for key in _INSTRUMENT_ONLY_KEYS)


def _screened_shock_lnu(derived) -> jnp.ndarray | None:
    """Shock light [erg/s/Hz] behind the dust, or as emitted when no dust screens it."""
    screened = derived.get("sed_shock_attenuated")
    return derived.get("sed_shock") if screened is None else screened


def _instrument_only_rest_sed(state) -> jnp.ndarray:
    """Rest-frame light that receives the instrument kernel alone (#2519, #2565).

    ``sed_nebular + sed_shock + sed_agn_lines_attenuated + sed_line_contrib``, each zeros
    when its component is absent, all behind the dust screen like the total they are
    subtracted from (:func:`_screened_shock_lnu`). The one definition both kernel splits
    read, so the two cannot disagree on the group.

    Parameters
    ----------
    state : ForwardState
        Orchestrator output; reads the ``state.derived`` keys above.

    Returns
    -------
    ndarray, shape (n_wave,)
        Instrument-only light [erg/s/Hz], pre-IGM.
    """
    published = {
        **{key: state.derived.get(key) for key in _INSTRUMENT_ONLY_KEYS},
        "sed_shock": _screened_shock_lnu(state.derived),
    }
    return sum(jnp.asarray(0.0 if lnu is None else lnu) for lnu in published.values())


#: The one wording of the refusal, raised at build time (``SEDModel``) and at
#: projection time (a direct :func:`project_spectrum_kernel_split` caller).
NEBULAR_LINES_OFF_NEEDS_FRACTION = (
    "Spectroscopy(nebular_lines=False) needs a cue nebular component with "
    "publish_line_fraction=True"
)


def _nebular_lines_rest_sed(state) -> jnp.ndarray:
    """Attenuated rest-frame nebular line light, ``sed_nebular * nebular_line_frac``.

    Parameters
    ----------
    state : ForwardState
        Orchestrator output; reads ``state.derived["sed_nebular"]`` and
        ``["nebular_line_frac"]``.

    Returns
    -------
    ndarray, shape (n_wave,)
        Line light [erg/s/Hz], pre-IGM.

    Raises
    ------
    ValueError
        If ``nebular_line_frac`` or ``sed_nebular`` was not published: the
        baked-in (template-mode) backend publishes neither, and its lines are
        baked into the SSP, so there is nothing to drop.
    """
    derived = getattr(state, "derived", None)
    frac = None if derived is None else derived.get("nebular_line_frac")
    sed_neb = None if derived is None else derived.get("sed_nebular")
    if frac is None or sed_neb is None:
        raise ValueError(NEBULAR_LINES_OFF_NEEDS_FRACTION + ".")
    return jnp.asarray(sed_neb) * jnp.asarray(frac)


def _split_stellar_and_instrument_only_sed(
    state, sed_spec: jnp.ndarray, igm_trans: jnp.ndarray | None
) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""Split an additive rest-frame SED by which LSF kernel it should receive (#2519).

    :func:`~tengri.observation.spectrum.apply_lsf`'s kernel
    :math:`\sigma_{\rm eff}=\sqrt{\sigma_v^2+\sigma_{\rm inst}^2-\sigma_{\rm
    lib}(\lambda)^2}` is only correct for light that (a) was drawn from the
    SSP template library, so it already carries that library's own
    resolution :math:`\sigma_{\rm lib}` and needs it subtracted before the
    instrument's LSF is added, and (b) shares the galaxy's stellar
    line-of-sight velocity dispersion :math:`\sigma_v`. Nebular emission
    (continuum and lines, ``state.derived["sed_nebular"]``) and shock
    emission (``state.derived["sed_shock"]``) satisfy neither: both are
    painted onto the rest-frame grid at their own intrinsic gas width
    (``eline_sigma_kms``, e.g. the ``line_sigma_kms`` argument of
    ``NebularBackend.predict_nebular_sed``) with no dependence on the
    stellar template library or the stellar LOSVD.

    **Component -> kernel assignment** (every additive term in
    ``state.sed_intrinsic``):

    - Stellar continuum (dust-attenuated): full kernel
      (:math:`\sigma_v,\sigma_{\rm inst},\sigma_{\rm lib}`). The only
      component actually drawn from the SSP library and sharing the
      stellar LOSVD.
    - Nebular continuum + lines (``sed_nebular``): instrument-only
      (:math:`\sigma_{\rm inst}` alone). Fixes #2519.
    - Shock continuum + lines (``sed_shock``, MAPPINGS): instrument-only,
      for the same reason as nebular -- painted at its own velocity width,
      never touches the stellar library.
    - AGN emission lines (``sed_agn_lines_attenuated``): instrument-only.
      Every line an AGN paints is built at its own intrinsic width and never
      passes through the stellar library: the composable NLR
      (:func:`~tengri.components.agn.nlr.compute_nlr_sed`, ``agn_nlr_fwhm_kms``),
      the BLR and FeII pseudo-continuum
      (:func:`~tengri.components.agn.blr.compute_blr_sed`, a 5000 km/s FWHM),
      QSOGen's additive line template, and GRAHSP's broad and narrow Gaussians
      and FeII forest (``agn_grahsp_linewidth_kms``). The AGN component
      publishes this light exactly as it enters ``sed_intrinsic`` (after the
      AGN's own screen), and the dust adapters multiply it by the host
      ``agn_screen`` transmission when the AGN runs before them. The observed
      width is :math:`\sqrt{\sigma_{\rm line}^2+\sigma_{\rm inst}^2}`,
      independent of :math:`\sigma_v`; the stellar kernel would add
      :math:`\sigma_v^2-\sigma_{\rm lib}^2` in quadrature (a 300 km/s line
      at :math:`\sigma_v=200` km/s with :math:`\sigma_{\rm lib}=64.67` km/s
      would read :math:`\sqrt{300^2+200^2-64.67^2}`, not the true 300 km/s).
    - AGN continuum (disc, torus, polar: ``sed_agn`` minus the lines), dust IR
      re-emission (``sed_dust_ir``), radio (``sed_radio``), X-ray
      (``sed_xray``): left in the stellar-kernel group. None of these come
      from the SSP library or share :math:`\sigma_v` either, but they vary on
      scales of thousands of Angstrom, far broader than any LSF, so which
      kernel they receive is observationally inconsequential.

    Emission lines carry the instrument kernel only, as in Prospector
    (``prospect.models.sedmodel.SpecModel`` adds lines analytically at
    ``eline_sigma`` after the continuum's instrumental smoothing, with no
    stellar-library term; when ``eline_sigma`` is not set it falls back
    to the stellar ``sigma_smooth``). BAGPIPES
    (``bagpipes.models.model_galaxy``) instead smooths lines inside the
    continuum with the stellar velocity dispersion.

    Parameters
    ----------
    state : ForwardState
        Orchestrator output; reads ``state.derived["sed_nebular"]``,
        ``["sed_shock"]`` and ``["sed_agn_lines_attenuated"]``, each zeros on
        the rest-frame grid when the corresponding component is absent or
        inactive.
    sed_spec : ndarray, shape (n_wave,)
        The full rest-frame SED already carrying the IGM transmission
        (the ``sed_atten`` local of :func:`project_spectrum_kernel_split`'s
        no-IGM fallback branch) -- what ``project_spectrum`` would
        otherwise receive whole. Only used when ``igm_trans is None``
        (``T\equiv 1`` structurally); when IGM is configured,
        :func:`_split_stellar_and_instrument_only_sed_pre_igm` is used
        instead, ahead of the IGM multiply (#2589).
    igm_trans : ndarray, shape (n_wave,), or None
        The same multiplicative IGM transmission already folded into
        ``sed_spec``, applied here to the instrument-only group so the two
        returned pieces sum back to ``sed_spec`` exactly. ``None`` when no
        IGM component is configured.

    Returns
    -------
    sed_stellar : ndarray, shape (n_wave,)
        ``sed_spec`` minus ``sed_instrument_only``, by construction (never
        computed by summing the stellar-kernel components directly, so it
        cannot drift from ``sed_spec``).
    sed_instrument_only : ndarray, shape (n_wave,)
        ``(state.derived["sed_nebular"] + state.derived["sed_shock"] +
        state.derived["sed_agn_lines_attenuated"]) * igm_trans``.

    Notes
    -----
    **JIT-compatible**: yes, pure array reads (``DerivedState.get`` returns
    the Python float ``0.0`` when a field is unpopulated, never a Python
    branch on a traced value) and arithmetic.

    References
    ----------
    .. [1] Johnson, B. D., Leja, J., Conroy, C., & Speagle, J. S. (2021).
           "Stellar Population Inference with Prospector."
           ApJS, 254, 22. arXiv:2012.01426.
    """
    sed_instrument_only_rest = _instrument_only_rest_sed(state)
    sed_instrument_only = (
        sed_instrument_only_rest if igm_trans is None else sed_instrument_only_rest * igm_trans
    )
    sed_stellar = sed_spec - sed_instrument_only
    return sed_stellar, sed_instrument_only


def _split_stellar_and_instrument_only_sed_pre_igm(
    state, sed_rest: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""Split the rest-frame SED by kernel assignment, before IGM transmission (#2589).

    The pre-IGM counterpart of :func:`_split_stellar_and_instrument_only_sed`,
    used by :func:`project_spectrum_kernel_split`'s IGM-present branch: the
    stellar piece needs its own velocity-dispersion convolution (galaxy
    kinematics, intrinsic to the source) applied *before* the line-of-sight
    IGM transmission multiplies the light, so the split has to happen on
    ``sed_rest`` itself, ahead of that multiply, rather than on the
    already-attenuated ``sed_spec`` the way the no-IGM split does.

    Parameters
    ----------
    state : ForwardState
        Orchestrator output; reads ``state.derived["sed_nebular"]`` /
        ``["sed_shock"]`` / ``["sed_agn_lines_attenuated"]`` (see
        :func:`_split_stellar_and_instrument_only_sed`
        for the component -> kernel assignment and its justification).
    sed_rest : ndarray, shape (n_wave,)
        Rest-frame SED *without* IGM transmission folded in
        (``state.sed_intrinsic`` in :meth:`Observation.predict`).

    Returns
    -------
    sed_stellar_rest : ndarray, shape (n_wave,)
        ``sed_rest`` minus the instrument-only group, pre-IGM.
    sed_instrument_only_rest : ndarray, shape (n_wave,)
        ``state.derived["sed_nebular"] + state.derived["sed_shock"] +
        state.derived["sed_agn_lines_attenuated"]``, pre-IGM.

    Notes
    -----
    **JIT-compatible**: yes, pure array reads and arithmetic, same as
    :func:`_split_stellar_and_instrument_only_sed`.
    """
    sed_instrument_only_rest = _instrument_only_rest_sed(state)
    sed_stellar_rest = sed_rest - sed_instrument_only_rest
    return sed_stellar_rest, sed_instrument_only_rest


def _project_stellar_on_lattice(
    state,
    sed_rest: jnp.ndarray,
    igm_trans: jnp.ndarray | None,
    wave_rest: jnp.ndarray,
    wave_obs: jnp.ndarray,
    redshift,
    dl_cm,
    *,
    sigma_v_kms,
    lines_rest: jnp.ndarray | None,
    z_window: tuple[float, float] | None,
    lattice_window: tuple[float | jnp.ndarray | None, int] | None,
    conserving: bool,
    has_lyc_edge: bool,
    cal_coeffs: jnp.ndarray | None,
    cal_wave_range: tuple[float, float] | None,
) -> jnp.ndarray:
    """Kernel split with no instrument resolution (#3436).

    The exact unbroadened projection of the whole attenuated SED (the sigma = 0 path)
    carries the baseline. The stellar group's sigma_v and IGM effect is added as a
    correction on the ln-lambda lattice (``sigma_v_lattice_correction``).
    The instrument-only group takes the IGM and no broadening.
    """
    from tengri.observation.calibration import apply_calibration
    from tengri.observation.spectrum import (
        _required_lattice_span,
        project_spectrum,
        sigma_v_lattice_correction,
    )

    if igm_trans is None:
        sed_stellar, _ = _split_stellar_and_instrument_only_sed(state, sed_rest, None)
        transmit = None
    else:
        sed_stellar, _ = _split_stellar_and_instrument_only_sed_pre_igm(state, sed_rest)
        transmit = igm_trans
    sed_lines_removed = sed_rest if lines_rest is None else sed_rest - lines_rest
    sed_total = sed_lines_removed if transmit is None else sed_lines_removed * transmit
    span = _required_lattice_span(wave_obs, redshift, z_window, lattice_window)
    flux = project_spectrum(
        sed_total,
        wave_rest,
        wave_obs,
        redshift,
        dl_cm,
        conserving=conserving,
        has_lyc_edge=has_lyc_edge,
    ) + sigma_v_lattice_correction(
        sed_stellar,
        transmit,
        wave_rest,
        wave_obs,
        redshift,
        dl_cm,
        sigma_v_kms=sigma_v_kms,
        span=span,
        conserving=conserving,
        has_lyc_edge=has_lyc_edge,
    )
    if cal_coeffs is not None:
        wmin, wmax = (
            cal_wave_range if cal_wave_range is not None else (wave_obs.min(), wave_obs.max())
        )
        flux = apply_calibration(flux, wave_obs, cal_coeffs, wmin, wmax)
    return flux


def project_spectrum_kernel_split(
    state,
    sed_rest: jnp.ndarray,
    igm_trans: jnp.ndarray | None,
    wave_rest: jnp.ndarray,
    wave_obs: jnp.ndarray,
    redshift,
    dl_cm,
    *,
    resolution,
    sigma_lib_kms,
    sigma_v_kms: float = 0.0,
    lsf_scale: float = 1.0,
    n_bins: int = 16,
    cal_coeffs: jnp.ndarray | None = None,
    cal_wave_range: tuple[float, float] | None = None,
    conserving: bool = False,
    resolution_matrix: object | None = None,
    window_z: float | None = None,
    lsf_pad_pixels: int | None = None,
    nebular_lines: bool = True,
    z_window: tuple[float, float] | None = None,
    lattice_window: tuple[float | jnp.ndarray | None, int] | None = None,
    flux_unit_log2: int = 0,
) -> jnp.ndarray:
    r"""Project a rest-frame SED to an observed spectrum with the #2519/#2526/#2589 kernel split.

    The single seam every spectrum-prediction surface calls
    (:meth:`Observation.predict`, ``SEDModel._predict_spectrum_on_grid``,
    and so every path built on either of those -- the eager
    ``predict_spectrum``, the compiled ``predict_observables`` kernel), so the
    stellar/instrument-only split, the IGM order and the ``lsf_scale``
    factor cannot drift between them. ``_split_stellar_and_instrument_only_sed``
    / ``_split_stellar_and_instrument_only_sed_pre_igm`` give the
    component/kernel assignment and its physical justification.

    **Physical order (#2589).** The galaxy's own velocity dispersion
    :math:`\sigma_v` is intrinsic to the source and acts in the rest
    frame; the IGM is a line-of-sight absorber that sees the light only
    after it leaves the galaxy; the instrument LSF acts last, on the
    ground. The correct order is therefore :math:`\sigma_v \to T_{\rm
    IGM} \to {\rm LSF}`. Before #2589, ``sed_rest`` already carried
    :math:`T_{\rm IGM}` by the time it reached this function, and the
    single combined kernel
    :math:`\sigma_{\rm eff}=\sqrt{\sigma_v^2+\sigma_{\rm
    inst}^2-\sigma_{\rm lib}^2}` smeared the IGM transmission's sharp
    Lyman-limit/Lyman-:math:`\alpha`-forest edge by :math:`\sigma_v`,
    which can only broaden the instrument's own response to that edge,
    never the edge itself: measured at :math:`z=6,\ \sigma_v=300`
    km/s, :math:`R=3000`, the old order's edge differed from the
    physical order by up to 87% of peak flux with a factor 7.15
    shallower edge-steepness (#2589).

    When an IGM component is configured (``igm_trans`` is not ``None``),
    this function now applies :math:`\sigma_v` to the stellar piece
    *before* multiplying by ``igm_trans``, and reassigns the library
    deconvolution to the instrument stage alone:

    1. Stellar piece, pre-IGM: :math:`\sigma_v`-only convolution
       (:func:`~tengri.observation.spectrum.broaden_velocity_only`,
       grid-robust piecewise machinery -- the tengri rest grid is not
       uniform in :math:`\ln\lambda` over its full span, so the
       single-FFT :func:`~tengri.observation.spectrum.velocity_broaden`
       cannot be used here).
    2. Multiply by ``igm_trans`` (observed-frame transmission, evaluated
       on the rest grid at :math:`\lambda_{\rm obs}=\lambda_{\rm
       rest}(1+z)`).
    3. Instrument stage: the already-:math:`\sigma_v`-broadened,
       already-IGM-multiplied stellar piece gets
       :math:`\sqrt{\sigma_{\rm inst}(\lambda)^2\cdot{\rm
       lsf\_scale}^2-\sigma_{\rm lib}(\lambda)^2}` (:math:`\sigma_v` is
       *not* added again); nebular/shock get :math:`\sigma_{\rm
       inst}\cdot{\rm lsf\_scale}` alone, as before, multiplied by
       ``igm_trans`` with no kinematic term (#2519 is unaffected).

    **Approximation.** Two sequential Gaussian convolutions
    (:math:`\sigma_v`, then library-deconvolved :math:`\sigma_{\rm
    inst}`) are mathematically exact for the quadrature sum they
    replace -- a Gaussian's Fourier transform is a Gaussian, so
    convolving with :math:`\sigma_v` then :math:`\sigma_2` multiplies
    the two kernels' Fourier transforms, equal to one convolution with
    :math:`\sqrt{\sigma_v^2+\sigma_2^2}` -- *except* that stage 1 runs
    on the rest/model grid and stage 3 on the resampled pixel grid, two
    different discretizations the pre-#2589 single-kernel path folded
    into one. The IGM edge itself, which is what stage 2 multiplies,
    therefore carries the library-deconvolved instrument width
    :math:`\sqrt{\sigma_{\rm inst}^2-\sigma_{\rm lib}^2}` rather than
    the undeconvolved :math:`\sigma_{\rm inst}`: an approximation
    bounded by the ratio :math:`\sigma_{\rm lib}/\sigma_{\rm inst}`
    (how much of the instrument width the library subtraction removes),
    replacing what was previously a :math:`\sigma_v`-sized error -- for
    any instrument where :math:`\sigma_v \gtrsim \sigma_{\rm lib}`
    (the common case: galaxy LOSVDs of 100-400 km/s against SSP
    libraries resolved to 15-90 km/s) this is strictly smaller. The
    existing build-time warning for :math:`\sigma_{\rm inst} <
    \sigma_{\rm lib}` (the deficit clamped to zero in
    :func:`~tengri.observation.spectrum.apply_lsf`) is unchanged by
    this split.

    **Fallback.** When no IGM component is configured (``igm_trans`` is
    ``None``, a structural/build-time property, never a traced branch),
    :math:`T\equiv 1` and there is nothing for the physical order to
    improve on: this function takes the pre-#2589 single-kernel path
    unchanged, bit-for-bit.

    Three LSF cases (both the IGM-present and IGM-absent branches):

    - ``resolution_matrix`` given (DESI/PFS spectro-perfectionism): the
      matrix already IS the measured instrument response, so there is no
      scalar ``resolution`` for ``lsf_scale`` to rescale -- ``lsf_scale``
      does not reach this branch (see
      ``test_lsf_scale_excluded_from_banded_path`` for why, and
      :func:`~tengri.observation.banded.deconvolve_library_lsf` for how the
      library term is removed from the matrix itself, at build time, before
      it ever reaches here). The #2519 split still applies: the stellar
      piece is broadened by ``sigma_v_kms`` before ``R @ model`` (pre-IGM,
      when IGM is configured; on the resampled model otherwise, the matrix
      has no galaxy-kinematics term of its own, #2506); the instrument-only
      piece is not. Because ``R`` is linear, ``R @ stellar_broadened + R @
      instrument_only`` is computed as two calls to the unchanged
      single-kernel :func:`~tengri.observation.spectrum.project_spectrum`
      banded branch and summed -- equal to ``R @ (stellar_broadened +
      instrument_only)`` exactly.
    - ``resolution`` is ``None``: no instrument kernel is configured.
      ``sigma_v_kms`` broadens the stellar group at library resolution on the
      ln-lambda lattice (#3436), and the instrument-only group takes no broadening.
      ``sigma_lib_kms`` and ``lsf_scale`` have no effect.
    - Otherwise, the default Gaussian LSF path: the stellar piece gets the
      full kernel (:math:`\sigma_v,\sigma_{\rm inst}\cdot\text{lsf\_scale},
      \sigma_{\rm lib}`); the instrument-only piece gets
      :math:`\sigma_{\rm inst}\cdot\text{lsf\_scale}` alone.

    In every branch, calibration (when ``cal_coeffs`` is given) is applied
    once, on the summed flux -- an instrument systematic on the total
    observed spectrum, never per physical component.

    Parameters
    ----------
    state : ForwardState
        Orchestrator output; reads ``state.derived["sed_nebular"]`` /
        ``["sed_shock"]`` / ``["sed_agn_lines_attenuated"]`` (see
        ``_split_stellar_and_instrument_only_sed``).
    sed_rest : ndarray, shape (n_wave,)
        Full rest-frame SED *without* IGM transmission folded in
        (``state.sed_intrinsic``).
    igm_trans : ndarray, shape (n_wave,), or None
        Observed-frame IGM transmission on the rest grid (``None`` when no
        IGM component is configured, the structural fallback above).
    wave_rest : ndarray, shape (n_wave,)
        Rest-frame wavelength grid [Angstrom].
    wave_obs : ndarray, shape (n_pix,)
        Observed-frame pixel wavelength grid [Angstrom].
    redshift : float
        Source redshift z.
    dl_cm : float
        Luminosity distance [cm].
    resolution : float, ndarray, or None
        Spectral resolution :math:`R(\lambda)`. ``None`` skips the LSF.
    sigma_lib_kms : float or ndarray
        SSP library resolution [km/s] (flat or per-pixel curve).
    sigma_v_kms : float, default 0.0
        Stellar velocity dispersion [km/s]; reaches the stellar kernel only.
    lsf_scale : float, default 1.0
        Multiplicative scale on :math:`\sigma_{\rm inst}(\lambda)` (#2526);
        applied to both Gaussian kernels, not to the banded path.
    n_bins : int, default 16
        Piecewise-constant LSF bin count (Gaussian path) / sigma_v
        broadening bin count (banded path, and the pre-IGM stellar
        convolution of the IGM-present branch).
    cal_coeffs : ndarray or None
        Calibration polynomial coefficients; ``None`` skips calibration.
    cal_wave_range : tuple[float, float] or None
        Calibration polynomial normalization range.
    conserving : bool, default False
        Flux-conserving resample instead of point interpolation.
    resolution_matrix : BandedMatrix or None
        Banded instrument-response operator; when given, replaces the
        Gaussian LSF (see the banded case above).
    lsf_pad_pixels : int or None, optional
        Static padding [pixels] for the observed-grid LSF (see
        :func:`~tengri.observation.spectrum.apply_lsf`). ``None`` derives it from the
        grid and the kernel sigma. The rest-grid sigma_v pass always derives its own
        padding from the rest grid.
    window_z : float or None, optional
        Concrete redshift at which the rest-grid sigma_v pass is cropped to the
        observed window (#2832). It must equal ``redshift`` at run time: the caller
        asserts this, because a traced ``redshift`` cannot be checked here. ``None``
        (or a traced grid) keeps the full-grid pass.
    nebular_lines : bool, default True
        ``False`` drops the nebular emission lines from the spectrum
        (``Spectroscopy(nebular_lines=False)``): the attenuated line light
        :math:`f\,S_{\rm neb}` is subtracted from the instrument-only group,
        where :math:`f` is ``state.derived["nebular_line_frac"]`` and
        :math:`S_{\rm neb}` the dust-republished ``sed_nebular``. The stellar
        piece is computed as before, so the stellar light is untouched. Exact
        because the dust components that republish ``sed_nebular`` multiply it
        by one transmission, so the line share is the same before and after
        the screen. A Python flag, fixed at build time.
    flux_unit_log2 : int, optional
        log2 of a static factor on the returned observed-frame flux (#1388). A fit passes
        :func:`~tengri.utils.scale.flux_unit_log2`; 0, the default, returns
        erg/s/cm²/Hz.

    Returns
    -------
    ndarray, shape (n_pix,)
        Observed spectral flux density [erg/s/cm^2/Hz].

    Notes
    -----
    **JIT-compatible**: yes, same structural (pre-trace) None/object
    branches as :func:`~tengri.observation.spectrum.project_spectrum`;
    ``igm_trans is None`` is likewise structural (which components are in
    the chain is fixed at model-build time).

    **Cross-code comparison (#2589).** Prospector applies the mean-IGM
    transmission inside the FSPS call, before ``smoothspec`` convolves with
    the stellar velocity dispersion (``prospect.sources.CSPSpecBasis`` /
    ``SpecModel.predict_init``, Johnson et al. 2021 [1]_); BAGPIPES applies
    its IGM transmission before the velocity-dispersion convolution in
    ``model_galaxy._calculate_full_spectrum`` (Carnall et al. 2018 [2]_).
    tengri applies stellar kinematics first instead: the Lyman-limit and
    Lyman-:math:`\alpha`-forest edges (Inoue et al. 2014 [3]_; Madau 1995
    [4]_) are imprinted on the galaxy's already-kinematically-broadened
    light along the line of sight, external to the galaxy, and are only
    smeared afterward by the instrument -- the order used throughout the
    Lyman-break galaxy spectroscopy literature (e.g. Steidel et al. 1996
    [5]_, 2003 [6]_: the forest/break is measured on the observed spectrum,
    the galaxy's own velocity dispersion is a separate, narrower kinematic
    measurement made from unrelated absorption/emission features).

    References
    ----------
    .. [1] Johnson, B. D., Leja, J., Conroy, C., & Speagle, J. S. (2021).
           "Stellar Population Inference with Prospector."
           ApJS, 254, 22. arXiv:2012.01426.
    .. [2] Carnall, A. C., McLure, R. J., Dunlop, J. S., & Davé, R. (2018).
           "Inferring the star formation histories of massive quiescent
           galaxies with BAGPIPES: evidence for multiple quenching
           mechanisms." MNRAS, 480, 4379. arXiv:1712.04452.
    .. [3] Inoue, A. K., Shimizu, I., Iwata, I., & Tanaka, M. (2014).
           "An updated analytic model for attenuation by the intergalactic
           medium." MNRAS, 442, 1805. arXiv:1402.0677.
    .. [4] Madau, P. (1995). "Radiative transfer in a clumpy universe: the
           colors of high-redshift galaxies." ApJ, 441, 18.
    .. [5] Steidel, C. C., Giavalisco, M., Pettini, M., Dickinson, M., &
           Adelberger, K. L. (1996). "Spectroscopic Confirmation of a
           Population of Normal Star-forming Galaxies at Redshifts z > 3."
           ApJ, 462, L17.
    .. [6] Steidel, C. C., Adelberger, K. L., Shapley, A. E., Pettini, M.,
           Dickinson, M., & Giavalisco, M. (2003). "Lyman Break Galaxies at
           Redshift z ~ 3: Survey Description and Full Data Set."
           ApJ, 592, 728. arXiv:astro-ph/0305378.
    """
    # #1388: ``sed_rest`` is hat = L_nu / U, so the 1/(4 pi d_L^2) flux scale needs U more.
    dl_cm = unit_distance(dl_cm, getattr(state, "sed_unit_log10", 0.0), flux_unit_log2)
    from tengri.observation.spectrum import (
        _serves_on_lattice,
        broaden_velocity_only,
        broaden_velocity_only_window,
        compute_spectrum_lattice_lsf,
        point_lattice_span,
        project_spectrum,
        rest_grid_observed_window,
    )

    # A photoionized backend publishes ``lyc_transmission`` whenever it masked
    # the Lyman continuum, so the SED is a step at the Lyman edge: read the
    # straddling model cell as that step, as photometry does (#2447).
    derived = getattr(state, "derived", None)
    has_lyc_edge = derived is not None and derived.get("lyc_transmission") is not None
    # Rest-frame line light to drop from the instrument-only group (None keeps the lines).
    lines_rest = None if nebular_lines else _nebular_lines_rest_sed(state)
    # Whether any instrument-only light exists at all, decided structurally (#3868):
    # a template-mode (baked-in) nebular publishes no ``sed_nebular``, and a model
    # without shock / AGN lines / line contribution then has nothing for the
    # instrument-only projection to act on, so that projection is skipped entirely
    # instead of integrating a zero array through the LSF lattice.
    has_instrument_only = _has_instrument_only_group(state)

    if z_window is None and window_z is not None:
        z_window = (float(window_z), float(window_z))
    if _serves_on_lattice(resolution, resolution_matrix, sigma_v_kms):
        # No instrument kernel: sigma_v and the IGM act on the ln-lambda lattice (#3436).
        return _project_stellar_on_lattice(
            state,
            sed_rest,
            igm_trans,
            wave_rest,
            wave_obs,
            redshift,
            dl_cm,
            sigma_v_kms=sigma_v_kms,
            lines_rest=lines_rest,
            z_window=z_window,
            lattice_window=lattice_window,
            conserving=conserving,
            has_lyc_edge=has_lyc_edge,
            cal_coeffs=cal_coeffs,
            cal_wave_range=cal_wave_range,
        )

    if igm_trans is None:
        # No IGM component: T=1 everywhere, structurally -- #2589 has nothing
        # to improve on, so this is the pre-#2589 single-kernel path,
        # unchanged, bit-for-bit (the fallback identity the issue requires).
        sed_atten = sed_rest
        if resolution_matrix is not None:
            sed_stellar, sed_instrument_only = _split_stellar_and_instrument_only_sed(
                state, sed_atten, igm_trans
            )
            if lines_rest is not None:
                sed_instrument_only = sed_instrument_only - lines_rest
            flux_stellar = project_spectrum(
                sed_stellar,
                wave_rest,
                wave_obs,
                redshift,
                dl_cm,
                resolution=resolution,
                sigma_lib_kms=sigma_lib_kms,
                n_bins=n_bins,
                lsf_pad_pixels=lsf_pad_pixels,
                sigma_v_kms=sigma_v_kms,
                cal_coeffs=None,
                conserving=conserving,
                has_lyc_edge=has_lyc_edge,
                resolution_matrix=resolution_matrix,
                z_window=z_window,
                lattice_window=lattice_window,
            )
            if has_instrument_only:
                flux_instrument_only = project_spectrum(
                    sed_instrument_only,
                    wave_rest,
                    wave_obs,
                    redshift,
                    dl_cm,
                    resolution=resolution,
                    sigma_lib_kms=sigma_lib_kms,
                    n_bins=n_bins,
                    lsf_pad_pixels=lsf_pad_pixels,
                    sigma_v_kms=0.0,
                    cal_coeffs=None,
                    conserving=conserving,
                    has_lyc_edge=has_lyc_edge,
                    resolution_matrix=resolution_matrix,
                    z_window=z_window,
                    lattice_window=lattice_window,
                )
                flux = flux_stellar + flux_instrument_only
            else:
                flux = flux_stellar
        elif resolution is None:
            flux = project_spectrum(
                sed_atten if lines_rest is None else sed_atten - lines_rest,
                wave_rest,
                wave_obs,
                redshift,
                dl_cm,
                resolution=None,
                sigma_lib_kms=sigma_lib_kms,
                n_bins=n_bins,
                lsf_pad_pixels=lsf_pad_pixels,
                sigma_v_kms=sigma_v_kms,
                cal_coeffs=None,
                conserving=conserving,
                has_lyc_edge=has_lyc_edge,
                z_window=z_window,
                lattice_window=lattice_window,
            )
        else:
            sed_stellar, sed_instrument_only = _split_stellar_and_instrument_only_sed(
                state, sed_atten, igm_trans
            )
            if lines_rest is not None:
                sed_instrument_only = sed_instrument_only - lines_rest
            resolution_scaled = resolution / lsf_scale
            flux_stellar = project_spectrum(
                sed_stellar,
                wave_rest,
                wave_obs,
                redshift,
                dl_cm,
                resolution=resolution_scaled,
                sigma_lib_kms=sigma_lib_kms,
                n_bins=n_bins,
                lsf_pad_pixels=lsf_pad_pixels,
                sigma_v_kms=sigma_v_kms,
                cal_coeffs=None,
                conserving=conserving,
                has_lyc_edge=has_lyc_edge,
                z_window=z_window,
                lattice_window=lattice_window,
            )
            if has_instrument_only:
                flux_instrument_only = project_spectrum(
                    sed_instrument_only,
                    wave_rest,
                    wave_obs,
                    redshift,
                    dl_cm,
                    resolution=resolution_scaled,
                    sigma_lib_kms=0.0,
                    n_bins=n_bins,
                    lsf_pad_pixels=lsf_pad_pixels,
                    sigma_v_kms=0.0,
                    cal_coeffs=None,
                    conserving=conserving,
                    has_lyc_edge=has_lyc_edge,
                    z_window=z_window,
                    lattice_window=lattice_window,
                )
                flux = flux_stellar + flux_instrument_only
            else:
                flux = flux_stellar
    else:
        # IGM present: #2589 three-stage split. sigma_v broadens the
        # stellar piece first (rest grid, pre-IGM); igm_trans then
        # multiplies the already-broadened stellar piece and the
        # (unbroadened) nebular/shock piece alike; the instrument stage
        # gets sigma_v_kms=0.0 on both (already applied / never applicable).
        sed_stellar_rest, sed_instrument_only_rest = (
            _split_stellar_and_instrument_only_sed_pre_igm(state, sed_rest)
        )
        span = (
            point_lattice_span(wave_obs, redshift, z_window, lattice_window)
            if resolution is not None and resolution_matrix is None
            else None
        )
        if (
            resolution is not None
            and resolution_matrix is None
            and (span is not None or not conserving)
        ):
            # A Gaussian instrument: the dispersion, the IGM and the instrument kernel act
            # on the ln-lambda lattice, in that order, before the pixels are read (#3451,
            # #3500). Without a lattice only the point readout has a closed form.
            if lines_rest is not None:
                sed_instrument_only_rest = sed_instrument_only_rest - lines_rest
            resolution_scaled = resolution / lsf_scale
            flux = compute_spectrum_lattice_lsf(
                sed_stellar_rest,
                wave_rest,
                wave_obs,
                redshift,
                dl_cm,
                resolution=resolution_scaled,
                span=span,
                sigma_lib_kms=sigma_lib_kms,
                sigma_v_kms=sigma_v_kms,
                igm_rest=igm_trans,
                n_bins=n_bins,
                has_lyc_edge=has_lyc_edge,
                conserving=conserving,
            )
            # An absent group is a zero scalar here, so its lattice pass is skipped.
            if _has_instrument_only_group(state):
                flux = flux + compute_spectrum_lattice_lsf(
                    sed_instrument_only_rest,
                    wave_rest,
                    wave_obs,
                    redshift,
                    dl_cm,
                    resolution=resolution_scaled,
                    span=span,
                    sigma_lib_kms=0.0,
                    sigma_v_kms=0.0,
                    igm_rest=igm_trans,
                    n_bins=n_bins,
                    has_lyc_edge=has_lyc_edge,
                    conserving=conserving,
                )
        else:
            # The rest-grid pass only has to be exact where the observed grid reads it (#2832):
            # with a concrete ``window_z`` and concrete grids, broaden the rest-frame window the
            # observed range maps into, leaving the rest unbroadened. ``window_z=None`` or a
            # traced grid keeps the full-grid pass.
            window = (
                None
                if window_z is None
                else rest_grid_observed_window(wave_rest, wave_obs, window_z)
            )
            if window is None:
                sed_stellar_v = broaden_velocity_only(
                    sed_stellar_rest, wave_rest, sigma_v_kms, n_bins
                )
            else:
                sed_stellar_v = broaden_velocity_only_window(
                    sed_stellar_rest, wave_rest, sigma_v_kms, n_bins, *window
                )
            sed_stellar = sed_stellar_v * igm_trans
            sed_instrument_only = sed_instrument_only_rest * igm_trans
            if lines_rest is not None:
                sed_instrument_only = sed_instrument_only - lines_rest * igm_trans

            if resolution_matrix is not None:
                flux_stellar = project_spectrum(
                    sed_stellar,
                    wave_rest,
                    wave_obs,
                    redshift,
                    dl_cm,
                    resolution=resolution,
                    sigma_lib_kms=sigma_lib_kms,
                    n_bins=n_bins,
                    lsf_pad_pixels=lsf_pad_pixels,
                    sigma_v_kms=0.0,
                    cal_coeffs=None,
                    conserving=conserving,
                    has_lyc_edge=has_lyc_edge,
                    resolution_matrix=resolution_matrix,
                    z_window=z_window,
                    lattice_window=lattice_window,
                )
                if has_instrument_only:
                    flux_instrument_only = project_spectrum(
                        sed_instrument_only,
                        wave_rest,
                        wave_obs,
                        redshift,
                        dl_cm,
                        resolution=resolution,
                        sigma_lib_kms=sigma_lib_kms,
                        n_bins=n_bins,
                        lsf_pad_pixels=lsf_pad_pixels,
                        sigma_v_kms=0.0,
                        cal_coeffs=None,
                        conserving=conserving,
                        has_lyc_edge=has_lyc_edge,
                        resolution_matrix=resolution_matrix,
                        z_window=z_window,
                        lattice_window=lattice_window,
                    )
                    flux = flux_stellar + flux_instrument_only
                else:
                    flux = flux_stellar
            elif resolution is None:
                flux = project_spectrum(
                    sed_stellar + sed_instrument_only,
                    wave_rest,
                    wave_obs,
                    redshift,
                    dl_cm,
                    resolution=None,
                    sigma_lib_kms=sigma_lib_kms,
                    n_bins=n_bins,
                    lsf_pad_pixels=lsf_pad_pixels,
                    sigma_v_kms=0.0,
                    cal_coeffs=None,
                    conserving=conserving,
                    has_lyc_edge=has_lyc_edge,
                    z_window=z_window,
                    lattice_window=lattice_window,
                )
            else:
                resolution_scaled = resolution / lsf_scale
                flux_stellar = project_spectrum(
                    sed_stellar,
                    wave_rest,
                    wave_obs,
                    redshift,
                    dl_cm,
                    resolution=resolution_scaled,
                    sigma_lib_kms=sigma_lib_kms,
                    n_bins=n_bins,
                    lsf_pad_pixels=lsf_pad_pixels,
                    sigma_v_kms=0.0,
                    cal_coeffs=None,
                    conserving=conserving,
                    has_lyc_edge=has_lyc_edge,
                    z_window=z_window,
                    lattice_window=lattice_window,
                )
                if has_instrument_only:
                    flux_instrument_only = project_spectrum(
                        sed_instrument_only,
                        wave_rest,
                        wave_obs,
                        redshift,
                        dl_cm,
                        resolution=resolution_scaled,
                        sigma_lib_kms=0.0,
                        n_bins=n_bins,
                        lsf_pad_pixels=lsf_pad_pixels,
                        sigma_v_kms=0.0,
                        cal_coeffs=None,
                        conserving=conserving,
                        has_lyc_edge=has_lyc_edge,
                        z_window=z_window,
                        lattice_window=lattice_window,
                    )
                    flux = flux_stellar + flux_instrument_only
                else:
                    flux = flux_stellar

    if cal_coeffs is not None:
        from tengri.observation.calibration import apply_calibration

        wmin, wmax = (
            cal_wave_range if cal_wave_range is not None else (wave_obs.min(), wave_obs.max())
        )
        flux = apply_calibration(flux, wave_obs, cal_coeffs, wmin, wmax)
    return flux


def _require_dust_tables(state, *tables) -> None:
    """Refuse a table projection whose dust published a screen but no band or pixel table."""
    if state.derived.get("sed_dust_attenuated") is None:
        return
    if all(table is None for table in tables):
        from tengri.config.exceptions import PrecomputeRefusal

        raise PrecomputeRefusal(
            "This model's dust attenuation publishes no transmission at the bands or "
            "pixels, so the precomputed tables would return unreddened light. Use the "
            "exact path: approx=None."
        )


@dataclasses.dataclass(frozen=True)
class Observation:
    """Unified observation configuration.

    Composes optional photometric, spectroscopic, and noise model
    configurations. At least one of ``photometry`` or ``spectroscopy``
    must be provided.

    Parameters
    ----------
    photometry : Photometry or None
        Photometric filter configuration.
    spectroscopy : Spectroscopy or None
        Spectroscopic instrument configuration.
    line_treatment : LineTreatment
        Emission-line treatment (mode, catalog, priors, kinematic groups). Default: off.
    noise : NoiseModel or None
        Noise model configuration (calibration floor, Student-t dof).
    line_fluxes : LineFluxData or None
        Observed emission line fluxes for direct fitting.
        When provided, the likelihood includes an additive chi-squared
        term comparing model line luminosities against these fluxes.

    Returns
    -------
    Observation
        Validated observation container with at least one data modality.

    Attributes
    ----------
    photometry : Photometry or None
        Photometric filter configuration.
    spectroscopy : Spectroscopy or None
        Spectroscopic instrument configuration.
    line_treatment : LineTreatment
        Emission-line treatment (mode, catalog, priors, kinematic groups). Default: off.
    noise : NoiseModel or None
        Noise model configuration.
    line_fluxes : LineFluxData or None
        Observed emission line fluxes.
    spectral_indices : SpectralIndexData or None
        Observed spectral indices for fitting.

    Notes
    -----
    A frozen, immutable dataclass that serves as a declarative container
    for all observation metadata. Inspired by Synthesizer's Instrument
    pattern, adapted for tengri's differentiable context.

    Examples
    --------
    Photometry-only::

        obs = Observation(
            photometry=Photometry.from_names(["sdss_r", "sdss_i"]),
        )

    Joint photometry + spectroscopy::

        obs = Observation(
            photometry=Photometry.from_names(["jwst_f200w", "jwst_f356w"]),
            spectroscopy=Spectroscopy(wave_obs=wave_obs, instrument="jwst_nirspec_prism"),
            noise=NoiseModel(noise_frac_cal=Uniform(0.01, 0.15)),
        )

    """

    photometry: Photometry | None = None
    spectroscopy: Spectroscopy | None = None
    line_treatment: LineTreatment = dataclasses.field(default_factory=LineTreatment)
    noise: NoiseModel | None = None
    line_fluxes: LineFluxData | None = None
    spectral_indices: SpectralIndexData | None = None
    line_ratios: LineRatioData | None = None
    lines: object | None = None

    def __post_init__(self):
        # Emit one-shot deprecation warning for value-carrying fields
        global _OBSERVATION_DEPRECATION_WARNED
        if not _OBSERVATION_DEPRECATION_WARNED and (
            self.line_fluxes is not None
            or self.spectral_indices is not None
            or self.line_ratios is not None
        ):
            import warnings

            warnings.warn(
                "Observation(line_fluxes=...) / spectral_indices=... / "
                "line_ratios=... carries measured values on the instrument schema "
                "and is deprecated: declare WHICH lines with "
                "lines=LineList.from_names([...]) and supply the VALUES per galaxy "
                "via Data(lines=...). See #1321.",
                DeprecationWarning,
                stacklevel=2,
            )
            _OBSERVATION_DEPRECATION_WARNED = True

        if (
            self.photometry is None
            and self.spectroscopy is None
            and self.line_fluxes is None
            and self.spectral_indices is None
            and self.line_ratios is None
        ):
            raise ValueError(
                "Observation requires at least one of photometry, spectroscopy, "
                "line_fluxes, line_ratios, or spectral_indices."
            )
        if (
            self.line_treatment.mode != "off"
            and self.spectroscopy is None
            and self.photometry is None
        ):
            raise ValueError(
                f"LineTreatment(mode={self.line_treatment.mode!r}) fits emission lines in "
                "the spectrum or the bands, but this Observation has neither spectroscopy "
                "nor photometry: the line parameters would register and nothing would read "
                "them. Add spectroscopy=Spectroscopy(...) or photometry=Photometry(...), or "
                "leave mode='off'."
            )
        self._check_zero_point_partners()

    def _check_zero_point_partners(self) -> None:
        """Refuse the settings that cannot be combined with photometric zero points."""
        zero_points = None if self.photometry is None else self.photometry.calibration
        if zero_points is None:
            return
        if self.line_treatment.mode != "off":
            raise ParameterError(
                "Photometry(calibration=ZeroPoints(...)) cannot be combined with "
                f"LineTreatment(mode={self.line_treatment.mode!r}): the line amplitudes are "
                "added to the bands without the zero-point factor. Use mode='off', or leave "
                "the zero points out."
            )
        floor = 0.0 if self.noise is None else self.noise.noise_frac_cal
        if zero_points.marginalize and (isinstance(floor, Distribution) or np.any(floor)):
            raise ParameterError(
                "ZeroPoints(marginalize=True) and NoiseModel(noise_frac_cal=...) both add a "
                "fraction of the model flux to the band errors, so together they count it "
                "twice. Keep one of them."
            )

    def cache_key(self) -> tuple:
        """Return a hashable cache key for this observation configuration.

        Returns
        -------
        tuple
            Cache key derived from nested observation configurations.

        Notes
        -----
        All fields are included by content; nested objects delegate to their
        own cache_key() methods, and None stays None.
        """
        return derive_key(self, _OBSERVATION_CACHE_KEY_POLICY)

    @property
    def can_do_photometry(self) -> bool:
        """Whether photometric filters are configured.

        Returns
        -------
        bool
            True if photometry is configured.

        Notes
        -----
        Query method for capability checking. Safe to call even if
        photometry was not provided to this Observation.

        """
        return self.photometry is not None

    @property
    def can_do_spectroscopy(self) -> bool:
        """Whether a spectroscopic wavelength grid is configured.

        Returns
        -------
        bool
            True if spectroscopy is configured.

        Notes
        -----
        Query method for capability checking. Safe to call even if
        spectroscopy was not provided to this Observation.

        """
        return self.spectroscopy is not None

    @property
    def has_line_fluxes(self) -> bool:
        """Whether observed emission line fluxes are configured.

        Returns
        -------
        bool
            True if line flux data is configured.

        Notes
        -----
        Query method for capability checking. Safe to call even if
        line fluxes were not provided to this Observation.

        """
        return self.line_fluxes is not None

    @property
    def has_spectral_indices(self) -> bool:
        """Whether observed spectral indices are configured.

        Returns
        -------
        bool
            True if spectral index data is configured.

        Notes
        -----
        Query method for capability checking. Safe to call even if
        spectral indices were not provided to this Observation.

        """
        return self.spectral_indices is not None

    @property
    def has_line_ratios(self) -> bool:
        """Whether observed emission line ratios are configured.

        Returns
        -------
        bool
            True if line ratio data is configured.
        """
        return self.line_ratios is not None

    @property
    def is_joint(self) -> bool:
        """Whether both photometry and spectroscopy are configured.

        Returns
        -------
        bool
            True if both photometry and spectroscopy are present.

        Notes
        -----
        Convenience predicate for detecting joint photometry+spectroscopy
        fitting (vs. photometry-only or spectroscopy-only).

        """
        return self.can_do_photometry and self.can_do_spectroscopy

    @property
    def data_type(self) -> str:
        """Inferred data type string (photometry/spectroscopy/joint).

        Returns
        -------
        str
            One of ``"photometry"``, ``"spectroscopy"``, or ``"joint"``.

        Notes
        -----
        Returns a string representation of the configured data types,
        useful for logging and dispatch logic.

        """
        if self.is_joint:
            return "joint"
        elif self.can_do_photometry:
            return "photometry"
        else:
            return "spectroscopy"

    # ── Data dimensions ───────────────────────────────────────────

    @property
    def n_data_phot(self) -> int:
        """Number of photometric data points (filters).

        Returns
        -------
        int
            Number of filters, or 0 if no photometry configured.

        Notes
        -----
        Returns 0 safely if photometry is not configured; may be used in
        conditional logic without prior capability checks.

        """
        return self.photometry.n_filters if self.photometry else 0

    @property
    def n_data_spec(self) -> int:
        """Number of spectroscopic data points (pixels).

        Returns
        -------
        int
            Number of spectral pixels, or 0 if no spectroscopy configured.

        Notes
        -----
        Returns 0 safely if spectroscopy is not configured; may be used in
        conditional logic without prior capability checks.

        """
        return self.spectroscopy.n_pixels if self.spectroscopy else 0

    @property
    def n_data_lines(self) -> int:
        """Number of emission line flux data points.

        Returns
        -------
        int
            Number of emission lines, or 0 if no line flux data configured.

        Notes
        -----
        Returns 0 safely if line flux data is not configured; may be used
        in conditional logic without prior capability checks.

        """
        return self.line_fluxes.n_lines if self.line_fluxes else 0

    @property
    def n_data_indices(self) -> int:
        """Number of spectral index data points.

        Returns
        -------
        int
            Number of spectral indices, or 0 if no index data configured.

        Notes
        -----
        Returns 0 safely if spectral index data is not configured; may be
        used in conditional logic without prior capability checks.

        """
        return self.spectral_indices.n_indices if self.spectral_indices else 0

    @property
    def n_data_ratios(self) -> int:
        """Number of emission line ratio data points.

        Returns 0 safely if no line ratio data is configured.
        """
        return self.line_ratios.n_ratios if self.line_ratios else 0

    @property
    def n_data(self) -> int:
        """Total number of data points.

        Returns
        -------
        int
            Sum of all photometric, spectroscopic, line flux, line ratio,
            and spectral index data points.

        Notes
        -----
        Aggregates counts across all observation modalities. Useful for
        data dimensionality checks and prior/posterior shape validation.

        """
        return (
            self.n_data_phot
            + self.n_data_spec
            + self.n_data_lines
            + self.n_data_indices
            + self.n_data_ratios
        )

    # ── Data packing / unpacking ──────────────────────────────────

    def pack_data(
        self,
        phot: jnp.ndarray | None = None,
        spec: jnp.ndarray | None = None,
    ) -> jnp.ndarray:
        """Concatenate photometry and spectroscopy data in canonical order.

        Validates array shapes against the observation configuration.
        Canonical order: ``[photometry, spectroscopy]``.

        Parameters
        ----------
        phot : array or None
            Photometric data, shape ``(n_filters,)``.
        spec : array or None
            Spectroscopic data, shape ``(n_pixels,)``.

        Returns
        -------
        jnp.ndarray
            Packed data array, shape ``(n_data,)``.

        Raises
        ------
        ValueError
            If array shapes don't match the observation configuration.

        Notes
        -----
        Both arrays are optional but at least one must be provided and
        configured in the Observation. Useful for likelihood evaluation
        and parameter inference pipelines.

        """
        arrays = []

        if self.can_do_photometry:
            if phot is None:
                raise ValueError("Observation has photometry but phot= was not provided.")
            phot = jnp.asarray(phot)
            if phot.shape != (self.n_data_phot,):
                raise ValueError(
                    f"phot shape {phot.shape} doesn't match expected ({self.n_data_phot},)"
                )
            arrays.append(phot)

        if self.can_do_spectroscopy:
            if spec is None:
                raise ValueError("Observation has spectroscopy but spec= was not provided.")
            spec = jnp.asarray(spec)
            if spec.shape != (self.n_data_spec,):
                raise ValueError(
                    f"spec shape {spec.shape} doesn't match expected ({self.n_data_spec},)"
                )
            arrays.append(spec)

        if len(arrays) == 1:
            return arrays[0]
        return jnp.concatenate(arrays)

    def unpack_prediction(
        self,
        predicted: jnp.ndarray,
    ) -> dict[str, jnp.ndarray]:
        """Split a concatenated prediction into photometry and spectroscopy.

        Inverse of ``pack_data``: reverses the concatenation to extract
        predictions for each observation modality.

        Parameters
        ----------
        predicted : array
            Packed prediction array, shape ``(n_data,)``.

        Returns
        -------
        dict
            Keys are ``"photometry"`` and/or ``"spectroscopy"``, values
            are the corresponding sub-arrays.

        Notes
        -----
        Only keys corresponding to configured observation modalities
        will be present in the returned dictionary.

        """
        result = {}
        idx = 0

        if self.can_do_photometry:
            result["photometry"] = predicted[idx : idx + self.n_data_phot]
            idx += self.n_data_phot

        if self.can_do_spectroscopy:
            result["spectroscopy"] = predicted[idx : idx + self.n_data_spec]

        return result

    # ── Parameter generation ──────────────────────────────────────

    def get_all_params(self) -> dict[str, Distribution]:
        """Collect all observation-driven parameters.

        Merges the sampled zero points of the photometry, the calibration polynomial
        params from spectroscopy config and noise model params from noise config.

        Returns
        -------
        dict
            Parameter name → Distribution mapping. Empty if no observation
            params are needed (e.g. photometry-only with no noise config).

        Notes
        -----
        This method is called by the inference engine to set up the prior
        structure. Observation parameters include calibration coefficients
        and noise model hyperparameters, but not SED or SFH params.

        """
        params: dict[str, Distribution] = zero_point_params(self.photometry)

        if self.spectroscopy is not None:
            params.update(self.spectroscopy.get_calibration_params())

        if self.noise is not None:
            params.update(self.noise.get_params())

        return params

    # ── Observation projection (rest SED → observed fluxes) ───────

    def observe_photometry(self, sed_result, z: float, dl_cm: float) -> jnp.ndarray:
        """Project an observed-frame SED through photometric filters.

        Parameters
        ----------
        sed_result : SEDResult
            Observed-frame SED with ``wavelength`` and ``sed``.
        z : float
            Redshift.
        dl_cm : float
            Luminosity distance [cm].

        Returns
        -------
        jnp.ndarray, shape (n_filters,)
            Photometric fluxes in each filter [erg/s/Hz].

        Notes
        -----
        Requires photometry to be configured. Computes rest-frame wavelengths
        from the observed-frame input and integrates the SED against each
        filter transmission curve.

        """
        if self.photometry is None:
            raise ValueError("No photometry configured in this Observation.")

        from tengri.observation.photometry import compute_flux_density

        wave_rest = sed_result.wavelength / (1.0 + z)
        fluxes = []
        for fw, ft in zip(self.photometry.filter_waves, self.photometry.filter_trans):
            f = compute_flux_density(
                sed_result.sed, wave_rest, fw, ft, z, dl_cm, convention=self.photometry.convention
            )
            fluxes.append(f)
        return jnp.array(fluxes)

    @staticmethod
    def _resolve_observed_grid_conserving(
        spectroscopy: Spectroscopy, wavelength, wave_rest, z, resample_z_ref
    ) -> bool:
        """Decide ``resample`` for :meth:`observe_spectrum` from a concrete reference (#3701).

        With ``resample_z_ref`` the rest grid of the decision is ``wavelength / (1 +
        resample_z_ref)``, so a ``wavelength`` that follows a traced ``z`` has no
        grid to read and raises under ``"auto"``. Without it the decision is made
        at ``z``, which :func:`static_redshift` refuses to read when traced.
        """
        if resample_z_ref is None:
            return spectroscopy.resolve_conserving(
                wave_rest, static_redshift(z, spectroscopy.resample)
            )
        if spectroscopy.resample == "auto" and isinstance(wavelength, jax.core.Tracer):
            from tengri.config.exceptions import ParameterError

            raise ParameterError(
                "resample='auto' needs the concrete model grid at resample_z_ref, but "
                "sed_result.wavelength is traced (it follows a traced redshift). Decide "
                "outside the transform and pass conserving=, or set resample='point' or "
                "'conserving'."
            )
        grid = (
            wave_rest
            if spectroscopy.resample != "auto"
            else np.asarray(wavelength) / (1.0 + resample_z_ref)
        )
        return spectroscopy.resolve_conserving(grid, resample_z_ref)

    def observe_spectrum(
        self,
        sed_result,
        z: float,
        dl_cm: float,
        sigma_v_kms: float = 0.0,
        cal_coeffs: jnp.ndarray | None = None,
        sigma_lib_curve: tuple[jnp.ndarray, jnp.ndarray] | None = None,
        resample_z_ref: float | None = None,
        conserving: bool | None = None,
    ) -> jnp.ndarray:
        """Project an observed-frame SED onto spectroscopic pixel grid.

        Parameters
        ----------
        sed_result : SEDResult
            Observed-frame SED with ``wavelength`` and ``sed``.
        z : float
            Redshift.
        dl_cm : float
            Luminosity distance [cm].
        sigma_v_kms : float, optional
            Intrinsic velocity dispersion [km/s]. Default 0.0.
        cal_coeffs : ndarray, shape (order,), or None, optional
            Calibration polynomial coefficients to apply after LSF.
            If ``None`` (default), no calibration is applied.
        sigma_lib_curve : tuple[ndarray, ndarray] or None, optional
            ``(ssp_wave_rest, ssp_resolution_kms)`` [Angstrom], [km/s] from
            the loaded SSP grid's :attr:`~tengri.SSPData.ssp_resolution_kms`.
            When given, overrides
            ``self.spectroscopy.sigma_lib_kms`` with this per-wavelength
            curve, interpolated onto the observed pixel grid mapped into
            the rest frame. ``None`` (default) keeps the flat scalar.
        resample_z_ref : float, optional
            Redshift at which ``resample="auto"`` is decided. Needed when ``z``
            is traced and the mode is ``"auto"``; the rest-frame grid of the
            decision is then ``sed_result.wavelength / (1 + resample_z_ref)``,
            which must be concrete. Default ``None`` (decide at ``z``).
        conserving : bool, optional
            The flux-conserving decision, made outside the transform (as in
            :meth:`predict`). It replaces the decision from ``resample_z_ref`` and
            ``z``, and is the way to decide when ``sed_result.wavelength`` follows a
            traced ``z``. Default ``None`` (decide here).

        Returns
        -------
        jnp.ndarray, shape (n_pixels,)
            Spectroscopic flux at each pixel [erg/s/cm^2/Hz].

        Raises
        ------
        ParameterError
            If ``resample="auto"`` is to be decided here and there is no concrete
            reference: ``z`` is traced and ``resample_z_ref`` is not given, or
            ``sed_result.wavelength`` is traced and ``conserving`` is not given.

        Notes
        -----
        Takes one pre-combined array and applies a single kernel to it, so
        with ``sigma_v_kms > 0`` or nebular lines it does not reproduce the
        model path (:meth:`predict`) to rounding.

        Requires spectroscopy to be configured. Applies LSF convolution
        if a resolution profile is specified. Applies flux-calibration
        polynomial if ``cal_coeffs`` is provided. Returns data ready for
        likelihood evaluation against observed spectra.
        """
        if self.spectroscopy is None:
            raise ValueError("No spectroscopy configured in this Observation.")

        from tengri.observation.spectrum import project_spectrum, resolve_sigma_lib_kms

        wave_rest = sed_result.wavelength / (1.0 + z)
        wave_obs = self.spectroscopy.wave_obs
        if conserving is None:
            conserving = self._resolve_observed_grid_conserving(
                self.spectroscopy, sed_result.wavelength, wave_rest, z, resample_z_ref
            )
        sigma_lib_kms = resolve_sigma_lib_kms(
            wave_obs, z, self.spectroscopy.sigma_lib_kms, sigma_lib_curve
        )
        flux = project_spectrum(
            sed_result.sed,
            wave_rest,
            wave_obs,
            z,
            dl_cm,
            resolution=self.spectroscopy.resolution,
            sigma_lib_kms=sigma_lib_kms,
            sigma_v_kms=sigma_v_kms,
            cal_coeffs=cal_coeffs,
            cal_wave_range=self.spectroscopy.calibration_wave_range,
            conserving=conserving,
            resolution_matrix=self.spectroscopy.resolution_matrix,
        )
        return flux

    # ── Unified projection (ObservationModel Protocol) ────────────

    def spectrum_kernel_kwargs(
        self,
        wave_rest,
        params,
        z,
        *,
        wave_obs=None,
        lsf_resolution=None,
        lsf_sigma_lib_kms=None,
        lsf_sigma_lib_curve=None,
        lsf_n_bins=None,
        resample_z_ref=None,
        conserving=None,
        cal_wave_range=None,
    ):
        """Return ``(wave_obs, kwargs)``: the instrument settings :meth:`predict` projects with.

        Resolves the spectrum's resolution, library dispersion, bin count, resampling mode,
        calibration and banded operator.

        Returns
        -------
        wave_obs : ndarray
            The pixel grid [Angstrom].
        kwargs : dict
            Keywords of ``project_spectrum_kernel_split``: ``resolution``, ``sigma_lib_kms``,
            ``n_bins``, ``cal_coeffs``, ``cal_wave_range``, ``conserving``,
            ``resolution_matrix`` and ``nebular_lines``.
        """
        from tengri.observation.spectrum import resolve_sigma_lib_kms

        spectroscopy = self.spectroscopy
        if spectroscopy is None:
            raise ValueError("No spectroscopy configured in this Observation.")
        wo = wave_obs if wave_obs is not None else spectroscopy.wave_obs
        sigma_lib_flat = (
            lsf_sigma_lib_kms if lsf_sigma_lib_kms is not None else spectroscopy.sigma_lib_kms
        )
        if conserving is None:
            conserving = spectroscopy.resolve_conserving(
                wave_rest,
                static_redshift(z, spectroscopy.resample)
                if resample_z_ref is None
                else resample_z_ref,
                wave_obs=wo,
            )
        return wo, {
            "resolution": (
                lsf_resolution if lsf_resolution is not None else spectroscopy.resolution
            ),
            "sigma_lib_kms": resolve_sigma_lib_kms(wo, z, sigma_lib_flat, lsf_sigma_lib_curve),
            "n_bins": lsf_n_bins if lsf_n_bins is not None else spectroscopy.lsf_n_bins,
            "cal_coeffs": spectroscopy.calibration_coeffs(params),
            "cal_wave_range": (
                cal_wave_range
                if cal_wave_range is not None
                else spectroscopy.calibration_wave_range
            ),
            "conserving": conserving,
            "resolution_matrix": spectroscopy.resolution_matrix,
            "nebular_lines": spectroscopy.nebular_lines,
        }

    def predict(
        self,
        state,
        params,
        *,
        dl_cm=None,
        wave_obs=None,
        sigma_v_kms: float = 0.0,
        lsf_resolution=None,
        lsf_sigma_lib_kms: float | None = None,
        lsf_sigma_lib_curve: tuple[jnp.ndarray, jnp.ndarray] | None = None,
        lsf_n_bins: int | None = None,
        lsf_scale: float = 1.0,
        resample_z_ref: float | None = None,
        conserving: bool | None = None,
        observables_type=None,
        window_z: float | None = None,
        lattice_window: tuple[float | jnp.ndarray | None, int] | None = None,
        flux_unit_log2: int = 0,
    ) -> dict[str, jnp.ndarray]:
        r"""Project an orchestrator :class:`ForwardState` into observable channels.

        Matches the :class:`ObservationModel` Protocol in :mod:`tengri.protocols.observation`.

        Parameters
        ----------
        state : ForwardState
            Orchestrator output. Reads ``state.sed_intrinsic`` (rest-frame
            L_nu in erg/s/Hz) and ``state.wave`` (rest-frame Angstrom).
        params : Mapping[str, jnp.ndarray]
            Parameter dict. Reads ``redshift`` for the cosmology calculation.
        dl_cm : float or jnp.ndarray, optional
            Luminosity distance [cm]. If ``None``, derived from
            ``params["redshift"]`` via :func:`tengri.utils.cosmology.luminosity_distance`.
        wave_obs : jnp.ndarray, optional
            Observed-frame wavelength grid for the spectrum. Defaults to
            ``self.spectroscopy.wave_obs``.
        sigma_v_kms : float, default 0.0
            Velocity dispersion [km/s] for LSF convolution.
        lsf_resolution : float, ndarray, or None
            Override LSF resolution. ``None`` reuses
            ``self.spectroscopy.resolution``.
        lsf_sigma_lib_kms : float, optional
            Override SSP library sigma [km/s]. ``None`` reuses
            ``self.spectroscopy.sigma_lib_kms``. Ignored when
            ``lsf_sigma_lib_curve`` is given.
        lsf_sigma_lib_curve : tuple[ndarray, ndarray] or None, optional
            ``(ssp_wave_rest, ssp_resolution_kms)`` [Angstrom], [km/s] from
            the loaded SSP grid's :attr:`~tengri.SSPData.ssp_resolution_kms`.
            When given, takes priority over ``lsf_sigma_lib_kms``
            / ``self.spectroscopy.sigma_lib_kms``: the per-wavelength curve
            is interpolated onto the observed pixel grid mapped into the
            rest frame and used in place of the flat scalar. ``None``
            (default) keeps the flat-scalar behavior.
        lsf_n_bins : int, optional
            Override piecewise-constant LSF bin count. ``None`` reuses
            ``self.spectroscopy.lsf_n_bins``.
        lsf_scale : float, default 1.0
            Free multiplicative scale on the instrument resolution
            :math:`\sigma_{\rm inst}(\lambda)`, applied before the
            quadrature combination in :func:`~tengri.observation.spectrum.apply_lsf`
            for both the stellar and instrument-only kernels. ``1.0`` (the default) reproduces the
            un-scaled kernel bit-for-bit. Not applied on the
            banded ``resolution_matrix`` path.
        resample_z_ref : float, optional
            Redshift at which ``Spectroscopy.resample="auto"`` compares the
            pixel width with the model grid: the fixed redshift, or the
            lowest redshift of the prior when redshift is free. ``None`` uses
            ``z``; a traced ``z`` with ``"auto"`` and no reference raises
            ``ParameterError``.
        conserving : bool, optional
            The pixel-integral decision when it was already made outside a
            ``vmap``. ``None`` resolves it here from ``state.wave``.
        observables_type : type or None
            If provided, a :class:`typing.NamedTuple` class produced by
            :func:`build_observables_class`. When ``None``, returns a dict.
            When provided, populates and returns an instance
            of this class.
        window_z : float or None, optional
            Concrete redshift for the rest-grid sigma_v window (see
            :func:`project_spectrum_kernel_split`). It must equal the
            redshift of ``state``; ``None`` keeps the full-grid pass.
        flux_unit_log2 : int, optional
            log2 of a static factor on the returned observed-frame flux (#1388). A fit passes
            :func:`~tengri.utils.scale.flux_unit_log2`; 0, the default, returns
            erg/s/cm²/Hz.

        Returns
        -------
        dict[str, jnp.ndarray] or Observables
            When ``observables_type`` is ``None``: Observable channels as dict,
            keyed by which sub-blocks are configured:

            - ``"phot_fnu"`` if :attr:`can_do_photometry`, shape ``(n_filters,)``,
              F_nu [erg/s/cm^2/Hz].
            - ``"spec_fnu"`` if :attr:`can_do_spectroscopy`, shape ``(n_pix,)``,
              F_nu [erg/s/cm^2/Hz].

            When ``observables_type`` is provided: an instance of the passed
            NamedTuple class with fields populated in order: ``phot_fnu``,
            ``phot_rest_fnu``, ``spec_fnu``, ``lines_flux``, ``indices``.

        Notes
        -----
        **JIT-compatible**: yes, same kernels as
        :meth:`observe_photometry` and :meth:`observe_spectrum`.

        Joint observations (``is_joint``) return both keys from a single
        forward pass.

        When ``observables_type`` is provided and the observation has
        ``line_fluxes`` or ``spectral_indices`` configured, raises
        ``NotImplementedError``, those channels are not routed through
        this entry point yet.
        """
        from tengri.cosmology import luminosity_distance
        from tengri.observation.photometry import compute_flux_density_batch, project_photometry

        z = jnp.asarray(require_redshift(params, "observation.observation.predict"))
        if dl_cm is None:
            dl_cm = jnp.asarray(luminosity_distance(z)).reshape(())
        else:
            dl_cm = jnp.asarray(dl_cm)

        sed_rest = state.sed_intrinsic
        wave_rest = state.wave

        # IGM attenuation is an observed-frame transmission the IGM component
        # publishes on the rest grid (``T`` evaluated at ``wave_obs =
        # wave*(1+z)``). Every projection below redshifts the rest SED
        # internally, so attenuating here (once, before projection) is what
        # captures the sharp Lyman break across broad bands and spectral pixels
        # at high redshift (#932); a single per-band effective-wavelength factor
        # would not. ``T`` shares the rest grid with ``sed_rest``, and the key is
        # absent (structural no-op) when IGM is disabled, so low-z / IGM-off
        # models are bit-unchanged.
        #
        # ``igm_trans`` feeds the spectroscopy block ONLY, as the separate
        # ``igm_trans`` argument of ``project_spectrum_kernel_split``, which
        # multiplies it in at the physically correct stage -- after the
        # galaxy's own kinematic broadening, before the instrument LSF
        # (#2589) -- rather than here, up front.
        #
        # The observed-photometry block does NOT use it: ``project_photometry`` reads
        # ``state.sed_intrinsic`` and applies the same transmission itself, so that
        # arbitrary post-build filters (``Prediction.photometry(filters=...)``) go
        # through the identical kernel instead of a copy that could silently omit the
        # IGM factor.
        #
        # The rest-frame-photometry block does NOT use it either (#1115): the IGM is a
        # line-of-sight absorber, not part of the galaxy's rest-frame SED. See there.
        # The Milky Way foreground screen (#3140) is an observed-frame transmission
        # too, so it joins the IGM factor here; the photometric block reads it
        # inside ``project_photometry``.
        from tengri.components.dust.foreground import combine_observed_transmission

        igm_trans = combine_observed_transmission(
            state.derived.get("igm_transmission", None) if state.derived is not None else None,
            state.derived.get("foreground_transmission", None)
            if state.derived is not None
            else None,
        )

        out: dict[str, jnp.ndarray] = {}

        if self.can_do_photometry:
            # ``predict`` is the canonical exact (compositional) path: it
            # integrates ``state.sed_intrinsic`` through each filter without
            # approximation. The precompute LUT path is opt-in via
            # :meth:`predict_via_precomp` (or its callers); this method does
            # NOT fall through to the LUT by default, exact-first is the
            # default semantics for ``observation.predict``.
            out["phot_fnu"] = project_photometry(
                state, params, self.photometry, dl_cm=dl_cm, flux_unit_log2=flux_unit_log2
            )

        if self.can_do_spectroscopy:
            wo, kernel = self.spectrum_kernel_kwargs(
                state.wave,
                params,
                z,
                wave_obs=wave_obs,
                lsf_resolution=lsf_resolution,
                lsf_sigma_lib_kms=lsf_sigma_lib_kms,
                lsf_sigma_lib_curve=lsf_sigma_lib_curve,
                lsf_n_bins=lsf_n_bins,
                resample_z_ref=resample_z_ref,
                conserving=conserving,
            )
            out["spec_fnu"] = project_spectrum_kernel_split(
                state,
                sed_rest,
                igm_trans,
                wave_rest,
                wo,
                z,
                dl_cm,
                sigma_v_kms=sigma_v_kms,
                lsf_scale=lsf_scale,
                window_z=window_z,
                lattice_window=lattice_window,
                flux_unit_log2=flux_unit_log2,
                **kernel,
            )

        # If observables_type is provided, populate and return the NamedTuple.
        # Line fluxes / line ratios / spectral indices are NOT projection
        # observables; they are scalar measurables computed separately
        # (predict_line_fluxes / predict_line_ratios / predict_spectral_indices)
        # and composed into the likelihood via the prediction dict, so their
        # presence on the Observation no longer blocks the projection here.
        if observables_type is not None:
            # Compute phot_rest_fnu: rest-frame photometry at z=0, d_L=10pc
            phot_rest = None
            photometry = self.photometry
            if self.can_do_photometry and photometry is not None:
                from tengri.utils.physics_constants import TEN_PC_CM

                dl_rest = TEN_PC_CM  # 10 pc in cm
                if getattr(state, "sed_unit_log10", 0.0) != 0.0:
                    # #1388: ``sed_rest`` is hat = L_nu / U; d_L / 2**50 (exact) carries the U.
                    dl_rest = dl_rest / 2.0**50
                n_real = photometry.n_filters
                # ``sed_rest``, NOT ``sed_atten`` (#1115). ``phot_rest_fnu`` is the
                # SED reprojected at z=0, d_L=10 pc, the galaxy as it is. The IGM is
                # a line-of-sight absorber *between us and the source*; it is not part
                # of the galaxy's rest-frame SED. Feeding the attenuated SED here made
                # an object's absolute magnitude depend on how far away it happens to
                # be. (The galaxy's own LyC absorption (``neb_fesc``, dust) already
                # lives in ``sed_rest`` and correctly stays.)
                #
                # This projects at z=0, so the filter's OWN wavelengths are read as
                # REST wavelengths, and T is stored on the rest grid as
                # T(λ_rest·(1+z)). The corruption was therefore confined to filters
                # with support at rest λ < 1216 Å, blueward of Lyα, where Madau/Inoue
                # absorption begins, and the (1+z) cancels, so that boundary is
                # redshift-invariant while its depth is not. Measured on a rest-900 Å
                # band: −5.2 % at z=1, −30.0 % at z=3, −95.9 % (≈ −3.5 mag) at z=6.
                #
                # Zero-diff for every shipped filter (the bluest, GALEX FUV, starts at
                # 1341 Å and has no throughput below Lyα), which is exactly why it
                # lands now, before a Lyman-continuum band added for escape-fraction
                # work quietly returns an answer that scales with source redshift.
                # ``predict_via_precomp`` already did this; the two paths now agree.
                # Rendered lines enter as lines here too (#4255): the rest-frame band reads
                # the same continuum and the same Gaussian line response as the observed one.
                from tengri.observation.line_projection import exact_line_splits, line_band_lnu
                from tengri.units import lnu_to_fnu as _lnu_to_fnu

                splits = exact_line_splits(state)
                sed_rest_cont = sed_rest
                for part in splits:
                    sed_rest_cont = sed_rest_cont - part.nodes
                fw_pad, ft_pad, convention = (
                    photometry._fw_padded,
                    photometry._ft_padded,
                    photometry.convention,
                )
                phot_rest = compute_flux_density_batch(
                    sed_rest_cont,
                    wave_rest,
                    fw_pad,
                    ft_pad,
                    jnp.asarray(0.0),
                    jnp.asarray(dl_rest),
                    convention=convention,
                )
                for part in splits:
                    phot_rest = phot_rest + _lnu_to_fnu(
                        line_band_lnu(part, fw_pad, ft_pad, jnp.asarray(0.0), convention),
                        jnp.asarray(dl_rest),
                        jnp.asarray(0.0),
                    )
                phot_rest = phot_rest[:n_real]

            # Build positional arguments in order: phot_fnu, phot_rest_fnu, spec_fnu
            args = []
            if self.can_do_photometry:
                args.append(out["phot_fnu"])
                args.append(phot_rest)
            if self.can_do_spectroscopy:
                args.append(out["spec_fnu"])

            return observables_type(*args)

        return out

    def predict_via_precomp(
        self,
        state,
        params,
        *,
        observables_type=None,
        flux_unit_log2: int = 0,
    ):
        r"""Project observables via the photometric LUT instead of integrating ``sed_intrinsic``.

        Opt-in fast path for ``approx=WavePrecomp()``. Sums all
        ``*_phot_lnu_lut`` keys present in ``state.derived`` (the
        rest-frame Lν contributions from each component that publishes
        one) and applies the cosmology factor ``(1+z)/(4π·dl²)`` to
        convert to observed F_ν.

        Components that publish a LUT entry:

        - ``stellar_phot_lnu_precomp``: :class:`StellarSEDComponent`.
          For ``BakedIn`` nebular backends this already contains the nebular
          contribution, since the SSP grid carries baked-in nebular emission.
        - ``nebular_phot_lnu_precomp``: :class:`NebularSEDComponent`
          (when the backend supports filter-level precomputation;
          non-BakedIn backends only).

        Any additional ``*_phot_lnu_precomp`` entries (AGN, …) sum in
        automatically.

        Photometry only, spectroscopy has its own LUT path
        (:meth:`predict_spectrum_via_precomp`).

        Parameters
        ----------
        state : ForwardState
            Orchestrator state with at least ``stellar_phot_lnu_precomp``.
        params : Mapping[str, jnp.ndarray]
            Param dict; reads ``redshift``.
        observables_type : type, optional
            Per-model :class:`Observables` NamedTuple class (from
            :meth:`SEDModel.Observables`). When provided, returns an
            instance; when ``None``, returns a dict.
        flux_unit_log2 : int, optional
            log2 of a static factor on the returned observed-frame flux (#1388). A fit passes
            :func:`~tengri.utils.scale.flux_unit_log2`; 0, the default, returns
            erg/s/cm²/Hz.

        Returns
        -------
        Observables or dict
            ``phot_fnu`` and ``phot_rest_fnu`` populated.

        Raises
        ------
        ValueError
            If no ``*_phot_lnu_lut`` keys are present (i.e. the model was
            not built with ``approx=WavePrecomp()``).
        NotImplementedError
            If the observation has spectroscopy, line_fluxes, or
            spectral_indices.

        Notes
        -----
        **JIT-compatible**: yes.

        **Accuracy, where this path differs from** :meth:`predict`:

        - **Stellar continuum**: K-point sub-band quadrature, converging as
          :math:`1/K^2`. K=5 (default): ≲0.6 % worst case in GALEX
          FUV; 3.2e-05 to 7.8e-04 on an FSPS/SDSS *griz* reference model over
          :math:`\tau_{\rm diff} \le 2`, :math:`z \le 1`. **This is the floor
          for the whole path**, no other channel can do better than the
          bucket that dominates the broadband.
        - **Lyman continuum, under a photoionized nebular backend** (``cue``,
          ``cloudy_grid``, ``cb19``, ``mappings``): the whole-band result is exact, and
          the sub-band terms follow the exact path's own rule for each consumer. With
          ``fesc=1`` the result is bit-for-bit identical to no nebular component, and the
          corrected sub-band sum matches the corrected whole band to ~1e-9 relative. On a
          synthetic dusty fixture at K=5 the worst-band error is 0.16-0.18 % against the
          K-node dust-quadrature floor of ~0.29 %; both converge together as K rises
          (0.02 % and 0.008 % at K=16 and 32). A real-grid
          residual remains: the exact path cuts the Lyman continuum at the SSP wavelength
          node just below 912 Å, while this path cuts at the physical 912 Å edge.
          Measured, independent of K: z=2 GALEX NUV ~10 %, z=3 SDSS u ~5 %. The
          magnitude depends on the SFH and the filter; re-measure, do not quote.
        - **Nebular, under** ``dust_attenuation={'type': 'two_component'}``: *exact*.
          That component publishes the reddened continuum integrated
          through each band (``nebular_phot_lnu_attenuated_precomp``), so there
          is no band-averaging error left to quote: ≤3.5e-06 against the exact
          path on a fixture built to maximize it.
        - **Nebular, under** ``dust_attenuation={'type': 'single_component'}``:
          :class:`DustAttenuationSEDComponent` publishes the reddened continuum
          integrated through each band exactly as the two-component component
          does, and this path prefers it over the screen at
          :math:`\lambda_{\rm eff}`. Measured on an FSPS SSP through SDSS *gri*
          against the exact path: 2.7e-04, 6.1e-04 and 5.7e-04 over three
          ``(tau_v, z)`` cases, at the stellar-only floor of ~6.3e-04.
        - **Shock**: the worst remaining channel by two orders of magnitude, and
          **not** a band-averaging error. This path multiplies shock by
          ``a_diff·a_bc``; the exact path applies *no* stellar dust screen to it at
          all, because ``two_component`` never reads ``sed_shock`` and adds the
          non-nebular remainder unattenuated. Measured on an FSPS SSP through SDSS
          *gri*: **4.5 %** at :math:`\tau_{\rm bc}`\ =1/z=0.05, **7.4 %** at
          :math:`\tau`\ =2/z=0.05, **37.7 %** at :math:`\tau`\ =2/z=1, and in the
          exact path the shock's contribution over its intrinsic value is
          1.66e-55 whatever :math:`\tau` is, the bare cosmology factor. A
          quadrature cannot close a factor-of-40 disagreement about *whether* a
          screen applies. Which path is right is a physics question, so the gap
          is bounded and stated rather than silently resolved.
        - **IGM**: ``igm_phot_factor`` band-averages :math:`T` alone,
          forming :math:`\langle S\rangle\langle T\rangle` where the flux needs
          :math:`\langle S\,T\rangle`. Across GALEX FUV at :math:`z\approx0.8`
          the transmission runs ~1 to ~0 *inside* the band and that covariance
          term reaches **−9.5 %**. The mean transmission is folded into the
          sub-band weights; for patchy reionization and DLAs, whose parametric
          factor reads free parameters, only that factor is multiplied in per
          call.
        - **Additive emitters** (dust IR, radio, X-ray, AGN), exact where the
          emitter factorizes over the band response, else a dense band integral,
          else a single :math:`\lambda_{\rm eff}` sample.

        Re-measure rather than quoting these: every figure above is a property
        of an SSP grid, a filter set and a K, none of which are fixed by this
        method.

        See Also
        --------
        predict : The default projection path that integrates
            ``sed_intrinsic`` through filters. The exact path remains the
            default (``approx=None``).
        """
        from tengri.cosmology import luminosity_distance

        # Sum all *_phot_lnu_precomp contributions from components that published
        # one. New components add their precompute field to DerivedState and
        # apply(), no change to predict_via_precomp required.
        precomp_keys = [k for k in state.derived.field_names() if k.endswith("_phot_lnu_precomp")]
        # Substitute the dust-attenuated AGN form for the intrinsic one when both
        # are present (PR-D2, mirrors shock's #1434 treatment below). Checked
        # against ``state.derived`` directly, not ``precomp_keys``:
        # ``agn_phot_lnu_attenuated_precomp`` ends in ``_attenuated_precomp``, not
        # ``_phot_lnu_precomp``, so it never satisfies the filter above and a
        # membership check against ``precomp_keys`` would always be False. Excluding
        # the intrinsic key here prevents double-counting; the attenuated value
        # itself is added back into the two-component dust bucket further down
        # (next to the shock and nebular attenuated forms).
        if state.derived.get("agn_phot_lnu_attenuated_precomp") is not None:
            precomp_keys = [k for k in precomp_keys if k != "agn_phot_lnu_precomp"]
        precomp_contribs = [state.derived[k] for k in precomp_keys if k in state.derived]
        if not precomp_contribs:
            raise ValueError(
                "predict_via_precomp requires at least one *_phot_lnu_precomp in state.derived. "
                "Build the model with approx=WavePrecomp()."
            )
        # Part A (joint): this projector produces ONLY the photometry channel
        # (phot_fnu / phot_rest_fnu). On a joint photometry+spectroscopy model
        # the spectrum channel is projected separately by
        # ``predict_spectrum_via_precomp`` and merged by the caller, and line
        # fluxes / spectral indices are served by their own grid-independent
        # predict_* methods, so the presence of spectroscopy/lines/indices is
        # not a blocker here.
        if not self.can_do_photometry:
            raise ValueError("predict_via_precomp requires photometry to be configured.")

        # Sum all precompute contributions, rest-frame Lν at the source's z.
        total_phi = precomp_contribs[0]
        for c in precomp_contribs[1:]:
            total_phi = total_phi + c

        # 2026-05-20: the previous runtime guards used
        # ``float(L_ir) > 0`` / ``float(jnp.max(sed_nebular)) > 0`` to detect
        # "component ran on the wave grid but didn't publish a per-filter
        # precompute". They were correct in spirit but broke under
        # ``jax.jit`` tracing (float concretization on traced arrays). The
        # checks are dropped in favor of trusting the build-time wiring:
        # when ``approx=WavePrecomp(...)`` is set, the stellar component
        # publishes ``filter_eff_waves`` which downstream dust / nebular
        # components see and use to publish their own precomps. The top-
        # level "no ``*_phot_lnu_precomp`` keys at all" check above still
        # catches the user-error case of calling ``predict_via_precomp``
        # on a model built without WavePrecomp.
        a_lut = state.derived.get("dust_attenuation_precomp")
        a_bc_lut = state.derived.get("dust_bc_attenuation_precomp")
        _require_dust_tables(state, a_lut, a_bc_lut)
        # Dust attenuation applies to STELLAR + nebular (both arise from the
        # photosphere + birth cloud / diffuse ISM). AGN has its own attenuation
        # parameters (``agn_ebv_*``) and is not attenuated by the stellar dust
        # component. Compute the dust-attenuable bucket first; the rest is
        # added unattenuated afterwards.
        stellar_phi = state.derived.get("stellar_phot_lnu_precomp")
        stellar_phi = stellar_phi if stellar_phi is not None else jnp.zeros_like(total_phi)
        nebular_phi_for_dust = state.derived.get("nebular_phot_lnu_precomp")
        nebular_phi_for_dust = (
            nebular_phi_for_dust if nebular_phi_for_dust is not None else jnp.zeros_like(total_phi)
        )
        # Shock joins the young-limit bucket rather than the unattenuated
        # remainder: the exact path sums ``sed_shock`` into ``sed_intrinsic``
        # before dust runs, so it is reddened by the same screen. Leaving it in
        # ``unattenuated_phi`` would make the LUT read high wherever the screen
        # bites, and only for models that enable shock (#1375, #851).
        #
        # KNOWN RESIDUAL, and NOT the band-averaging one this comment used to
        # claim. It read "like the nebular bucket, shock is a single number per
        # filter, so the screen is applied at λ_eff... fixing it means giving
        # shock a sub-band LUT". Measured, that is the wrong mechanism: the
        # EXACT path applies no stellar screen to shock at all. two_component
        # never reads sed_shock, it forms non_stellar_other = non_stellar_pre_dust
        # - sed_neb and adds that bucket unattenuated, while this line multiplies
        # shock by a_diff·a_bc (0.025-0.109 at tau_bc=2). In the exact path
        # shock's photometric contribution over its intrinsic value measures
        # 1.66e-55 whatever tau is: the bare cosmology factor.
        #
        # So the gap is 4.5 % at tau_bc=1/z=0.05, 7.4 % at tau=2/z=0.05 and
        # 37.7 % at tau=2/z=1 on an FSPS SSP through SDSS gri, a disagreement
        # about WHETHER the screen applies, which no quadrature can close. With
        # tau=0 the paths agree to roundoff, localizing it here rather than in
        # the filter integration. Whether shocked gas should sit behind the
        # stellar screen is a physics decision, so this is left as measured and
        # bounded in tests/contract/test_precomp_channel_drift.py.
        # Shock attenuation (#1434): consume the band-integrated attenuated form published
        # by dust.two_component.apply (lines 963-989). This is the unified seam: both
        # exact and precomp paths apply the same young-limit dust screen
        # (tau_bc·k_bc + tau_diff·k_diff). Precomp consumes the band-integrated
        # product, not re-multiplying at lambda_eff, which prevents drift.
        #
        # Shock handling (#1434): depends on whether dust publishes attenuated form.
        # Two-component dust publishes shock_phot_lnu_attenuated_precomp (band-integrated
        # attenuated form, consumed by this path). Single-component dust and no-dust models
        # do not publish this, so shock must be handled via the legacy λ_eff screen.
        shock_phi_intrinsic = state.derived.get("shock_phot_lnu_precomp")
        shock_phi_attenuated_precomp = state.derived.get("shock_phot_lnu_attenuated_precomp")
        consume_attenuated = shock_phi_attenuated_precomp is not None
        # Detect dust presence: if dust publishes attenuation factors, it is active.
        dust_is_active = state.derived.get("dust_bc_attenuation_precomp") is not None
        # Structural gate (two-component only): if shock exists and dust is active,
        # the attenuated form MUST be published (not a silent failure on key absence).
        if (
            shock_phi_intrinsic is not None
            and dust_is_active
            and shock_phi_attenuated_precomp is None
        ):
            raise KeyError(
                "#1434: dust component active but shock_phot_lnu_attenuated_precomp "
                "not published by two_component.apply. Build ordering bug: sed_shock "
                "must be in optional_inputs() so ShockNebular runs before "
                "DustSEDComponent, making sed_shock available for dust to read and "
                "publish the attenuated form."
            )
        # AGN precomp substitution (PR-D2): when agn_phot_lnu_attenuated_precomp is
        # present (agn_screen != 'none'), the intrinsic agn_phot_lnu_precomp was already
        # excluded from the sum above (near line 1083), and the attenuated value is
        # added back into the two-component dust bucket below, next to shock. No raise
        # here (unlike shock's structural gate above): when agn_screen='none' (default),
        # the dust component legitimately publishes no attenuated key -- the reader
        # cannot see the screen choice, and an unscreened AGN staying in the plain
        # ``*_phot_lnu_precomp`` sum, unattenuated, is correct (AGN runs after dust).
        agn_phi_attenuated_precomp = state.derived.get("agn_phot_lnu_attenuated_precomp")
        # Track shock separately for diagnostics (intrinsic form).
        shock_only_phi = (
            shock_phi_intrinsic if shock_phi_intrinsic is not None else jnp.zeros_like(total_phi)
        )
        # Bucket accounting depends on whether attenuated form is available:
        if consume_attenuated:
            # Two-component dust (#1434): shock is being replaced by attenuated form.
            # Subtract intrinsic shock from unattenuated_phi to avoid it leaking through.
            dust_attenuable_phi = stellar_phi + nebular_phi_for_dust
            unattenuated_phi = (
                total_phi - dust_attenuable_phi - shock_only_phi
                if shock_phi_intrinsic is not None
                else total_phi - dust_attenuable_phi
            )
        else:
            # Single-component dust or no dust: shock gets λ_eff screen (legacy behavior).
            # Include shock in nebular_phi_for_dust so it gets screened normally.
            if shock_phi_intrinsic is not None:
                nebular_phi_for_dust = nebular_phi_for_dust + shock_only_phi
            dust_attenuable_phi = stellar_phi + nebular_phi_for_dust
            unattenuated_phi = total_phi - dust_attenuable_phi

        # Two-component (Charlot & Fall) dust LUT.
        # Factorization: T(a, λ) = T_diff(λ) × T_bc(λ)^y(a).
        # At the filter level, with per-age stellar LUT
        # ``stellar_phot_lnu_per_age_precomp[a, b]``:
        #
        #     stellar_attenuated_b = Σ_a per_age[a, b] × A_diff(b) × A_bc(b)^y(a)
        #
        # ``A_bc(b)^y(a)`` interpolates between BC-attenuated (y=1) and
        # bare (y=0) stars. Smooth y(a) handles the transition.
        per_age = state.derived.get("stellar_phot_lnu_per_age_precomp")
        sub_per_age = state.derived.get("stellar_phot_lnu_per_age_subband_precomp")
        a_bc_sub = state.derived.get("dust_bc_attenuation_subband_precomp")
        _have_subband = a_bc_sub is not None and sub_per_age is not None

        # The sub-band tensor with the IGM already folded in at the quadrature
        # nodes (#1135). Present only when a mean-IGM model is precomputable.
        # ``igm_phot_factor`` band-averages T *alone*, unweighted by the spectrum
        # ⟨S⟩·⟨T⟩ where the flux needs ⟨S·T⟩; across GALEX FUV at z≈0.8 the
        # transmission runs from ~1 to ~0 inside the band and that covariance term
        # reaches −9.5 %. Contracting this tensor against the same dust screen
        # captures SED × dust × IGM in one sum.
        #
        # Carried SEPARATELY from ``stellar_attenuated`` rather than replacing it:
        # ``phot_rest_fnu`` is projected at z=0 and carries no IGM by contract.
        sub_per_age_igm = state.derived.get("stellar_phot_lnu_per_age_subband_igm_precomp")
        stellar_attenuated_igm = None
        # The Milky Way screen joins the IGM at the same nodes; without an IGM model it is
        # the whole observed-frame transmission.
        foreground_trans = state.derived.get("foreground_transmission")
        if foreground_trans is not None and sub_per_age is not None:
            node_waves = state.derived["stellar_subband_waves_rest_precomp"]
            if sub_per_age_igm is None:
                sub_per_age_igm = sub_per_age
            else:
                node_waves = state.derived.get(
                    "stellar_subband_waves_rest_igm_precomp", node_waves
                )
            sub_per_age_igm = sub_per_age_igm * jnp.interp(
                node_waves, state.wave, foreground_trans
            )

        # Sub-band Lyman-continuum factor (#2439, #2427, R1/R2): published by
        # NebularSEDComponent (flat across age) and, on a dusty
        # ``two_component`` model, overwritten there with the birth-cloud-
        # graded rule -- see either component's ``apply`` for why the rule
        # differs and why exactly one of them wins. ``None`` when this model
        # has no live nebular Lyman-continuum mask (R1's zero-diff
        # guarantee): every branch below is then an unweighted sum, bit-for-
        # bit identical to before this fix existed.
        lyc_factor_sub = state.derived.get("stellar_subband_lyc_factor_precomp")

        if a_bc_lut is not None and (_have_subband or per_age is not None):
            a_diff_lut = state.derived["dust_diff_attenuation_precomp"]
            y_age = state.derived["dust_young_indicator"]

            if _have_subband:
                # K-point sub-band quadrature (#1122), supersedes the Taylor form.
                # Same Charlot & Fall factorization T(a, λ) = T_diff(λ)·T_bc(λ)^y(a),
                # but the screen is EVALUATED at each sub-band's quadrature node
                # rather than extrapolated from λ_eff:
                #
                #   stellar_b = Σ_a Σ_k Φ[a,b,k]·T_diff[a,b,k]·T_bc[a,b,k]^y(a)
                #
                # Converges as 1/K² (K=5: ≲0.6 % worst case in GALEX FUV) where the
                # Taylor extrapolation diverges (+45 % at z=0.05 → +215 % at z=1).
                a_diff_sub = state.derived["dust_diff_attenuation_subband_precomp"]
                y3 = y_age[:, None, None]
                a_hole_sub = state.derived.get("dust_hole_attenuation_subband_precomp")
                fesc_geom = state.derived.get("lyc_fesc")
                young_gate_sub = state.derived.get("dust_young_lyc_gate_subband_precomp")
                if a_hole_sub is not None and fesc_geom is not None:
                    # #2529 hole geometry: the young population's light is
                    # (1 - fesc) on the screened sightline, zeroed where the gas
                    # absorbs the ionizing photons, plus fesc through the hole
                    # (never gated); the old population sees the diffuse screen.
                    # Mirrors DustSEDComponent.apply §2a through the same
                    # ``hole_young_transmission``.
                    from tengri.components.lyc import hole_young_transmission

                    ionizing_sub = state.derived["dust_ionizing_flag_subband_precomp"]
                    t_young = hole_young_transmission(
                        a_diff_sub * a_bc_sub * (1.0 - ionizing_sub), a_hole_sub, fesc_geom
                    )
                else:
                    t_young = a_diff_sub * a_bc_sub
                    if young_gate_sub is not None:
                        # ``lyc_reprocessed_by='young'``: the gas around the
                        # birth clouds reprocesses the young population's LyC.
                        t_young = t_young * young_gate_sub
                # Population mixture at every quadrature node.
                t_sub = y3 * t_young + (1.0 - y3) * a_diff_sub
                if young_gate_sub is None and a_hole_sub is None and lyc_factor_sub is not None:
                    # Whole-population gate (``lyc_reprocessed_by='all'``).
                    t_sub = t_sub * lyc_factor_sub
                stellar_attenuated = jnp.sum(sub_per_age * t_sub, axis=(0, 2))
                if sub_per_age_igm is not None:
                    # The weights carry T (#1135). Under the exact fold the screen is
                    # also re-evaluated where the IGM-surviving light sits.
                    a_bc_igm = state.derived.get("dust_bc_attenuation_subband_igm_precomp")
                    t_sub_igm = t_sub
                    if a_bc_igm is not None and a_hole_sub is None:
                        a_diff_igm = state.derived["dust_diff_attenuation_subband_igm_precomp"]
                        # The same population mixture as ``t_sub`` above, at the
                        # nodes the IGM-surviving light sits on.
                        t_young_igm = a_diff_igm * a_bc_igm
                        if young_gate_sub is not None:
                            t_young_igm = t_young_igm * young_gate_sub
                        t_sub_igm = y3 * t_young_igm + (1.0 - y3) * a_diff_igm
                        if (
                            young_gate_sub is None
                            and a_hole_sub is None
                            and lyc_factor_sub is not None
                        ):
                            t_sub_igm = t_sub_igm * lyc_factor_sub
                    stellar_attenuated_igm = jnp.sum(sub_per_age_igm * t_sub_igm, axis=(0, 2))
            else:
                a_hole_lut = state.derived.get("dust_hole_attenuation_precomp")
                fesc_geom = state.derived.get("lyc_fesc")
                if a_hole_lut is not None and fesc_geom is not None:
                    # #2529 hole geometry, λ_eff-granularity equivalent of
                    # the sub-band formula above (see that branch).
                    from tengri.components.lyc import hole_young_transmission

                    ionizing_lut = state.derived["dust_ionizing_flag_precomp"]
                    t_young_lut = hole_young_transmission(
                        a_diff_lut * a_bc_lut * (1.0 - ionizing_lut), a_hole_lut, fesc_geom
                    )
                else:
                    t_young_lut = a_diff_lut * a_bc_lut
                # Population mixture: y·T_young + (1 - y)·T_old, T_old = diffuse only.
                t_per_age = (
                    y_age[:, None] * t_young_lut[None, :]
                    + (1.0 - y_age[:, None]) * a_diff_lut[None, :]
                )
                stellar_attenuated = jnp.sum(per_age * t_per_age, axis=0)
                # First-order Taylor (Ψ) correction, only when the moment tensor was
                # built (approx=WavePrecomp(taylor_correction=True); #617).
                # Expand T_a(λ) ≈ T_a(λ_eff) + T_a'(λ_eff)·(λ−λ_eff). The node is a
                # mixture of two populations, T_a = y·T_young + (1 − y)·T_old, so
                # T_a' = y·T_young·(logslope_diff + logslope_bc) + (1 − y)·T_old·logslope_diff
                # by the log-derivative identity of each population's own product of
                # screens: no A_bc^(y−1) pole at bands far off the dust curve.
                moment_per_age = state.derived.get("stellar_phot_moment_per_age_precomp")
                logslope_diff = state.derived.get("dust_diff_log_attenuation_slope_precomp")
                logslope_bc = state.derived.get("dust_bc_log_attenuation_slope_precomp")
                if (
                    moment_per_age is not None
                    and logslope_diff is not None
                    and logslope_bc is not None
                ):
                    t_slope_per_age = (
                        y_age[:, None] * (t_young_lut * (logslope_diff + logslope_bc))[None, :]
                        + (1.0 - y_age[:, None]) * (a_diff_lut * logslope_diff)[None, :]
                    )
                    stellar_attenuated = stellar_attenuated + jnp.sum(
                        moment_per_age * t_slope_per_age, axis=0
                    )

            # Nebular emission (Cue / CloudyGrid) arises in the HII regions
            # around the youngest stars, so it sees the full young-limit screen
            # (birth cloud AND diffuse (A_bc·A_diff, i.e. y=1)) matching the
            # exact path (two_component.py reddens the nebular SED by both
            # screens). The earlier diffuse-only ``A_diff·Φ_neb`` left
            # nebular-line-dominated bands ~18 % (τ=0.5) to ~37 % (τ=1) too
            # bright.
            #
            # No longer evaluated at λ_eff (#1738). The dust component publishes the
            # reddened nebular continuum integrated THROUGH each band, which is the
            # quantity the exact path computes, not the K-point approximation to it
            # that the stellar continuum uses (#1122), because the reddened nebular
            # continuum is already on the full grid wherever a dust component runs at
            # all. Sampling the screen at one wavelength per band is only correct
            # where the screen is flat across the filter, and nebular emission is
            # line-dominated: measured on a real FSPS SSP through SDSS griz it
            # inflated the precomp-vs-exact gap by up to 26x over the stellar-only
            # floor, on a bucket carrying just 0.8-3.5 % of the band flux.
            #
            # Shock is attenuated by the same dust screen (#1434). The dust component
            # publishes shock_phot_lnu_attenuated_precomp, the band-integrated attenuated
            # form. This is added as-is (not rescreened) to avoid drift from the exact path.
            # AGN, screened (PR-D2, #2260): the dust component publishes
            # agn_phot_lnu_attenuated_precomp, the band-integrated attenuated form,
            # only when agn_screen != 'none'. Added as-is (not rescreened), the same
            # treatment as shock just above; its intrinsic counterpart was already
            # excluded from ``total_phi`` (near line 1083) so this is additive, not
            # a double-count.
            nebular_exact = state.derived.get("nebular_phot_lnu_attenuated_precomp")
            shock_attenuated_for_output = (
                shock_phi_attenuated_precomp
                if shock_phi_attenuated_precomp is not None
                else jnp.zeros_like(total_phi)
            )
            agn_attenuated_for_output = (
                agn_phi_attenuated_precomp
                if agn_phi_attenuated_precomp is not None
                else jnp.zeros_like(total_phi)
            )
            if nebular_exact is not None:
                nebular_attenuated = (
                    nebular_exact + shock_attenuated_for_output + agn_attenuated_for_output
                )
            else:
                nebular_attenuated = (
                    a_diff_lut * a_bc_lut * nebular_phi_for_dust
                    + shock_attenuated_for_output
                    + agn_attenuated_for_output
                )
            total_lnu = stellar_attenuated + nebular_attenuated + unattenuated_phi

        # Single-component dust via the Taylor expansion
        # f_b = A(λ_eff)·Φ_b + A'(λ_eff)·Ψ_b (Zacharegkas+2025).
        # When dust precompute is present, the Taylor moment Ψ MUST also be
        # present (the dust expansion is only valid with the second term).
        elif a_lut is not None:
            nebular_screened = state.derived.get("nebular_phot_lnu_attenuated_precomp")
            nebular_term = (
                nebular_screened if nebular_screened is not None else a_lut * nebular_phi_for_dust
            )
            # Sub-band quadrature (#1122), single screen. Per-age Phi_k contracted
            # against the law EVALUATED at each node. Must be checked before the
            # Taylor form: the quadrature supersedes it, and without this branch a
            # single-component model would silently drop to the bare A(lam_eff)
            # form once ``taylor_correction`` defaulted off.
            a_sub = state.derived.get("dust_attenuation_subband_precomp")
            if a_sub is not None and sub_per_age is not None:
                # Per-age Φ_k contracted against the law EVALUATED at each node.
                # Checked before the Taylor form because the quadrature supersedes
                # it: without this branch a single-component model would silently
                # drop to the bare A(λ_eff) form once ``taylor_correction``
                # defaulted off, worse than what it replaced.
                # Lyman-continuum factor (#2439, #2427): single-component dust
                # never publishes a graded rule (no birth-cloud/diffuse
                # split, matching its dense path, which reddens the already
                # nebular-masked ``sed_intrinsic`` directly), so this is
                # NebularSEDComponent's flat publish, unmodified.
                a_sub_lyc = a_sub if lyc_factor_sub is None else a_sub * lyc_factor_sub
                stellar_attenuated = jnp.sum(sub_per_age * a_sub_lyc, axis=(0, 2))
                if sub_per_age_igm is not None:
                    # The weights carry T (#1135); under the exact fold, so does the node.
                    a_sub_igm = state.derived.get("dust_attenuation_subband_igm_precomp")
                    if a_sub_igm is None:
                        a_sub_igm_lyc = a_sub_lyc
                    elif lyc_factor_sub is None:
                        a_sub_igm_lyc = a_sub_igm
                    else:
                        a_sub_igm_lyc = a_sub_igm * lyc_factor_sub
                    stellar_attenuated_igm = jnp.sum(sub_per_age_igm * a_sub_igm_lyc, axis=(0, 2))
                # Nebular (if any) is screened at the emission, not at λ_eff.
                dust_attenuated = stellar_attenuated + nebular_term
            else:
                # Zeroth order: flat attenuation at the filter effective wavelength.
                dust_attenuated = (
                    a_lut * (dust_attenuable_phi - nebular_phi_for_dust) + nebular_term
                )
                # First-order Taylor (Ψ) correction, applied only when the moment
                # tensor and attenuation slope were built, i.e.
                # approx=WavePrecomp(taylor_correction=True) (#617). With
                # taylor_correction=False neither is published, so the flat
                # A(λ_eff)·Φ form stands. Only stellar publishes a moment; nebular
                # is treated as Φ-only.
                a_slope_lut = state.derived.get("dust_attenuation_slope_precomp")
                stellar_psi = state.derived.get("stellar_phot_moment_precomp")
                if a_slope_lut is not None and stellar_psi is not None:
                    dust_attenuated = dust_attenuated + a_slope_lut * stellar_psi
            total_lnu = dust_attenuated + unattenuated_phi
        elif sub_per_age_igm is not None and sub_per_age is not None:
            # No dust component at all, but the IGM still needs the quadrature;
            # the ⟨S⟩·⟨T⟩ gap is a property of the band average, not of the dust.
            # Rebuild the stellar term from the sub-band sums so the IGM-free and
            # IGM-folded halves are consistent (Σ_k Φ_k = Φ exactly, the partition
            # is flux-conserving by construction, asserted in subband_quadrature).
            #
            # Lyman-continuum factor (#2439, #2427, R1/R2, BLOCKER): this
            # branch previously discarded the exact whole-band split
            # entirely -- no dust component runs here, so nothing else
            # applies ANY neb_fesc correction to these sub-band sums, and the
            # #2427 rows sat at -69% (z=2 NUV) with Inoue IGM, swinging
            # non-monotonically with K. Apply NebularSEDComponent's flat
            # publish (no birth-cloud concept without a dust screen).
            sub_per_age_lyc = (
                sub_per_age if lyc_factor_sub is None else sub_per_age * lyc_factor_sub
            )
            sub_per_age_igm_lyc = (
                sub_per_age_igm if lyc_factor_sub is None else sub_per_age_igm * lyc_factor_sub
            )
            stellar_attenuated = jnp.sum(sub_per_age_lyc, axis=(0, 2))
            stellar_attenuated_igm = jnp.sum(sub_per_age_igm_lyc, axis=(0, 2))
            total_lnu = stellar_attenuated + (total_phi - stellar_phi)
        else:
            total_lnu = total_phi

        z = jnp.asarray(require_redshift(params, "observation.observation.predict_via_precomp"))
        dl_cm = jnp.asarray(luminosity_distance(z)).reshape(())
        log10_cos = log10_flux_scale(z, dl_cm)
        phot_fnu = apply_log10_scale(
            total_lnu,
            add_sed_unit(log10_cos, getattr(state, "sed_unit_log10", 0.0)),
            zero_peak=ZERO_PEAK_DIMMING,
            unit_log2=flux_unit_log2,
        )

        # phot_rest_fnu: the SED reprojected at z=0, d_L=10 pc, the galaxy as it is.
        from tengri.utils.physics_constants import TEN_PC_CM

        # 1/(4 pi (10 pc)^2) ~ 8e-41 is subnormal in float32, so it is applied as a
        # log10 offset (#3361), never as a standalone linear factor.
        phot_rest_fnu = apply_log10_scale(
            _restband_lnu(state),
            add_sed_unit(log10_flux_scale(0.0, TEN_PC_CM), getattr(state, "sed_unit_log10", 0.0)),
            zero_peak=ZERO_PEAK_DIMMING,
        )

        # IGM / DLA attenuation. The IGM component publishes its full
        # transmission curve on the dense rest grid even under WavePrecomp, so
        # the per-band factor is the *filter-weighted mean* ⟨T⟩ through each
        # true bandpass, the same union-grid quadrature the exact path uses
        # (#1026). A point sample at the effective wavelength is blind to the
        # sharp Lyman-α edge for bands straddling it (T(λ_eff) ≈ 1 while a
        # third of the band sits in the forest, u band at z ≈ 1.9 read 4–7%
        # high). ⟨T⟩ drops only the covariance of the in-band SED structure
        # with T: −0.5% end-to-end for the same u band (the stellar Lyα
        # absorption sits on the smeared T edge), reaching a few % only in
        # Lyman-limit dropout bands (in-band T contrast ~1 × steep in-band
        # SED), use ``approx=None`` for precision work there.
        # A Taylor-Ψ cross-term cannot recover it: the moment expansion
        # assumes a smooth screen, and T_IGM steps within the band. The point
        # sample remains as the fallback when no padded filter curves were
        # published (#932 behavior).
        # Only the observed-frame flux is attenuated; ``phot_rest_fnu`` (z=0)
        # carries no IGM.
        # Prefer the build-time band factors. <T>_f depends only on (z, filter,
        # convention); the transmission is averaged alone, unweighted by the SED,
        # so the IGM component tabulates it against z at build time and publishes
        # ``igm_phot_factor``. Consuming the full-grid ``igm_transmission`` here
        # instead forced a 5994-point Inoue+2014 evaluation on EVERY call (12.1
        # MFLOPs to produce n_filters numbers) and kept the full-resolution grid
        # live, defeating the dead-code elimination that is the entire WavePrecomp
        # speedup: 108 us -> 1764 us since #932. Bit-identical at the z-nodes; a
        # fixed-z model has a single node and is exact.
        # A foreground screen (#3140) depends on the SED's wavelength grid only through
        # the transmission itself, so the z-tabulated IGM band factor cannot carry it.
        # With a screen present the dense transmission is used, the same path the
        # patchy/DLA fallback takes.
        from tengri.components.dust.foreground import combine_observed_transmission

        igm_trans = combine_observed_transmission(
            state.derived.get("igm_transmission"), foreground_trans
        )
        igm_factor = None if foreground_trans is not None else state.derived.get("igm_phot_factor")
        eff_waves = state.derived.get("filter_eff_waves")
        bands = None
        from_dense_curve = igm_factor is None
        if igm_factor is None and igm_trans is not None and eff_waves is not None:
            # Fallback: patchy reionization / DLA read free parameters, so <T>_f
            # is not a function of redshift alone and cannot be tabulated.
            bands = state.derived.get("phot_band_spec")
            if bands is not None:
                from tengri.utils.band_projection import project_bands

                igm_factor = project_bands(igm_trans, state.wave, bands, z)
            else:
                igm_factor = jnp.interp(jnp.asarray(eff_waves), state.wave, igm_trans)
        if igm_factor is not None:
            # Non-stellar light gets ⟨T⟩_f, then each component with a dense
            # spectrum is moved onto its OWN band transmission ∫S·T/∫S
            # (``_igm_weighting``): ⟨T⟩_f alone formed ⟨S⟩·⟨T⟩, 5-28 % off near
            # Ly-alpha for a nebular line on the break. The table is published only
            # for bands the IGM can reach; the patchy/DLA fallback has already paid
            # for the dense curve, so it is reused over every band.
            rest_t = state.derived.get("igm_rest_transmission_precomp")
            reach = state.derived.get("igm_reach_filters_precomp")
            if foreground_trans is not None:
                # That table holds the IGM alone; the foreground reaches every band.
                rest_t = None
            if rest_t is None and from_dense_curve and bands is not None:
                rest_t, reach = igm_trans, jnp.arange(igm_factor.shape[0])
            correction = 0.0
            if rest_t is not None and reach is not None:
                from tengri.observation._igm_weighting import (
                    igm_weighted_parts,
                    line_igm_correction,
                    spectral_igm_correction,
                    subband_igm_correction,
                )

                if a_bc_lut is not None and (_have_subband or per_age is not None):
                    dust_mode = "two_component"
                elif a_lut is not None:
                    dust_mode = "single"
                else:
                    dust_mode = "none"
                from tengri.observation.line_projection import (
                    line_screen,
                    nebular_line_split,
                    shock_line_split,
                )

                line_splits = (
                    nebular_line_split(
                        state.derived, state.derived.get("sed_nebular"), state.wave
                    ),
                    shock_line_split(state.derived, None, state.wave),
                )
                correction = spectral_igm_correction(
                    igm_weighted_parts(state.derived, dust_mode, line_splits, state.wave),
                    rest_t,
                    reach,
                    state.wave,
                    state.derived.get("phot_band_spec"),
                    z,
                    igm_factor,
                    foreground=foreground_trans,
                )
                neb_chunks = state.derived.get("nebular_phot_lnu_subband_screened_precomp")
                if neb_chunks is not None:
                    neb_nodes = state.derived["nebular_subband_waves_rest_precomp"]
                elif dust_mode == "none":
                    # Unscreened: the grid's lines over their profiles + continuum.
                    neb_chunks = state.derived.get("nebular_phot_lnu_subband_precomp")
                    neb_nodes = state.derived.get("nebular_subband_waves_rest_precomp")
                line_t = state.derived.get("nebular_line_phot_igm_transmission")
                cont_nodes = state.derived.get("nebular_cont_subband_waves_rest_precomp")
                if line_t is not None and cont_nodes is not None and neb_chunks is not None:
                    # The chunks are 5 node columns per SED line, then the continuum.
                    # Where the lines' profile-averaged transmission is published the lines
                    # leave the chunks (summed over their node columns, so a dust screen is
                    # kept) and take it directly; the chunks keep the continuum only.
                    n_cont = cont_nodes.shape[-1]
                    n_line = line_t.shape[0]
                    line_t = line_screen(
                        line_t,
                        state.derived["nebular_line_phot_band_waves"],
                        state.wave,
                        foreground_trans,
                    )
                    line_flux = neb_chunks[:, : 5 * n_line].reshape(neb_chunks.shape[0], n_line, 5)
                    correction = correction + line_igm_correction(
                        line_flux.sum(axis=-1).T, line_t, reach, igm_factor
                    )
                    neb_chunks, neb_nodes = neb_chunks[:, -n_cont:], cont_nodes
                if neb_chunks is not None:
                    uv_t = state.derived.get("nebular_uv_line_igm_transmission")
                    t_nodes = None
                    if uv_t is not None:
                        # The trailing columns are single lines (a per-age grid): each reads its
                        # profile-averaged transmission, the chunks read the curve at their nodes.
                        t_nodes = jnp.interp(neb_nodes, state.wave, rest_t)
                        uv_t = line_screen(
                            uv_t,
                            state.derived["nebular_uv_line_waves"],
                            state.wave,
                            foreground_trans,
                        )
                        t_nodes = t_nodes.at[:, -uv_t.shape[0] :].set(uv_t[None, :])
                    correction = correction + subband_igm_correction(
                        neb_chunks,
                        neb_nodes,
                        rest_t,
                        state.wave,
                        reach,
                        igm_factor,
                        t_at_nodes=t_nodes,
                    )
            if stellar_attenuated_igm is not None:
                # Stellar already carries T evaluated AT the quadrature nodes
                # (#1135), so the band factor must not touch it; that would apply
                # the IGM twice.
                other_lnu = total_lnu - stellar_attenuated
                phot_fnu = apply_log10_scale(
                    other_lnu * igm_factor + correction + stellar_attenuated_igm,
                    add_sed_unit(log10_cos, getattr(state, "sed_unit_log10", 0.0)),
                    zero_peak=ZERO_PEAK_DIMMING,
                    unit_log2=flux_unit_log2,
                )
            else:
                phot_fnu = phot_fnu * igm_factor
                if rest_t is not None and reach is not None:
                    phot_fnu = phot_fnu + apply_log10_scale(
                        correction,
                        add_sed_unit(log10_cos, getattr(state, "sed_unit_log10", 0.0)),
                        zero_peak=ZERO_PEAK_DIMMING,
                        unit_log2=flux_unit_log2,
                    )

        phot_fnu = apply_zero_points(phot_fnu, self.photometry, params)
        out = {"phot_fnu": phot_fnu, "phot_rest_fnu": phot_rest_fnu}

        if observables_type is not None:
            return observables_type(phot_fnu, phot_rest_fnu)
        return out

    def predict_spectrum_via_precomp(
        self,
        state,
        params,
        *,
        observables_type=None,
        sigma_lib_kms=0.0,
        lsf_scale=1.0,
        conserving=False,
        n_bins=16,
        box_in_kernel=False,
        flux_unit_log2: int = 0,
    ):
        r"""Project spectrum observables via the spectrum table.

        Opt-in fast path for ``approx=SpectrumPrecomp()``. Sums the ``*_spec_lnu_precomp``
        families the components publish, applies the dust transmissions, then applies the
        IGM transmission, the instrument kernel and the pixel readout in the same order as
        the exact path. The stellar velocity dispersion is already in the stellar family.
        The stellar group takes the instrument kernel with the library width removed, the
        nebular family the instrument alone.

        Parameters
        ----------
        state : ForwardState
            Orchestrator state with at least ``spec_eff_waves`` and
            one or more ``*_spec_lnu_precomp`` entries.
        params : Mapping[str, jnp.ndarray]
            Param dict; reads ``redshift``.
        observables_type : type, optional
            Per-model :class:`Observables` NamedTuple class (from
            :meth:`SEDModel.Observables`). When provided, returns an
            instance; when ``None``, returns a dict.
        sigma_lib_kms : float or ndarray, shape (n_pix,), default 0.0
            SSP library resolution [km/s] subtracted from the stellar group.
        lsf_scale : float or traced scalar, default 1.0
            Multiplicative scale on the instrument width.
        conserving : bool, default False
            Pixel means between the pixel edges instead of the value at the pixel
            centers. Static.
        n_bins : int, default 16
            Segments of the instrument kernel when the resolution varies along the
            spectrum.
        box_in_kernel : bool, default False
            The stellar family's velocity kernel had the lattice box taken out of it
            (:class:`~tengri.components.stellar.sps.precompute.SpectrumLatticeTable`),
            so the instrument kernel on the stellar group removes only the remainder
            (:func:`~tengri.observation.spectrum.lattice_box_split_kms`). Static.
        flux_unit_log2 : int, optional
            log2 of a static factor on the returned observed-frame flux (#1388). A fit passes
            :func:`~tengri.utils.scale.flux_unit_log2`; 0, the default, returns
            erg/s/cm²/Hz.

        Returns
        -------
        Observables or dict
            ``spec_fnu`` [erg/s/cm^2/Hz] and ``spec_rest_fnu`` (the same sum with no IGM
            and no instrument, at z = 0 and 10 pc), both of shape (n_pix,).

        Raises
        ------
        ValueError
            If no ``*_spec_lnu_precomp`` keys are present, or the spectroscopy carries a
            banded resolution matrix.

        Notes
        -----
        **JIT-compatible**: yes.

        Approximations against the exact path, which attenuates on the model grid before
        the lattice load: the dust transmission is read at the cell centers (cells are
        15 km/s wide) and applied after the velocity kernel instead of before it. The
        lattice does not resolve a kernel narrower than about 25 km/s; the exact path
        reads such pixels in closed form and this one does not.
        """
        from tengri.utils.cosmology import luminosity_distance

        # Sum all *_spec_lnu_precomp contributions from components that published one.
        precomp_keys = [k for k in state.derived.field_names() if k.endswith("_spec_lnu_precomp")]
        precomp_contribs = [state.derived[k] for k in precomp_keys if k in state.derived]
        if not precomp_contribs:
            raise ValueError(
                "predict_spectrum_via_precomp requires at least one *_spec_lnu_precomp "
                "in state.derived. Build the model with approx=SpectrumPrecomp()."
            )

        # Sum all per-pixel emitter contributions, rest-frame Lν at the
        # source's z. Emitters (stellar, nebular continuum, AGN) publish
        # ``*_spec_lnu_precomp``; the dust component publishes per-pixel
        # *transmission* (not an Lν), applied below.
        total_spec_lnu = precomp_contribs[0]
        for c in precomp_contribs[1:]:
            total_spec_lnu = total_spec_lnu + c

        # ── Dust attenuation on the pixel grid ──────────────────────────
        # A spectrum pixel is a single wavelength, so transmission T(λ_pix)
        # is exact, no Taylor moment (contrast predict_via_precomp). Dust
        # attenuates the stellar + nebular-continuum bucket; AGN carries its
        # own attenuation and is added unattenuated.
        stellar_phi = state.derived.get("stellar_spec_lnu_precomp")
        stellar_phi = stellar_phi if stellar_phi is not None else jnp.zeros_like(total_spec_lnu)
        nebular_phi = state.derived.get("nebular_spec_lnu_precomp")
        nebular_phi = nebular_phi if nebular_phi is not None else jnp.zeros_like(total_spec_lnu)
        dust_attenuable = stellar_phi + nebular_phi
        unattenuated = total_spec_lnu - dust_attenuable

        t_bc = state.derived.get("dust_spec_bc_transmission_precomp")
        t_diff = state.derived.get("dust_spec_diff_transmission_precomp")
        t_single = state.derived.get("dust_spec_transmission_precomp")
        _require_dust_tables(state, t_single, t_bc)
        stellar_young = state.derived.get("stellar_spec_lnu_young_precomp")
        # The instrument-only bucket (nebular emission after dust), mirroring the exact
        # path's ``sed_nebular`` group; the stellar bucket is the remainder.
        nebular_dust = nebular_phi

        if t_bc is not None and t_diff is not None and stellar_young is not None:
            # Two-component (Charlot & Fall): each node mixes the young population
            # (birth cloud + diffuse) and the old one (diffuse only) by the node's
            # young mass fraction: T(a, λ) = y·T_diff·T_bc + (1 − y)·T_diff.
            # Summed over age, that is the y-weighted family and the rest.
            stellar_attenuated = t_diff * (t_bc * stellar_young + (stellar_phi - stellar_young))
            # Nebular emission is lit by stars of every age: the dust component
            # publishes its screen at the pixels, the interval mixture weighted by
            # each interval's share of the ionizing luminosity.
            nebular_attenuated = state.derived["dust_spec_neb_transmission_precomp"] * nebular_phi
            nebular_dust = nebular_attenuated
            total_spec_lnu = stellar_attenuated + nebular_attenuated + unattenuated
        elif t_single is not None:
            # Single-component: uniform screen T(λ_pix) on the attenuable bucket.
            total_spec_lnu = dust_attenuable * t_single + unattenuated
            nebular_dust = nebular_phi * t_single
        # else: no dust component, leave total_spec_lnu unattenuated.

        # The shock has no pixel table: its screened SED is averaged over the lattice cells
        # and, like the nebular light, takes the instrument kernel alone.
        sed_shock = _screened_shock_lnu(state.derived)
        if sed_shock is not None:
            from tengri.observation.spectrum import lattice_cell_lnu

            shock_cells = lattice_cell_lnu(state.derived["spec_eff_waves"], state.wave, sed_shock)
            total_spec_lnu = total_spec_lnu + shock_cells
            nebular_dust = nebular_dust + shock_cells

        # A line contributor's light has its own screen (inside its table) and takes the
        # instrument kernel alone, like the nebular emission.
        contrib_phi = state.derived.get("line_contrib_spec_lnu_precomp")
        if contrib_phi is not None:
            nebular_dust = nebular_dust + contrib_phi

        z = jnp.asarray(
            require_redshift(params, "observation.observation.predict_spectrum_via_precomp")
        )
        dl_cm = jnp.asarray(luminosity_distance(z)).reshape(())
        spectro = self.spectroscopy
        if spectro.resolution_matrix is not None:
            raise ValueError(
                "the spectrum table cannot apply a banded resolution_matrix; "
                "build with approx=None for this observation (#2958)."
            )

        from tengri.observation.spectrum import (
            _LATTICE_BOX_SIGMA_KMS,
            _LATTICE_DLNLAMBDA,
            _peak_factors,
            lattice_box_split_kms,
            lattice_cell_transmission,
            lattice_pixel_read,
        )
        from tengri.units import lnu_to_fnu
        from tengri.utils.physics_constants import TEN_PC_CM

        centers = jnp.asarray(state.derived["spec_eff_waves"])
        n_cells = centers.shape[0]
        origin = jnp.log(centers[0]) - 0.5 * _LATTICE_DLNLAMBDA
        scale_in, scale_out = _peak_factors(total_spec_lnu)

        def _at_pixels(lnu_cells, **kernel):
            """L_nu at the pixels of a family given on the lattice cells."""
            return scale_out * lattice_pixel_read(
                lnu_cells * centers * scale_in,
                (origin, n_cells),
                spectro.wave_obs,
                z,
                conserving=conserving,
                n_bins=n_bins,
                **kernel,
            )

        # spec_rest_fnu: the same sum at z = 0 and 10 pc, with no IGM and no instrument.
        # Log10 offset for the same reason as phot_rest_fnu (#3361).
        spec_rest_fnu = apply_log10_scale(
            _at_pixels(total_spec_lnu),
            add_sed_unit(log10_flux_scale(0.0, TEN_PC_CM), getattr(state, "sed_unit_log10", 0.0)),
            zero_peak=ZERO_PEAK_DIMMING,
        )

        # IGM / DLA attenuation of the observed-frame flux, as the mean over each cell.
        # The build-time table is a function of redshift alone; patchy reionization and
        # DLAs read free parameters, so their full-grid curve is averaged here.
        igm_factor = state.derived.get("igm_spec_factor")
        igm_trans = state.derived.get("igm_transmission")
        if igm_factor is None and igm_trans is not None:
            igm_factor = lattice_cell_transmission(state.wave, igm_trans, origin, n_cells)
        foreground_trans = state.derived.get("foreground_transmission")
        if foreground_trans is not None:
            screen = lattice_cell_transmission(state.wave, foreground_trans, origin, n_cells)
            igm_factor = screen if igm_factor is None else igm_factor * screen
        stellar_group = total_spec_lnu - nebular_dust
        if igm_factor is not None:
            total_spec_lnu = total_spec_lnu * igm_factor
            stellar_group = stellar_group * igm_factor
            nebular_dust = nebular_dust * igm_factor
        if spectro.resolution is None:
            pixel_lnu = _at_pixels(total_spec_lnu)
        else:
            resolution = spectro.resolution / lsf_scale
            # The part of the cell-mean box the stellar family's velocity kernel did not
            # already give up; the nebular family has had no kernel, so the whole box.
            box_sigma_kms = _LATTICE_BOX_SIGMA_KMS
            if box_in_kernel:
                box_sigma_kms = lattice_box_split_kms(state.derived["spec_sigma_v_kms"])[1]
            pixel_lnu = _at_pixels(
                stellar_group,
                resolution=resolution,
                sigma_lib_kms=sigma_lib_kms,
                box_sigma_kms=box_sigma_kms,
            )
            if (
                state.derived.get("nebular_spec_lnu_precomp") is not None
                or contrib_phi is not None
                or state.derived.get("sed_shock") is not None
            ):
                pixel_lnu = pixel_lnu + _at_pixels(nebular_dust, resolution=resolution)
        # #1388: the cell SEDs are hat = L_nu / U; the distance carries the extra U.
        dl_cm_eff = unit_distance(dl_cm, getattr(state, "sed_unit_log10", 0.0), flux_unit_log2)
        spec_fnu = lnu_to_fnu(pixel_lnu, dl_cm_eff, z)

        # Flux calibration, the same Chebyshev polynomial the exact path applies
        # inside ``project_spectrum`` (#1046).
        #
        # Observed frame only. The calibration models the *instrument's* flux
        # error, which has no meaning for the rest-frame (z=0, 10 pc) spectrum,
        # so ``spec_rest_fnu`` is deliberately left uncalibrated.
        cal_coeffs = self.spectroscopy.calibration_coeffs(params)
        if cal_coeffs is not None:
            from tengri.observation.calibration import apply_calibration

            wmin, wmax = self.spectroscopy.calibration_wave_range
            spec_fnu = apply_calibration(
                spec_fnu, self.spectroscopy.wave_obs, cal_coeffs, wmin, wmax
            )

        out = {"spec_fnu": spec_fnu, "spec_rest_fnu": spec_rest_fnu}

        if observables_type is not None:
            # Only populate fields the per-model Observables NamedTuple
            # actually declares (it carries spec_fnu but not necessarily
            # spec_rest_fnu, and may also carry phot_* for joint models).
            avail = {k: v for k, v in out.items() if k in observables_type._fields}
            return observables_type(**avail)
        return out

    # ── Display ───────────────────────────────────────────────────

    def summary(self) -> str:
        """Return a human-readable summary of the observation.

        Returns
        -------
        str
            Multi-line summary string with filter counts, instrument config,
            noise settings, and total data point count.

        Notes
        -----
        Used for logging and diagnostics. Does not execute any inference;
        purely informational output.

        """
        lines = ["Observation"]
        lines.append("-" * 50)

        if self.photometry is not None:
            lines.append(f"  Photometry : {self.photometry.summary()}")

        if self.spectroscopy is not None:
            lines.append(f"  Spectroscopy : {self.spectroscopy.summary()}")

        if self.line_fluxes is not None:
            lines.append(f"  Line fluxes: {self.line_fluxes.summary()}")

        if self.spectral_indices is not None:
            lines.append(f"  Indices    : {self.spectral_indices.summary()}")

        if self.noise is not None:
            lines.append(f"  Noise      : {self.noise.summary()}")

        lines.append(f"  Data type  : {self.data_type}")
        lines.append(f"  N data     : {self.n_data}")
        if self.is_joint:
            lines.append(f"               ({self.n_data_phot} phot + {self.n_data_spec} spec)")
        if self.has_line_fluxes:
            lines.append(f"               + {self.n_data_lines} line fluxes")
        if self.has_spectral_indices:
            lines.append(f"               + {self.n_data_indices} spectral indices")

        obs_params = self.get_all_params()
        if obs_params:
            lines.append(f"  Auto params: {', '.join(sorted(obs_params.keys()))}")

        return "\n".join(lines)


_OBSERVATION_CACHE_KEY_POLICY: KeyPolicy = {
    "photometry": content("photometric filter set defines the observed bandpasses"),
    "spectroscopy": content(
        "spectroscopic instrument configuration defines the wavelength grid and resolution"
    ),
    "line_treatment": content("emission-line treatment changes the likelihood"),
    "noise": content("noise model configuration affects likelihood calculation"),
    "line_fluxes": content("observed emission line fluxes contribute to the likelihood"),
    "spectral_indices": content("observed spectral indices contribute to the likelihood"),
    "line_ratios": content("observed line ratios contribute to the likelihood"),
    "lines": content("emission line catalog defines which lines can be fit"),
}
