# SPDX-License-Identifier: BSD-3-Clause
"""Composable shock nebular emission: the canonical shock ``SEDModelComponent``.

MAPPINGS V (3MdBs) fast-radiative-shock + precursor emission, added as a
*separate additive component* that composes with any photoionized nebular
backend (Cue / CloudyGrid / CB19 / baked-in). Shock and photoionized emission
are physically distinct regimes, so they are summed independently and the
shock contribution is published under its own ``sed_shock`` diagnostic key.

Activated by the top-level ``shock={...}`` grammar group (or the low-level
``Parameters(shock=True, shock_model=...)`` escape hatch). The forward pipeline places this
component alongside the photoionized nebular component; its emission is
accumulated into ``sed_intrinsic`` before dust runs, so it is reddened by the
dust screen exactly like the rest of the intrinsic SED.

Normalization (two knobs, selected by the static ``norm`` config)
-----------------------------------------------------------------

* ``norm="frac"`` (**default**) is *relative*: ``shock_frac`` is the shock's
  share of the galaxy's total Hβ, the photoionized part being the case-B Hβ of
  the stellar ionizing photon rate ``log_nion`` (no LyC escape). The same anchor
  holds on every path and for every ``neb`` backend.
* ``norm="lhalpha"``: *absolute*: the shock Hα luminosity is set directly by
  ``shock_log_lhalpha`` (``log10(L_Hα / [erg/s])``), decoupled from the star
  formation rate. Preferred for AGN narrow-line-region / outflow / SN-remnant
  shocks that are unrelated to the young-stellar Hα budget.

The kinematic/structural parameters (``shock_velocity``,
``shock_log_density``, ``shock_b_over_sqrt_n``) and the categorical knobs
(``abundance``, ``component``) are shared by both normalizations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import jax.numpy as jnp
import numpy as np

from tengri.components.nebular._params import DEFAULT_SHOCK_LOGZ_GAS
from tengri.components.nebular._shared import line_kinematics_for, rendered_line_centers_and_widths
from tengri.components.nebular.shock import (
    SHOCK_LHA_LOG_REF,
    _shock_grid,
    _shock_line_arrays,
    compute_shock_sed,
    shock_line_ratios,
)
from tengri.components.sed_model_component import SEDModelComponent
from tengri.forward.line_catalog import line_match_tolerance
from tengri.observation.line_projection import split_amplitude
from tengri.protocols.component import SEDComponentConfig
from tengri.utils.physics_constants import LOG10_CASE_B_HBETA_PER_IONIZING_PHOTON
from tengri.utils.scale import apply_log10_scale, pow10 as _pow10

#: Floor on the wavelength separation [Å] at which a shock line is added to a nebular
#: catalog line; the actual match window is ``max(this, 1e-4 * catalog
#: wavelength)``, the same 30 km/s relative rule every line match uses (#3998). Both are
#: vacuum; the MAPPINGS wavelengths come from rounded labels and sit a few tenths of an Å
#: from the catalog's, well inside this, while the closest doublet in the catalog
#: ([O II] 3727/3730) is 2.8 Å apart.
_CATALOG_MATCH_TOL_AA = 1.0
_LN10 = float(np.log(10.0))

_SHOCK_LHA_LOG_REF: float = SHOCK_LHA_LOG_REF


def _safe_log10(x):
    """log10 of a non-negative ratio, 0 where it is 0 (the lines are then all zero)."""
    pos = x > 0.0
    return jnp.where(pos, jnp.log10(jnp.where(pos, x, 1.0)), 0.0)


__all__ = ["ShockNebular", "ShockNebularConfig"]


@dataclass(frozen=True)
class ShockNebularConfig(SEDComponentConfig):
    """Static (non-traced) configuration for :class:`ShockNebular`.

    Attributes
    ----------
    name : str
        Diagnostic identifier. Default ``"shock"``.
    norm : str
        Normalization mode: ``"frac"`` (relative to the galaxy's approximate
        Hα) or ``"lhalpha"`` (absolute ``shock_log_lhalpha``). Default
        ``"frac"``.
    abundance : str
        MAPPINGS abundance set: ``"solar"`` | ``"2xsolar"`` | ``"lmc"`` |
        ``"smc"`` | ``"dopita2005"``, or ``"allen2008"`` for the hardcoded
        Allen+2008 Table 5 (no grid file needed). Default ``"solar"``.
    component : str
        Emission component: ``"shock"`` (post-shock only) | ``"precursor"``
        (pre-shock photoionization) | ``"combined"`` (sum). Default
        ``"combined"``.
    model : str
        Shock library: ``"mappings"`` (MAPPINGS V, 3MdBs) | ``"flury2025"``
        (Flury et al. 2025, which ignores ``abundance`` and reads
        ``shock_logZ_gas``). Default ``"mappings"``.
    """

    name: str = "shock"
    norm: str = "frac"
    abundance: str = "solar"
    component: str = "combined"
    model: str = "mappings"


class ShockNebular(SEDModelComponent):
    r"""MAPPINGS V shock-driven nebular emission (composable, additive).

    Reads its free parameters from the ``shock_*`` bucket
    (``tengri.components.nebular._params.SHOCK_PARAMS``, registered by
    ``Parameters(shock=True, shock_model=...)`` / the ``shock`` grammar group) rather than
    auto-declaring them, so it composes with: and never double-declares
    against: the photoionized nebular backend.

    Cross-component contract
    ------------------------
    Reads: nothing required. The ``norm="frac"`` path uses ``sed_in`` (the SED
    accumulated by upstream components) only to set the *normalization* of the
    shock template.
    Publishes: ``sed_shock`` (erg/s/Hz, the shock contribution) and
    ``L_shock`` (erg/s, its frequency integral).

    Notes
    -----
    **JIT-compatible**: yes. ``predict`` is pure JAX; the categorical knobs
    (``norm``, ``abundance``, ``component``) are static config, not traced.

    **Composability**: this component is *additive*. The photoionized nebular
    backend publishes ``sed_nebular``; this component publishes ``sed_shock``;
    the two are summed in ``sed_intrinsic`` and both are reddened by the dust
    screen. A model may run shock alone (``neb={'type':'none'}`` + ``shock``),
    photoionization alone, or both together.

    **Dust attenuation** (#1434): shock emission is attenuated by the two-component
    dust screen (young-limit: ``tau_bc·k_bc + tau_diff·k_diff``) the same way as
    nebular continuum. This is defensible for star-formation-linked shocks (``norm='frac'``
    mode), which originate in young stellar populations behind the birth cloud. For
    AGN outflow or NLR shocks (``norm='lhalpha'`` mode), the screen geometry is an
    approximation: MAPPINGS traces often originate in partially or fully unobscured
    AGN-driven outflows, so the birth-cloud dust in front of them is not the physical
    situation. Measure the effect with synthetic fixtures before using shock in
    conjunction with high-optical-depth dust models. Single-component dust models
    (single-screen attenuation) are unaffected: they screen the total ``sed_intrinsic``
    and have no separate shocked-gas treatment.

    References
    ----------
    .. [1] M. A. Allen et al., "The MAPPINGS III Library of Fast Radiative
       Shock Models," ApJS, 178, 20 (2008). https://doi.org/10.1086/589652
    .. [2] C. Alarie & C. Morisset, "Extensive Online Shock Model Database,"
       Rev. Mex. Astron. Astrofis., 55, 377 (2019).
       https://doi.org/10.22201/ia.01851101p.2019.55.02.21
    """

    #: Forms its SED and band table in the state's SED unit, hat = L_nu / U (#1388).
    supports_sed_unit: ClassVar[bool] = True

    config: ShockNebularConfig = ShockNebularConfig()
    name: str = "shock"
    parameter_prefix: str = "shock_"
    # Justified by design: load() returns None only for abundance="allen2008", the
    # hardcoded Allen+2008 table (see load() and shock.compute_shock_sed); a missing
    # MAPPINGS grid raises FileNotFoundError (#3626).
    requires_template_data: ClassVar[bool] = False

    #: Parameters beyond the ``shock_`` prefix the component reads: the width and offset of its
    #: lines, which the observation's kinematic groups set like those of every rendered line.
    extra_parameter_prefixes: ClassVar[tuple[str, ...]] = ("eline_",)

    #: The model's observation (its kinematic groups give each line its width); ``None`` is a
    #: photometry-only model. Set by the component factory.
    observation: Any | None = None

    # Params are supplied by the ``shock_*`` bucket, not auto-declared here.
    #: The stellar ionizing photon rate: the ``norm="frac"`` anchor is a share of its
    #: case-B Hβ. Required, not optional: a missing optional input reads as 0.0, one
    #: photon per second, which would silently zero the shock.
    inputs: ClassVar[dict[str, str]] = {"log_nion": "dex"}
    outputs: ClassVar[dict[str, str]] = {"sed_shock": "erg/s/Hz"}

    #: The MAPPINGS V ratio cubes thread as a JIT argument rather than baking
    #: into the graph. Without this the selected cube was an XLA ``Constant`` on
    #: every compile: 3.73 MB against a 0.05 MB bare-stellar floor (#1694).
    accepts_threaded_templates: ClassVar[bool] = True

    def load(self, wave: jnp.ndarray | None = None) -> Any | None:
        """Load the ratio cubes of the configured shock library at build time.

        Parameters
        ----------
        wave : ndarray, optional
            Unused: the shock grid is wavelength-independent (it carries its
            own line wavelengths). Present for the :meth:`load` contract.

        Returns
        -------
        ShockTemplateGrid or None
            ``None`` for ``abundance="allen2008"``, in which case
            :meth:`predict` uses the hardcoded Allen+2008 table.

        Raises
        ------
        FileNotFoundError
            If the shock grid file is absent (#3626).

        Notes
        -----
        **JIT-compatible**: no, build-time only, which is the point.
        """
        from tengri.components.nebular.shock import load_shock_template_grid

        return load_shock_template_grid(self.config.abundance, shock_model=self.config.model)

    def _logZ_gas(self, p):
        """Gas metallicity log10(Z/Zsun) the library is read at; only ``flury2025`` uses it."""
        if self.config.model != "flury2025":
            return DEFAULT_SHOCK_LOGZ_GAS
        return p.get("logZ_gas", DEFAULT_SHOCK_LOGZ_GAS)

    def slice_params(self, params):
        """The ``shock_`` parameters without their prefix, plus the line-kinematic ones whole."""
        p = super().slice_params(params)
        return {**p, **{k: v for k, v in params.items() if k.startswith("eline_")}}

    def _line_kinematics(self, p):
        """Per-line width and offset: the observation's groups matched on the MAPPINGS V lines."""
        g = _shock_grid(self.config.model, self.config.abundance)
        catalog = None if g is None else np.asarray(g["line_wavelengths_aa"])
        return line_kinematics_for(p, self.observation, catalog)

    def _band_table_bands(self, p, sed_in, log_nion, coeff, templates, *, sed_unit_log10=0.0):
        """Observed and rest shock bands from the per-line band coefficients.

        Uses the same H-alpha anchor and the same line luminosities as
        :meth:`predict` (both come from :meth:`_halpha_anchor` and
        :func:`_shock_line_arrays`), so the result equals the per-call filter
        integral of the shock SED. Under float32 the bands carry the same
        reference-scale offset as the SED, and at a nonzero SED unit the same
        unit subtraction.
        """
        l_shock_halpha, _f32 = self._halpha_anchor(p, sed_in, log_nion, templates)
        _, lums = _shock_line_arrays(
            p["velocity"],
            l_shock_halpha,
            shock_log_density=p["log_density"],
            shock_b_over_sqrt_n=p["b_over_sqrt_n"],
            shock_abundance=self.config.abundance,
            shock_component=self.config.component,
            templates=templates,
            shock_model=self.config.model,
            shock_logZ_gas=self._logZ_gas(p),
        )
        band = jnp.einsum("i,icf->cf", lums, jnp.asarray(coeff))
        offset = (_SHOCK_LHA_LOG_REF if _f32 else 0.0) - sed_unit_log10
        if offset != 0.0:
            band = apply_log10_scale(band, offset)
        return {"shock_phot_lnu_precomp": band[0], "shock_restband_lnu_precomp": band[1]}

    def _log_line_lums(self, p, sed_in, log_nion, templates):
        """Shock line wavelengths [Å, vacuum] and log10 luminosities [dex, erg/s].

        Same anchor and line ratios as :meth:`predict`. A line with zero
        luminosity is ``-inf``; the log never sees a zero, so its gradient is finite.
        """
        waves, lums, log_scale = self._anchored_lines(p, sed_in, log_nion, templates)
        lit = lums > 0.0
        log_lums = jnp.where(lit, jnp.log10(jnp.where(lit, lums, 1.0)), -jnp.inf)
        return waves, log_lums + log_scale

    def _anchored_lines(self, p, sed_in, log_nion, templates):
        """Line wavelengths [Å], luminosities in units of ``10**log_scale`` erg/s, log_scale.

        The unit is 1 erg/s, or the float32 reference of the H-alpha anchor.
        """
        l_shock_halpha, _f32 = self._halpha_anchor(p, sed_in, log_nion, templates)
        waves, lums = _shock_line_arrays(
            p["velocity"],
            l_shock_halpha,
            shock_log_density=p["log_density"],
            shock_b_over_sqrt_n=p["b_over_sqrt_n"],
            shock_abundance=self.config.abundance,
            shock_component=self.config.component,
            templates=templates,
            shock_model=self.config.model,
            shock_logZ_gas=self._logZ_gas(p),
        )
        return jnp.asarray(waves), lums, SHOCK_LHA_LOG_REF if _f32 else 0.0

    def _add_catalog_lines(self, state_in, state_out, params, template_data):
        """Add the shock line luminosities to the published nebular line catalog.

        Each shock line is added to its nearest catalog line, within
        ``line_match_tolerance(catalog wavelength, _CATALOG_MATCH_TOL_AA)``; shock
        lines that share a catalog line are summed
        (the Flury grid lists pairs closer than 1 Å, such as H I 3889 and He I 3889).
        Shock lines with no catalog counterpart stay in the SED (``sed_shock``) only: the
        catalog's line list is the nebular backend's.

        Publishes ``log_shock_line_lums`` (the shock part, aligned with
        ``line_waves``) and ``log_line_lums_nebular`` (the photoionized part), and
        replaces ``log_line_lums`` / ``line_lums`` by their sum. Dust components that
        redden the shock through its own screen read the two parts separately.
        Without a published catalog (a backend with no discrete lines, or the
        nebular grid path) nothing is added.

        Parameters
        ----------
        state_in, state_out : ForwardState
            The state before and after the shock SED was added. The anchor reads
            ``state_in``, as :meth:`predict` does.
        params : mapping
            Full parameter dict.
        template_data : dict or None
            Threaded templates (see :meth:`threaded_templates`).

        Returns
        -------
        ForwardState
            ``state_out`` with the catalog keys updated.
        """
        derived = state_out.derived
        cat_waves = derived.get("line_waves")
        log_neb = derived.get("log_line_lums")
        if cat_waves is None or log_neb is None:
            return state_out
        p = self.slice_params(params)
        sed_in = (
            state_in.sed_intrinsic
            if state_in.sed_intrinsic is not None
            else jnp.zeros_like(state_in.wave)
        )
        shock_waves, log_shock_lines = self._log_line_lums(
            p, sed_in, state_in.derived["log_nion"], self.threaded_templates(template_data)
        )
        cat_waves = jnp.asarray(cat_waves)
        log_neb = jnp.asarray(log_neb)
        dist = jnp.abs(cat_waves[:, None] - shock_waves[None, :])
        # Each shock line goes to its nearest catalog line, within the tolerance, and
        # counts once. Shock lines that share a catalog line add in linear luminosity
        # at the float32-safe reference scale. The window widens with the catalog
        # wavelength (30 km/s), so infrared lines match the way every other line does.
        nearest = jnp.argmin(dist, axis=0)
        tol = line_match_tolerance(cat_waves, _CATALOG_MATCH_TOL_AA)[nearest]
        take = (nearest[None, :] == jnp.arange(cat_waves.shape[0])[:, None]) & (
            jnp.min(dist, axis=0) <= tol[None, :]
        )
        take = take & jnp.isfinite(log_shock_lines)[None, :]
        n_taken = jnp.sum(take, axis=1)
        has_shock = n_taken > 0
        masked = jnp.where(take, log_shock_lines[None, :], -jnp.inf)
        weight = jnp.where(
            take, _pow10(jnp.where(take, log_shock_lines[None, :], 0.0) - _SHOCK_LHA_LOG_REF), 0.0
        )
        summed = jnp.sum(weight, axis=1)
        log_sum = jnp.log10(jnp.where(summed > 0.0, summed, 1.0)) + _SHOCK_LHA_LOG_REF
        # One line is passed through unchanged, so a one-to-one match is exact.
        log_shock = jnp.where(n_taken > 1, log_sum, jnp.max(masked, axis=1))
        log_shock = jnp.where(has_shock, log_shock, -jnp.inf)
        safe_shock = jnp.where(has_shock, log_shock, 0.0)
        total = jnp.where(
            has_shock,
            jnp.logaddexp(log_neb * _LN10, safe_shock * _LN10) / _LN10,
            log_neb,
        )
        updates = {
            "log_shock_line_lums": log_shock,
            "log_line_lums_nebular": log_neb,
            "log_line_lums": total,
        }
        # The linear catalog is the combined log catalog, not the old linear one plus
        # the shock: ``line_lums`` [erg/s] is past the float32 range, so it is never read
        # back (test_no_raw_erg_s_derived_read). The nebular component publishes the two
        # together, so a 1-D log catalog means the linear one is published as well.
        if jnp.ndim(log_neb) == 1:
            updates["line_lums"] = _pow10(total)
        return state_out.with_(derived=state_out.derived.with_(**updates))

    def _halpha_anchor(self, p: dict[str, Any], sed_in: jnp.ndarray, log_nion, templates):
        """Shock H-alpha luminosity anchor, and whether the float32 path is active.

        Returns ``(l_shock_halpha, _f32)``. The anchor is the one :meth:`predict`
        scales the shock template by; the photometry band table and the line catalog
        reuse it so every path shares one normalization. Under float32 the anchor is
        carried at the reference ``_SHOCK_LHA_LOG_REF`` (see the notes in the body).
        ``log_nion`` is log10 of the stellar ionizing photon rate [photons/s];
        ``templates`` are the threaded MAPPINGS V cubes (see :meth:`predict`).
        """
        # Float32 (#1206): the shock Hα luminosity is ~1e41 erg/s, ``inf`` in
        # float32 (max 3.4e38): so ``l_shock_halpha * <line profile>`` becomes
        # ``inf * 0 = nan`` even though the resulting SED (~1e26 erg/s/Hz) is
        # perfectly representable. The shock SED is *exactly* linear in
        # ``l_shock_halpha`` (verified: ×10 per dex), so on the float32 path we
        # carry the shape at a REFERENCE Hα and re-apply only the residual as a
        # log10 offset. Float64 keeps the linear expressions, bit-identical.
        #
        # The reference matters. Evaluating at unit Hα forces the whole ~41 dex
        # onto ``apply_log10_scale``, whose Jacobian is exactly ``10**offset``:
        # 1e41, past the float32 maximum (3.4e38), so the FORWARD stayed finite
        # while the reverse pass produced NaN and broke float32 NUTS. Splitting
        # the scale (reference 1e30, residual ~11 dex) keeps the carried array
        # (~1e18) AND the derivative (~1e11) comfortably in range. The split is
        # exact: the shock SED is linear in L_Hα (verified x10/dex).
        # Gate on ``sed_in``: the SED actually being accumulated. This is the
        # quantity whose range is at stake, so it is the honest thing to key on.
        #
        # ``wave`` and ``sed_in`` carry the same dtype at every gate-bearing component
        # (measured in exact/WavePrecomp x float64/pure float32), so gating on either
        # is equivalent; this one names the array whose magnitude the rescale protects.
        _f32 = jnp.asarray(sed_in).dtype == jnp.float32

        if self.config.norm == "lhalpha":
            _log_l_shock_halpha = jnp.asarray(p["log_lhalpha"])
            l_shock_halpha = (
                _pow10(_log_l_shock_halpha - _SHOCK_LHA_LOG_REF)
                if _f32
                else jnp.power(10.0, p["log_lhalpha"])
            )
        else:
            # Relative (#3975): ``frac`` is the shock's share of the total Hβ,
            # f = Hβ_shock / (Hβ_shock + Hβ_B), with Hβ_B the case-B Hβ of the
            # stellar ionizing photons. Solving for the shock Hα:
            #   L_Hα,shock = f / (1 - f) * Hβ_B * (Hα/Hβ)_shock.
            # Hβ_B ~1e40 erg/s is carried in log10 (float32 cannot hold it, #1206);
            # ``frac`` stays linear, so the gradient at frac = 0 is finite.
            ratios = shock_line_ratios(
                p["velocity"],
                shock_log_density=p["log_density"],
                shock_b_over_sqrt_n=p["b_over_sqrt_n"],
                shock_abundance=self.config.abundance,
                shock_component=self.config.component,
                templates=templates,
                shock_model=self.config.model,
                shock_logZ_gas=self._logZ_gas(p),
            )
            log_ha_per_hb = _safe_log10(ratios["HA_6563A"]) - _safe_log10(ratios["Hb_4861A"])
            log_scale = (
                jnp.asarray(log_nion) + LOG10_CASE_B_HBETA_PER_IONIZING_PHOTON + log_ha_per_hb
            )
            if _f32:
                log_scale = log_scale - _SHOCK_LHA_LOG_REF
            frac = p["frac"]
            l_shock_halpha = frac / (1.0 - frac) * _pow10(log_scale)

        return l_shock_halpha, _f32

    def predict(
        self,
        p: dict[str, Any],
        sed_in: jnp.ndarray,
        wave: jnp.ndarray,
        templates: Any | None = None,
        *,
        log_nion: jnp.ndarray,
        sed_unit_log10: float = 0.0,
    ) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
        r"""Add MAPPINGS V shock emission to the running SED.

        Parameters
        ----------
        p : dict[str, ndarray]
            Shock parameters, ``shock_`` prefix stripped: ``frac``,
            ``log_lhalpha``, ``velocity`` [km/s], ``log_density`` [dex cm^-3],
            ``b_over_sqrt_n`` [μG].
        sed_in : ndarray, shape (n_wave,)
            SED accumulated so far [erg/s/Hz]. Its dtype selects the float32
            path; its values do not enter the shock.
        wave : ndarray, shape (n_wave,)
            Rest-frame wavelength grid [Angstrom].
        templates : ShockTemplateGrid, optional
            MAPPINGS V ratio cubes, supplied by :meth:`apply` from the threaded
            ``template_data`` so they arrive as a JIT argument rather than a
            baked constant (#1694). ``None`` falls back to the module-level
            cache: correct, but 3.73 MB per compile.
        log_nion : ndarray, scalar
            log10 of the stellar hydrogen-ionizing photon rate [dex, photons/s],
            the ``norm="frac"`` anchor. Supplied from ``state.derived``.
        sed_unit_log10 : float, optional
            log10 of the SED unit the shock emission is returned in [dex]
            (#1388): ``sed_shock`` is ``L_nu / 10**sed_unit_log10``. Default
            0.0, physical [erg/s/Hz]; the unit-0.0 float64 path adds no op. Only 0.0 and
            ``SED_UNIT_LOG10_F32`` (a division by exactly 2**100) are valid.

        Returns
        -------
        sed_out : ndarray, shape (n_wave,)
            ``sed_in`` plus the shock contribution [erg/s/Hz].
        published : dict
            ``{"sed_shock": ndarray}``: the shock contribution [erg/s/Hz].
            Its total luminosity is recoverable as :math:`-\int S_\nu\,d\nu`.

        Notes
        -----
        .. math::

            L_{\mathrm{H}\alpha}^{\mathrm{shock}} =
            \begin{cases}
              \dfrac{f}{1-f}\, \epsilon_{\mathrm{H}\beta}\, Q_H\,
                \left(\dfrac{\mathrm{H}\alpha}{\mathrm{H}\beta}\right)_{\rm shock}
                & \text{norm=frac}\\
              10^{\,\log L_{\mathrm{H}\alpha}} & \text{norm=lhalpha}
            \end{cases}

        with :math:`f` = ``shock_frac`` [dimensionless, < 1], the shock's share of
        the total Hβ, :math:`f = L_{\mathrm{H}\beta}^{\rm shock} /
        (L_{\mathrm{H}\beta}^{\rm shock} + \epsilon_{\mathrm{H}\beta} Q_H)`;
        :math:`Q_H = 10^{\rm log\_nion}` [photons/s];
        :math:`\epsilon_{\mathrm{H}\beta} = 4.778\times10^{-13}` erg, the case-B
        Hβ energy per ionizing photon at T = 1e4 K, n_e = 100 cm^-3 (Storey & Hummer
        1995 [1]_); and the shock Hα/Hβ from the MAPPINGS V ratios at the shock's
        velocity, density and field. The shock template is then scaled to this Hα
        anchor by :func:`tengri.components.nebular.shock.compute_shock_sed`.

        *Approximation*: the photoionized Hβ is case B with no LyC escape. A
        backend's own Hβ agrees with it to 0.6-1.7 % for Cue at ``neb_fesc = 0``
        (logU -3.5 to -1.5, log(Z/Zsun) -1 to 0); at ``neb_fesc > 0`` the backend's
        Hβ is lower (0.59x at ``neb_fesc = 0.3`` for Cue), and ``shock_frac`` stays
        a share of the escape-free case-B Hβ.

        **JIT-compatible**: yes; differentiable in every parameter, with a finite
        gradient at ``shock_frac = 0``.

        References
        ----------
        .. [1] Storey, P. J. & Hummer, D. G. 1995, "Recombination line intensities for hydrogenic
           ions-IV. Total recombination coefficients and machine-readable tables for Z=1 to 8",
           MNRAS 272, 41. doi:10.1093/mnras/272.1.41
        """
        l_shock_halpha, _f32 = self._halpha_anchor(p, sed_in, log_nion, templates)
        shock_sed = compute_shock_sed(
            wave,
            p["velocity"],
            l_shock_halpha,
            shock_log_density=p["log_density"],
            shock_b_over_sqrt_n=p["b_over_sqrt_n"],
            shock_abundance=self.config.abundance,
            shock_component=self.config.component,
            line_sigma_kms=self._line_kinematics(p),
            templates=templates,
            shock_model=self.config.model,
            shock_logZ_gas=self._logZ_gas(p),
        )
        offset = (_SHOCK_LHA_LOG_REF if _f32 else 0.0) - sed_unit_log10
        if offset != 0.0:
            shock_sed = apply_log10_scale(shock_sed, offset)
        return sed_in + shock_sed, {"sed_shock": shock_sed}

    def apply(
        self,
        state: Any,
        params: Any,
        ssp_data: Any | None = None,
        template_data: Any | None = None,
        ztable_data: Any | None = None,
    ) -> Any:
        """Add shock emission to the SED and its lines to the nebular line catalog.

        :meth:`_apply_sed` adds the shock SED (and, under WavePrecomp, its band
        table). :meth:`_add_catalog_lines` then adds the shock line luminosities
        to the discrete line catalog the nebular component published, so every
        line surface (``pred.lines``, ``predict_line_fluxes``, line-flux fits)
        sees the shock as the SED does (#3924). Both read the SED as it was
        before the shock was added, the anchor :meth:`predict` uses.
        """
        out = self._apply_sed(
            state, params, ssp_data=ssp_data, template_data=template_data, ztable_data=ztable_data
        )
        out = self._publish_band_lines(state, out, params, template_data)
        return self._add_catalog_lines(state, out, params, template_data)

    def _rendered_band_lines(self, p, sed_in, log_nion, templates, sed_unit_log10):
        """Rendered centers [Å], widths [km/s], log10 luminosities [dex, erg/s] and amplitudes.

        The log luminosities are physical; ``amp`` carries the unit of ``sed_shock``
        (#1388), as the nebular component's ``line_band_amp`` does.
        """
        waves, lums, log_scale = self._anchored_lines(p, sed_in, log_nion, templates)
        log_lums, amp = split_amplitude(lums, log_scale)
        if sed_unit_log10 != 0.0:
            amp = amp / 2.0**100
        centers, sigma = rendered_line_centers_and_widths(waves, self._line_kinematics(p))
        return centers, sigma, log_lums, amp

    def _publish_band_lines(self, state_in, state_out, params, template_data):
        """Publish the shock lines the exact band projection takes off the node grid (#4255).

        The rendered centers and widths, and every line's intrinsic log luminosity, from the
        same anchor and line list :meth:`predict` renders. The projection reads them with
        ``sed_shock`` and the dust component's ``sed_shock_attenuated``.
        """
        p = self.slice_params(params)
        sed_in = (
            state_in.sed_intrinsic
            if state_in.sed_intrinsic is not None
            else jnp.zeros_like(state_in.wave)
        )
        centers, sigma, log_lums, amp = self._rendered_band_lines(
            p,
            sed_in,
            state_in.derived["log_nion"],
            self.threaded_templates(template_data),
            state_in.sed_unit_log10,
        )
        return state_out.with_(
            derived=state_out.derived.with_(
                shock_line_band_waves=centers,
                shock_line_sigma_kms=sigma,
                log_shock_line_lums_all=log_lums,
                shock_line_band_amp=amp,
            )
        )

    def _apply_sed(
        self,
        state: Any,
        params: Any,
        ssp_data: Any | None = None,
        template_data: Any | None = None,
        ztable_data: Any | None = None,
    ) -> Any:
        """Add shock emission, publishing a filter-integrated LUT under WavePrecomp.

        Delegates to the inherited orchestration on the exact path, so
        ``approx=None`` behavior is unchanged by construction. Under any LUT
        grid (``WavePrecomp`` or ``SpectrumPrecomp``) it takes over, because
        the inherited LUT is wrong for this component (#1375): it evaluates
        :meth:`predict` at a handful of filter *effective wavelengths*, and
        shock emission is line-dominated, so that samples the continuum
        between lines instead of integrating the lines through the filter
        response.

        It is fixed the same way the photoionized backends handle
        ``nebular_phot_lnu_precomp``: evaluate the shock SED on the full
        wavelength grid (correct line sampling),
        then integrate it through the filter curves with
        :func:`~tengri.observation.photometry.lnu_filter_integral_batch`.

        Publishes ``shock_phot_lnu_precomp`` (observed band) and
        ``shock_restband_lnu_precomp`` (the same integral at ``z=0``; the rest
        band sits at its own pivot and reusing the observed value is what made
        the nebular LUT read 769 % high in ``des_g`` at z=0.5, #1148). Both are
        intrinsic rest-frame Lν (no dust, no cosmology),
        matching the precompute contract; ``predict_via_precomp`` applies the
        young-limit dust screen and the ``(1+z)/(4 pi d_L^2)`` dimming.

        Parameters
        ----------
        state : ForwardState
            Current state; ``state.wave`` and ``state.sed_intrinsic`` supply the
            full-grid context the LUT needs.
        params : mapping
            Full parameter dict (sliced by prefix here).
        ssp_data, template_data : object, optional
            Unused by this component; accepted for protocol conformance.

        Returns
        -------
        ForwardState
            New state with ``sed_intrinsic`` advanced and the shock keys published.

        Raises
        ------
        KeyError
            If ``redshift`` is absent under WavePrecomp. The observed-band
            integral needs it, and defaulting to 0.0 would silently place the
            filters in the wrong frame.

        Notes
        -----
        **JIT-compatible**: yes. The branch is on grid *presence* (static build
        config), not on any traced value.
        """
        if (
            state.derived.get("filter_eff_waves") is None
            and state.derived.get("spec_eff_waves") is None
        ):
            # Exact path: the inherited orchestration is already correct,
            # so do not duplicate it.
            return super().apply(state, params, ssp_data=ssp_data, template_data=template_data)

        p = self.slice_params(params)
        sed_in = (
            state.sed_intrinsic if state.sed_intrinsic is not None else jnp.zeros_like(state.wave)
        )
        # Full grid: identical call to the exact path, so the LUT is built from
        # the same shock SED the exact path adds to sed_intrinsic. A spectrum table
        # needs nothing more: predict_spectrum_via_precomp averages ``sed_shock``
        # over its lattice cells.
        #
        # ``templates=`` matters more here than on the exact path, not less:
        # ``approx="auto"`` resolves to WavePrecomp for every photometry fit, so
        # this branch is what an inference run actually compiles. Threading only
        # in ``super().apply`` would have fixed the forward path and left the
        # 3.73 MB constant in place everywhere it is paid most (#1694).
        log_nion = state.derived["log_nion"]
        sed_out, published = self.predict(
            p,
            sed_in,
            state.wave,
            templates=self.threaded_templates(template_data),
            log_nion=log_nion,
            sed_unit_log10=state.sed_unit_log10,
        )

        fw = state.derived.get("phot_filter_waves_padded")
        ft = state.derived.get("phot_filter_trans_padded")
        if fw is not None and ft is not None:
            if "redshift" not in p:
                raise KeyError(
                    "ShockNebular needs 'redshift' to filter-integrate its "
                    "WavePrecomp LUT into the observed band, but it is absent "
                    "from the parameter dict. Defaulting to 0.0 would put the "
                    "filters in the rest frame and silently mis-weight the "
                    "shock lines."
                )
            # Not routed through ``_band_projection``: shock has no band response
            # and no effective-wavelength fallback, so it has no cascade to share
            # -- only this branch. Going through the helper would mean passing two
            # placeholder arguments to reach the call below.
            band_coeff = (
                template_data.get("shock_band_table") if isinstance(template_data, dict) else None
            )
            if band_coeff is not None:
                # Line-band table (#2324): the lines are placed linearly, so the band is
                # the line luminosities contracted with fixed per-line band coefficients.
                # The per-call filter integrals below are skipped.
                published = {
                    **published,
                    **self._band_table_bands(
                        p,
                        sed_in,
                        log_nion,
                        band_coeff,
                        self.threaded_templates(template_data),
                        sed_unit_log10=state.sed_unit_log10,
                    ),
                }
            else:
                # The band of a line is its profile through the filter, not the node spike
                # the SED renders it as (#4255): the response the exact projection reads.
                from tengri.observation.line_projection import (
                    grid_share,
                    lines_band_lnu,
                    spec_line_response,
                )

                z = jnp.asarray(p["redshift"])
                band_spec = state.derived["phot_band_spec"]
                centers, sigma, log_lums, amp = self._rendered_band_lines(
                    p,
                    sed_in,
                    log_nion,
                    self.threaded_templates(template_data),
                    state.sed_unit_log10,
                )
                amp = amp * grid_share(state.wave, centers, sigma)
                bands = [
                    lines_band_lnu(
                        log_lums, spec_line_response(band_spec, centers, frame_z, sigma), amp
                    )
                    for frame_z in (z, 0.0)
                ]
                published = {
                    **published,
                    "shock_phot_lnu_precomp": bands[0],
                    "shock_restband_lnu_precomp": bands[1],
                }

        new_derived = self._merge_published(state.derived, published)
        return state.with_(sed_intrinsic=sed_out, derived=new_derived)
