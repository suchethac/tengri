# SPDX-License-Identifier: BSD-3-Clause
"""H2 rotational line component of the ``molecular`` group.

Warm H2 gas with a power-law distribution of temperatures emits the pure rotational lines
S(0) to S(7). The luminosities come from
:func:`tengri.components.molecular.h2.h2_log_lums` and pass through the component's own
silicate screen; the stellar dust screen never touches them.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, ClassVar

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from tengri.components.molecular.h2 import (
    LINE_INDICES,
    H2Static,
    build_static,
    h2_log_lums,
    h2_mean_opr,
    load_line_data,
)
from tengri.components.molecular.silicate import H2_K_RATIO, silicate_log_transmission
from tengri.components.nebular._shared import line_kinematics_for, render_nebular_lines
from tengri.components.sed_model_component import SEDModelComponent
from tengri.config.exceptions import ConfigError
from tengri.forward.line_catalog import LineContributor
from tengri.observation.photometry import lnu_filter_integral_batch
from tengri.parameters.priors import Uniform
from tengri.protocols.component import SEDComponentConfig
from tengri.utils.host_array import device_table
from tengri.utils.physics_constants import L_SUN
from tengri.utils.scale import pow10

__all__ = ["H2SEDComponent", "H2SEDComponentConfig"]

#: Names of S(0) to S(7) in the shared line list (``observation/line_list.py``).
_LINE_NAMES = tuple(f"H2_S{i}" for i in range(8))

#: Largest relative difference [dimensionless] between a level-file wavelength and the
#: shared line list that the build accepts. The two sources differ by up to 1.9e-6 (S(5));
#: a mislabeled line differs by more than 1e-2.
_WAVE_TOLERANCE = 1.0e-5


@dataclass(frozen=True)
class H2SEDComponentConfig(SEDComponentConfig):
    """Structural settings of :class:`H2SEDComponent`.

    Attributes
    ----------
    t_low, t_eq, t_high : float
        Lower limit, OPR-break temperature and upper limit of the gas [K].
    geometry : {'screen', 'mixed'}
        Silicate dust geometry.
    rates : {'wan2018', 'flower_roueff1998'}
        H2-H2 collision rate set.
    """

    t_low: float = 100.0
    t_eq: float = 1000.0
    t_high: float = 2000.0
    geometry: str = "screen"
    rates: str = "wan2018"


@functools.cache
def _line_waves_aa() -> np.ndarray:
    """Rest wavelengths of S(0) to S(7) from the level file [Angstrom], read-only."""
    waves = load_line_data()[1][LINE_INDICES] * 1.0e4
    waves.setflags(write=False)
    return waves


class H2SEDComponent(LineContributor, SEDModelComponent):
    """H2 pure rotational lines S(0) to S(7) behind a silicate screen of their own.

    Parameters are the class attributes below (prefix ``mol_h2_``); the structural
    settings are in :class:`H2SEDComponentConfig`.

    Cross-component contract
    ------------------------
    Optional input ``log_L_ir`` [dex]: unused by the physics. Its declaration orders the
    component after dust emission (ADR-0006), so the stellar dust screen never reddens
    the lines.

    Publishes: ``sed_molecular`` [erg/s/Hz], the line SED after extinction;
    ``sed_line_contrib`` [erg/s/Hz], the shared line-contributor SED the spectrum
    projection treats as instrument-only light; ``log_line_lums_molecular`` and
    ``log_line_lums_molecular_attenuated`` [log10 erg/s], before and after extinction;
    ``log_warm_h2_mass`` [log10 Msun]; ``h2_opr`` [dimensionless]; ``L_H2`` [log10 erg/s],
    the summed S(0) to S(7) luminosity after extinction.

    Notes
    -----
    **JIT-compatible**: yes. **Gradient-safe**: yes. The exact path, the WavePrecomp
    photometry path, the SpectrumPrecomp spectrum path and the FeaturePrecomp line
    path (when it tabulates lines; the H2 lines themselves join at the call) are
    supported.

    The line width and offset are those of the observation's kinematic groups, the same
    source the shock and nebular lines use.

    Approximations: the ones of :func:`~tengri.components.molecular.h2.h2_log_lums`.
    """

    name: str = "molecular"
    parameter_prefix: str = "mol_h2_"
    requires_template_data: ClassVar[bool] = True
    config: H2SEDComponentConfig = H2SEDComponentConfig()
    line_catalog_needs_state: ClassVar[bool] = False

    #: Line width and offset come from the observation's ``eline_`` kinematic parameters.
    extra_parameter_prefixes: ClassVar[tuple[str, ...]] = ("eline_",)

    #: The model's observation, whose kinematic groups give each line its width; ``None``
    #: is a photometry-only model. Set by the component factory.
    observation: Any | None = None

    log_mass = Uniform(
        5.0,
        10.0,
        description="log10 of H2 mass between the temperature limits, no helium",
        units="log10(Msun)",
        default=8.0,
    )
    slope = Uniform(
        3.0,
        7.0,
        description="Power-law index n of dN/dT proportional to T^-n",
        units="dimensionless",
        default=4.0,
    )
    log_density = Uniform(
        2.0,
        8.0,
        description="log10 H2 volume density",
        units="log10(cm^-3)",
        default=5.0,
    )
    log_h_ratio = Uniform(
        -4.0,
        1.0,
        description="log10 of the atomic to molecular hydrogen density ratio n(H)/n(H2)",
        units="dex",
        default=-1.0,
    )
    opr_frac = Uniform(
        0.1,
        1.0,
        description="Ortho-to-para ratio over its equilibrium value, below t_eq",
        units="dimensionless",
        default=0.5,
    )
    tau_si = Uniform(
        0.0,
        5.0,
        description="Silicate optical depth at 9.7 um",
        units="dimensionless",
        default=0.0,
    )

    inputs: ClassVar[dict[str, str]] = {}
    optional_inputs: ClassVar[dict[str, str]] = {"log_L_ir": "dex"}
    outputs: ClassVar[dict[str, str]] = {
        "sed_molecular": "erg/s/Hz",
        "log_line_lums_molecular": "dex",
        "log_line_lums_molecular_attenuated": "dex",
        "log_warm_h2_mass": "dex",
        "h2_opr": "dimensionless",
        "L_H2": "dex",
    }

    def load(self, wave: jnp.ndarray | None = None) -> H2Static:
        """Build the level data at the quadrature temperatures, once at build time.

        Parameters
        ----------
        wave : ndarray, optional
            Unused.

        Returns
        -------
        H2Static
            Stored on ``self.data`` by :meth:`precompute`.

        Raises
        ------
        ConfigError
            If a level-file wavelength differs from the shared line list by more than
            ``_WAVE_TOLERANCE`` relative, or the temperature limits are not ordered.
        """
        from tengri.observation.line_list import _NAME_TO_WAVELENGTH

        for name, wave_aa in zip(_LINE_NAMES, _line_waves_aa(), strict=True):
            expected = _NAME_TO_WAVELENGTH[name]
            if abs(wave_aa - expected) > _WAVE_TOLERANCE * expected:
                raise ConfigError(
                    f"H2 level file puts {name} at {wave_aa:.6f} Angstrom; the shared line "
                    f"list has {expected:.6f} Angstrom (relative difference above "
                    f"{_WAVE_TOLERANCE:g})."
                )
        einstein_a, wave_um = load_line_data()
        cfg = self.config
        return build_static(einstein_a, wave_um, cfg.rates, cfg.t_low, cfg.t_eq, cfg.t_high)

    def _static(self) -> H2Static:
        if getattr(self, "data", None) is None:
            raise ConfigError(
                "molecular: the H2 level data is not built; precompute() has not run on "
                "this component."
            )
        return self.data

    def slice_params(self, params):
        """The ``mol_h2_`` parameters without their prefix, plus the ``eline_`` ones whole."""
        p = super().slice_params(params)
        return {**p, **{k: v for k, v in params.items() if k.startswith("eline_")}}

    def line_catalog_waves(self) -> np.ndarray:
        """Rest-frame vacuum wavelengths of S(0) to S(7) [Angstrom]."""
        return _line_waves_aa()

    def _log_lums(self, p) -> tuple[jnp.ndarray, jnp.ndarray]:
        """log10 L [erg/s] of S(0) to S(7) before and after the silicate screen."""
        intrinsic = h2_log_lums(
            p["log_mass"],
            p["slope"],
            p["log_density"],
            p["log_h_ratio"],
            p["opr_frac"],
            self._static(),
        )
        transmission = silicate_log_transmission(
            p["tau_si"], device_table(H2_K_RATIO), self.config.geometry
        )
        return intrinsic, intrinsic + transmission

    def line_catalog_log_lums(self, params, state=None, *, redden=True):
        """log10(L / [erg/s]) of S(0) to S(7), after the component's own screen if ``redden``."""
        intrinsic, attenuated = self._log_lums(self.slice_params(params))
        return attenuated if redden else intrinsic

    def predict(self, p, sed_in, wave, **inputs):
        """Add the H2 lines to the SED and publish their luminosities.

        Parameters
        ----------
        p : mapping
            ``mol_h2_`` parameters without their prefix, and the ``eline_`` parameters.
        sed_in : ndarray, shape (n_wave,)
            Rest-frame SED [erg/s/Hz].
        wave : ndarray, shape (n_wave,)
            Rest-frame wavelength grid [Angstrom].
        **inputs
            Optional ``log_L_ir``, unused.

        Returns
        -------
        sed_out : ndarray, shape (n_wave,)
            ``sed_in`` plus the lines [erg/s/Hz].
        published : dict
            The keys listed in the class docstring.
        """
        intrinsic, attenuated = self._log_lums(p)
        line_sed = self._line_sed(p, wave)
        published = {
            "sed_molecular": line_sed,
            "sed_line_contrib": line_sed,
            "log_line_lums_molecular": intrinsic,
            "log_line_lums_molecular_attenuated": attenuated,
            "log_warm_h2_mass": jnp.asarray(p["log_mass"]),
            "h2_opr": h2_mean_opr(p["slope"], p["opr_frac"], self._static()),
            "L_H2": logsumexp(attenuated * jnp.log(10.0)) / jnp.log(10.0),
        }
        return sed_in + line_sed, published

    def _line_sed(self, p, wave):
        """The rendered H2 line SED on ``wave`` [Angstrom], after the silicate screen."""
        _, attenuated = self._log_lums(p)
        waves = self.line_catalog_waves()
        return (
            render_nebular_lines(
                device_table(waves),
                pow10(attenuated - jnp.log10(L_SUN)),  # in Lsun: erg/s overflows float32
                wave,
                line_kinematics_for(p, self.observation, waves),
            )
            * L_SUN
        )

    def apply(self, state, params, ssp_data=None, template_data=None, ztable_data=None):
        """Full-grid predict plus, under WavePrecomp, the band-integrated line tables.

        The base ``apply`` would sample this component at the filter effective wavelengths;
        the H2 lines are narrower than any bandpass, so the band tables integrate the
        rendered line SED through each filter, the way the reference line contributor does.
        """
        # The base class would integrate a line at the filter's effective wavelength;
        # the band tables here integrate the line SED through each filter.
        eff = state.derived.get("filter_eff_waves")
        bare = state.with_(derived=state.derived.with_(filter_eff_waves=None))
        out = super().apply(bare, params, ssp_data, template_data, ztable_data)
        # predict rendered the line SED on state.wave and published it; the band and
        # spectrum tables integrate that same array instead of rendering it again.
        sed = out.derived["sed_molecular"]
        published = {}
        fw = state.derived.get("phot_filter_waves_padded")
        if eff is not None and fw is not None:
            ft = state.derived["phot_filter_trans_padded"]
            convention = state.derived["phot_band_spec"].convention
            z = self.slice_params(params)["redshift"]
            published["line_contrib_phot_lnu_precomp"] = lnu_filter_integral_batch(
                sed, state.wave, fw, ft, z, convention=convention
            )
            published["line_contrib_restband_lnu_precomp"] = lnu_filter_integral_batch(
                sed, state.wave, fw, ft, 0.0, convention=convention
            )
        spec_eff = state.derived.get("spec_eff_waves")
        if spec_eff is not None:
            # SpectrumPrecomp: rest-frame Lν per lattice cell on the spec_eff_waves
            # grid, same units/frame as nebular_spec_lnu_precomp
            # (observation/predict_spectrum_via_precomp: rest-frame Lν at the
            # source's z, erg/s/Hz). The silicate screen is already inside `sed`;
            # predict_spectrum_via_precomp adds this bucket to the nebular family
            # and applies the instrument kernel only.
            from tengri.observation.spectrum import lattice_cell_lnu

            published["line_contrib_spec_lnu_precomp"] = lattice_cell_lnu(
                spec_eff, state.wave, sed
            )
        derived = self._merge_published(out.derived, published)
        return out.with_(derived=derived.with_(filter_eff_waves=eff))

    def _apply_spec_precomp(self, p, sed_in, spec_eff_waves, **inputs):
        """H2's spectrum-table contribution ships through
        ``line_contrib_spec_lnu_precomp`` (lattice cell means, published in
        :meth:`apply`), not through ``molecular_spec_lnu_precomp``.

        The per-component spec-lnu bucket is summed by
        ``predict_spectrum_via_precomp`` into the *stellar* family, which takes
        the stellar velocity kernel and the dust split; a line contributor takes
        the instrument kernel only with its screen inside the table. Publishing
        both would double-count the lines and send them through the wrong
        kernel, so this component opts out of the per-component bucket and
        leaves :meth:`predict`'s full-grid output (``sed_molecular`` etc.)
        intact.
        """
        return {}
