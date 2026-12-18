# SPDX-License-Identifier: BSD-3-Clause
"""A test-only line contributor, and the way to put it into a model's chain.

``make_contributor`` builds a component that owns a fixed list of lines, each with a
fixed luminosity, behind an optional gray screen of its own. It renders the lines into
the SED through the exact Gaussian renderer and publishes the shared ``line_contrib``
keys the way a real contributor must, so every surface of a model that carries it can be
checked against the same luminosity. It is never registered: the factory removes it from
the component registry the moment the class exists, and ``with_contributors`` puts the
instances into the chain of the models built inside it only.
"""

from __future__ import annotations

import weakref

import jax.numpy as jnp
import numpy as np

from tengri.components.nebular._shared import render_nebular_lines
from tengri.components.sed_model_component import _REGISTRY, SEDModelComponent
from tengri.forward.line_catalog import LineContributor
from tengri.observation.photometry import lnu_filter_integral_batch
from tengri.utils.scale import pow10

H2_S1_AA = 170348.46  # vacuum [Angstrom]
H2_S1_LOG_L = 40.0  # log10(L / [erg/s])
LINE_SIGMA_KMS = 100.0


def make_contributor(
    name="test_h2",
    *,
    waves=(H2_S1_AA,),
    log_lums=(H2_S1_LOG_L,),
    screen_tau=0.0,
    needs_state=False,
):
    """Build one contributor instance with fixed lines [Angstrom, dex re erg/s].

    Parameters
    ----------
    name : str
        Component name; its parameter prefix is ``name + "_"``. Unique per chain.
    waves, log_lums : sequence of float
        The lines' vacuum wavelengths [Angstrom] and ``log10(L / [erg/s])``.
    screen_tau : float
        Optical depth of the component's own gray screen; 0 is no screen.
    needs_state : bool
        Value of ``line_catalog_needs_state``.
    """
    _name = name

    class _Lines(LineContributor, SEDModelComponent):
        name = _name
        parameter_prefix = f"{_name}_"
        requires_template_data = False
        declares_no_parameters = True
        line_catalog_needs_state = needs_state

        def line_catalog_waves(self):
            return np.asarray(waves, dtype=np.float64)

        def line_catalog_log_lums(self, params, state=None, *, redden=True):
            log_lums_arr = jnp.asarray(log_lums, dtype=float)
            return log_lums_arr - (screen_tau / np.log(10.0) if redden else 0.0)

        def _line_sed(self, wave):
            lums = pow10(self.line_catalog_log_lums({}, None))
            return render_nebular_lines(
                jnp.asarray(self.line_catalog_waves()), lums, wave, LINE_SIGMA_KMS
            )

        def predict(self, p, sed_in, wave, **inputs):
            return sed_in + self._line_sed(wave), {}

        def apply(self, state, params, ssp_data=None, template_data=None, ztable_data=None):
            # The base class would integrate a line at the filter's effective wavelength;
            # the band tables here integrate the line SED through each filter.
            eff = state.derived.get("filter_eff_waves")
            bare = state.with_(derived=state.derived.with_(filter_eff_waves=None))
            out = super().apply(bare, params, ssp_data, template_data, ztable_data)
            sed = self._line_sed(state.wave)
            published = {"sed_line_contrib": sed}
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
            derived = self._merge_published(out.derived, published)
            return out.with_(derived=derived.with_(filter_eff_waves=eff))

    _REGISTRY.pop(_name, None)
    return _Lines()


_OWNERS = weakref.WeakKeyDictionary()
_PENDING: list = []


def install(monkeypatch):
    """Make a model carry the contributors it was built with in its chain.

    Patches ``SEDModel._build_chain_configs``, the one place every chain build starts
    from, so a chain rebuilt later (a lazy build, a table twin's) still has them.
    """
    from tengri import SEDModel

    real = SEDModel._build_chain_configs

    def build_chain(self):
        chain = list(real(self))
        owners = _OWNERS.setdefault(self, tuple(_PENDING))
        at = next((i for i, c in enumerate(chain) if c.name == "igm"), len(chain))
        chain[at:at] = owners
        return chain

    monkeypatch.setattr(SEDModel, "_build_chain_configs", build_chain)


def build_model(contributors=(), **kwargs):
    """``SEDModel.build(**kwargs)`` with ``contributors`` in the chain (see :func:`install`)."""
    from tengri import SEDModel

    _PENDING[:] = contributors
    try:
        return SEDModel.build(**kwargs)
    finally:
        _PENDING.clear()
