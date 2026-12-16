# SPDX-License-Identifier: BSD-3-Clause
"""Free-parameter declarations owned by the X-ray component.

Single source of truth for the ``xray_*`` priors.
``tengri.parameters._builders`` derives its legacy ``_XRAY_PARAMS``
bucket from this tuple, and :meth:`XRaySEDComponent.declared_parameters`
returns it directly. Drift between the two paths is structurally
impossible because they share the same in-memory list.
"""

from __future__ import annotations

from tengri.parameters.priors import Fixed, Uniform
from tengri.protocols.component import ParamDeclaration

PARAMS: tuple[ParamDeclaration, ...] = (
    ParamDeclaration(
        "xray_gamma_agn",
        Fixed(1.8),
        "AGN X-ray photon index Gamma (typical 1.4-2.4)",
        lambda lo, hi: lo > 0,
        "must be > 0",
        # Following ``xray_log_nh`` below: free over the range this declaration
        # itself calls typical, not over the validator's ``> 0``, which admits
        # photon indices no corona produces.
        free_prior=Uniform(1.4, 2.4, "AGN X-ray photon index", default=1.8),
    ),
    ParamDeclaration(
        "xray_delta_alpha_ox",
        Fixed(0.0),
        "Offset [dex] applied to the L_2500-derived alpha_ox (Just+2007,"
        " CIGALE convention). 0 (default) = pure empirical alpha_ox(L_2500);"
        " negative hardens the X-ray corona, positive softens it. The soft form"
        " of CIGALE's max_dev_alpha_ox is the Gaussian prior"
        " xray={'type': 'yang20', 'delta_alpha_ox': Gaussian(0.0, max_dev)} (sigma = max_dev).",
        # AGNfitter-rX (Martinez-Ramirez et al. 2024) fits Δα_ox over ±0.4;
        # the intrinsic scatter of α_ox about the L_2500 relation is σ =
        # 0.146 dex (31 < log L < 32) and 0.131 dex (32 < log L < 33) (Just
        # et al. 2007, ApJ 665, 1004, Table 4 footnote, quoting Steffen et
        # al. 2006, AJ 131, 2826, Table 5), so Uniform(-0.4, 0.4) spans ≈3σ.
        free_prior=Uniform(
            -0.4, 0.4, "Offset applied to the L_2500-derived alpha_ox", default=0.0
        ),
    ),
    # Absolute alpha_ox (CIGALE's ``alpha_ox`` list, #2661). Read only when the
    # ``xray`` group names ``alpha_ox`` instead of ``delta_alpha_ox``; the grammar
    # then sets the yang20 corona to absolute mode and the corona forms the offset
    # per draw as ``alpha_ox - Just+2007(L_2500)``. Under the default (delta) mode
    # the value is inert, as ``xray_alpha_irx`` is under yang20: the Fixed default
    # sits inside the free range, and the wildcard scope never frees it there.
    ParamDeclaration(
        "xray_alpha_ox",
        Fixed(-1.5),
        "Absolute optical-to-X-ray slope alpha_ox [dimensionless] (CIGALE's alpha_ox "
        "list, default -1.9 to -1.1). Declared as an alternative to xray_delta_alpha_ox: "
        "name exactly one of them. Read only in absolute mode.",
        free_prior=Uniform(-2.0, -1.0, "Absolute optical-to-X-ray slope alpha_ox", default=-1.5),
    ),
    # Anisotropy coefficients of the yang20 corona (Yang+2022): Lx(i)/Lx(30 deg) =
    # (a1 cos i + a2 cos^2 i + 1 - a1 - a2) / (1 - 0.13397 a1 - 0.25 a2). The
    # defaults are Yang+2022's intermediate solution; (0, 0) is isotropic.
    ParamDeclaration(
        "xray_a1",
        Fixed(0.5),
        "Linear coefficient a1 of the yang20 corona anisotropy, Lx(i)/Lx(0) = a1 cos i + "
        "a2 cos^2 i + 1 - a1 - a2 (CIGALE angle_coef; Yang+2022 intermediate 0.5) "
        "[dimensionless]",
        free_prior=Uniform(0.0, 1.0, "Linear anisotropy coefficient a1", default=0.5),
    ),
    ParamDeclaration(
        "xray_a2",
        Fixed(0.0),
        "Quadratic coefficient a2 of the yang20 corona anisotropy (CIGALE angle_coef; "
        "Yang+2022 intermediate 0.0) [dimensionless]",
        free_prior=Uniform(-0.5, 0.5, "Quadratic anisotropy coefficient a2", default=0.0),
    ),
    # The two X-ray-binary photon indices deliberately get NO free_prior. They
    # are not per-galaxy quantities: Gamma = 2.0 (HMXB) and 1.56 (LMXB) are the
    # fixed spectral assumptions of the Fragos+2013 population scalings
    # these components implement, and each description states a single value
    # rather than a range because there is no per-object range to state. The
    # freedom a caller actually wants here -- how far this galaxy's XRB
    # luminosity departs from the scaling relation -- is already exposed, and
    # already free by default, as ``xray_det_hmxb`` / ``xray_det_lmxb`` below.
    # Freeing the index as well would let the fit trade normalization against
    # spectral slope with nothing to break the degeneracy.
    ParamDeclaration(
        "xray_gamma_hmxb",
        Fixed(2.0),
        "HMXB photon index (typical 2.0)",
        lambda lo, hi: lo > 0,
        "must be > 0",
    ),
    ParamDeclaration(
        "xray_gamma_lmxb",
        Fixed(1.56),
        "LMXB photon index (Yang et al. 2020 Sect. 2.2.2: 1.56)",
        lambda lo, hi: lo > 0,
        "must be > 0",
    ),
    ParamDeclaration(
        "xray_E_cut",
        Fixed(300.0),
        "Exponential cutoff energy [keV] for AGN X-ray spectrum (typical 100-500)",
        lambda lo, hi: lo > 0,
        "must be > 0",
        units="keV",
        # The typical interval this description states.
        free_prior=Uniform(100.0, 500.0, "AGN X-ray cutoff energy", units="keV", default=300.0),
    ),
    ParamDeclaration(
        "xray_log_nh",
        Fixed(20.0),
        "Line-of-sight equivalent hydrogen column density [log10(cm^-2)]. "
        "Typical range 20 (unobscured) to 24 (Compton-thick). Controls "
        "photoelectric absorption below ~2 keV (wabs cross-sections, Morrison & McCammon 1983 — "
        "not Wilms+2000 tbabs; the two differ by 10–30 % below ~1 keV).",
        lambda lo, hi: 0 <= lo <= 26,
        "must be in [0, 26]",
        # The [0, 26] bound is what the absorption model tolerates, not a
        # sensible prior: it would put most of the mass on columns no galaxy
        # has. Free over the range this declaration itself calls typical:
        # 20 (unobscured) to 24 (Compton-thick).
        free_prior=Uniform(
            20.0, 24.0, "Line-of-sight hydrogen column", units="log10(cm^-2)", default=20.0
        ),
        units="log10(cm^-2)",
    ),
    ParamDeclaration(
        "xray_alpha_irx",
        Fixed(0.3),
        "alpha_IRX = log10(nu*Lnu(12um) / Lx(2-10 keV)) for the lopez24 corona "
        "(Asmus+2015 / Lopez+2024). Higher -> fainter X-ray. Ignored by yang20. "
        "Typical range 0.0-0.6.",
        # The typical interval this description states. Note it is read only by
        # the lopez24 corona -- yang20 ignores it -- so freeing it under a
        # wildcard is only meaningful with that corona selected.
        free_prior=Uniform(0.0, 0.6, "IR-to-X-ray luminosity ratio", units="dex", default=0.3),
    ),
    # X-ray binary offsets (xray_aird component, #1307)
    ParamDeclaration(
        "xray_det_hmxb",
        Uniform(
            -2.0,
            2.0,
            default=0.0,
        ),
        "Deviation from expected HMXB log L_X (Yang+2020 [1]_). "
        "Positive = brighter X-ray. Allows intrinsic scatter or evolution "
        "around the Fragos+2013 L_X/SFR relation (Eq. 3).",
        units="dex",
    ),
    ParamDeclaration(
        "xray_det_lmxb",
        Uniform(
            -2.0,
            2.0,
            default=0.0,
        ),
        "Deviation from expected LMXB log L_X (Yang+2020 [1]_). "
        "Positive = brighter X-ray. Allows intrinsic scatter or evolution "
        "around the Fragos+2013 L_X/M* age relation (Eq. 4).",
        units="dex",
    ),
)

__all__ = ["PARAMS"]
