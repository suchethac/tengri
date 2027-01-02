# SPDX-License-Identifier: BSD-3-Clause
"""Regression test: HII-region-dust LyC energy credited to the dust IR budget (#2539).

The absolute HII-region dust-absorption share ``f_dust`` (CIGALE semantics:
fraction of Lyman-continuum photons absorbed by dust inside HII regions)
used to only rescale the nebular *emission* amplitude (via
``lyc_dust_escape_factor``, the ``k`` factor) -- the energy it diverts to
dust never entered the dust IR budget (``L_absorbed`` / ``log_L_absorbed``).
``NebularSEDComponent`` now publishes
``log_L_lyc_dust = log10(f_dust) + log_L_lyc`` and every dust attenuator
(``single_component``, ``two_component``, ``wg00``) adds it into
``log_L_absorbed``, matching CIGALE's own
``dust.luminosity = (lum_ly_young + lum_ly_old) * fdust``
(``pcigale/sed_modules/nebular.py:191-193``).

**#2436 reparametrization**: the absolute ``neb_fdust`` (an independent
``Uniform(0, 1)`` that let ``neb_fesc + neb_fdust`` exceed 1) is retired in
favor of ``neb_fdust_frac``, the fraction of the NON-escaping
budget (``1 - neb_fesc``) HII-region dust absorbs: ``f_dust =
neb_fdust_frac * (1 - neb_fesc)`` via ``lyc_shares``
(``components/nebular/_recombination_coeffs.py``). Tests below that vary
``neb_fesc`` and ``neb_fdust_frac`` simultaneously (the closure tests) derive
the absolute ``f_dust``/``f_gas`` shares through ``lyc_shares`` before
computing expected values; tests that trade one all the way to 0 against the
other (the fesc-for-fdust identity swap, see below) are unaffected, since
``neb_fdust_frac`` and the absolute share coincide whenever ``neb_fesc == 0``.

Design notes (read before editing this file)
----------------------------------------------
**Why the identity test compares (fesc=0.3, fdust=0.0) against
(fesc=0.0, fdust=0.3) instead of (fdust=0.3) against (fdust=0.0) directly**:
``lyc_dust_escape_factor``'s ``k(fesc, fdust)`` depends on ``fesc + fdust``
only, and it scales the nebular *emission* amplitude, which is itself an
input to the SAME dust attenuator's ``log_L_absorbed`` integral (the
attenuated nebular continuum is absorbed by the same screen). So varying
``fdust`` alone at fixed ``fesc = 0`` changes ``log_L_absorbed`` two ways at
once: (1) the new #2539 credit, and (2) the pre-existing, correct reduction
in nebular-continuum absorption from a smaller ``k``. Holding
``f_total = fesc + fdust`` fixed (by trading one for the other) holds ``k``,
hence the nebular-continuum contribution, EXACTLY fixed, isolating (1) alone.
Since ``lyc_in_energy_balance=False`` (default) masks the LyC region out of the
screen's own integral regardless of how much of it (fesc vs 0) remains in
``sed_intrinsic``, the *entire* measured difference is attributable to the
credit. This is a stronger, cleaner test of the identity the brief asked for
than comparing fdust values directly would have been.

**Population match (#2539 item 2)**: ``single_component``, ``wg00``, and
``two_component`` with ``lyc_reprocessed_by='all'`` credit the WHOLE stellar
population's LyC (matching the population the nebular fesc/fdust mask
actually ran over). ``two_component`` with ``lyc_reprocessed_by='young'`` (default)
only routes the YOUNG/birth-cloud population's LyC through the gas
(``two_component.py``'s ``lyc_factor = 1 - y_age*(1-lyc_t)``), so its credit
uses the SAME ``y_age``-weighted population, computed independently in this
file from ``lnu_age`` and the stellar component's published
``age_boundary_younger_fraction`` (the exact per-node mass fraction younger than
the birth-cloud lifetime).

**No double counting (#2539 item 2)**: ``NebularSEDComponent`` masks
``sed_intrinsic``'s LyC region to ``neb_fesc`` fraction UNCONDITIONALLY
(independent of ``neb_fdust_frac``); the credited absolute ``f_dust``
fraction, and the ``f_gas`` fraction that ionizes gas (``lyc_shares``,
#2436), never reach ``sed_intrinsic`` at all, so a dust screen (even with
``lyc_in_energy_balance=True``)
can only ever re-absorb the ``fesc`` remainder, never energy already credited
to HII-region dust. This is verified two ways here: directly (the LyC content
of ``sed_intrinsic`` equals ``fesc`` times the raw stellar LyC, to machine
precision) and via an invariant (the EXTRA energy ``lyc_in_energy_balance=True``
finds is independent of ``fdust`` at fixed ``fesc``, since it can only ever
draw on the ``fesc``-sized remainder).

**Exact per-photon budget (owner ruling, #2539)**: the LyC of the credited
population splits into three ADDITIVE, non-overlapping shares -- ``fesc``
escapes, ``fdust`` heats HII-region dust, ``1 - fesc - fdust`` ionizes gas --
not a sequential/product form (``lyc_dust_escape_factor`` combines them as
``f_total = f_esc + f_dust`` before anything else; CIGALE's own
``nebular.py`` masks the emergent SED by ``(1 - fesc)`` alone and separately
credits dust with ``fdust`` of the RAW luminosity: two independent parallel
shares, never a fesc-depleted remainder). See
``tengri.components.nebular._recombination_coeffs.lyc_dust_escape_factor``'s
docstring for the full derivation. tengri does not attempt to further
apportion the ``1 - fesc - fdust`` share between "observable nebular
emission" and case-B recombination-cascade losses in erg/s terms: ``k``
already governs the nebular amplitude and this file does not re-derive it.

Markers
-------
- ``@pytest.mark.regression_bug`` -- Bug regression test
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri import DEFAULT, FREE, Fixed, SEDModel, WavePrecomp
from tengri.components.lyc import LYMAN_LIMIT_AA, lyc_shares
from tengri.forward.energy_balance import log10_add_fdust_credit, log10_fdust_lyc_credit
from tengri.utils.physics_constants import C_AA

pytestmark = pytest.mark.regression_bug

# One Lyman edge (tengri.components.lyc): 911.76 A, not the retired bare
# 912.0 literal this constant used to hold.
LYC_CUTOFF_AA = LYMAN_LIMIT_AA


def _l_lyc(wave, lnu) -> float:
    """Independent step-model integral of the ionizing side, float64.

    ``L_LyC = |int_{lambda < edge} L_nu dnu|`` with the grid cell straddling
    the edge held at the step model's rectangle (the last-ionizing-node
    value times the ionizing portion of that cell's width) rather than
    ramped linearly to zero -- an ordinary ``np.where(wave < edge, lnu, 0)``
    trapezoid reproduces the #537/#2447 partial-bin bug this task removes.
    Written independently in numpy (not calling ``tengri.components.lyc``,
    the code under test) so this oracle and ``edge_trapezoid`` cannot share
    a bug; verified to agree with ``edge_trapezoid(..., side="ionizing")``
    to float64 round-off on a synthetic check during development.
    """
    wave64 = np.asarray(wave, dtype=np.float64)
    lnu64 = np.asarray(lnu, dtype=np.float64)
    nu64 = np.asarray(C_AA, dtype=np.float64) / wave64
    edge = LYC_CUTOFF_AA
    nu_edge = np.asarray(C_AA, dtype=np.float64) / edge

    w_lo, w_hi = wave64[:-1], wave64[1:]
    y_lo = lnu64[:-1]
    nu_lo, nu_hi = nu64[:-1], nu64[1:]
    fully_ionizing = w_hi < edge
    is_bracket = (w_lo < edge) & (w_hi >= edge)

    ordinary = np.where(
        fully_ionizing, 0.5 * (lnu64[:-1] + lnu64[1:]) * np.abs(nu_hi - nu_lo), 0.0
    )
    bracket = np.where(is_bracket, y_lo * np.abs(nu_edge - nu_lo), 0.0)
    return abs(float(np.sum(ordinary + bracket)))


def _credited_lnu(state, *, young_only: bool) -> np.ndarray:
    """The raw (pre-fesc) per-wavelength L_nu of the credited population."""
    lnu_age = np.asarray(state.derived["lnu_age"])
    if young_only:
        y_age = np.asarray(state.derived["age_boundary_younger_fraction"])[0]
        return np.sum(y_age[:, None] * lnu_age, axis=0)
    return np.sum(lnu_age, axis=0)


def _sfh() -> dict:
    return {
        "type": "delayed",
        "tau_gyr": Fixed(1.0),
        "age_gyr": Fixed(5.0),
        "log_total_mass": Fixed(10.0),
        "all_params": Fixed(DEFAULT),
    }


def _build(
    ssp,
    dust_type: str,
    *,
    fesc=0.0,
    fdust=0.0,
    free_fdust: bool = False,
    lyc_reprocessed_by: str = "young",
    lyc_in_energy_balance: bool = False,
    tau: float = 1.0,
    neb_type: str = "cue",
) -> SEDModel:
    neb: dict = {
        "type": neb_type,
        **({"ionizing_combine": "per_age"} if neb_type == "cue" else {}),
        "all_params": Fixed(DEFAULT),
    }
    if neb_type == "cue" and dust_type == "two_component" and lyc_reprocessed_by == "young":
        # Cue counts only the ages the 'young' split removes (<= t_birth_yr = 1e7): every
        # age with 'young' would double-count the old LyC and raises.
        neb["lyc_max_age_yr"] = 1.0e7
    if neb_type != "none":
        neb["neb_fesc"] = Fixed(fesc)
        neb["neb_fdust_frac"] = FREE if free_fdust else Fixed(fdust)
    dust: dict = {
        "type": dust_type,
        "all_params": Fixed(DEFAULT),
    }
    if dust_type == "two_component":
        dust.update(
            law_bc="calzetti",
            law_diff="calzetti",
            tau_bc=Fixed(tau),
            tau_diff=Fixed(tau),
            lyc_reprocessed_by=lyc_reprocessed_by,
        )
    elif dust_type == "single_component":
        dust.update(law="calzetti", tau_v=Fixed(tau))
    elif dust_type == "wg00":
        dust.update(dust_curve="mw", geometry="shell", structure="homogeneous", tau_v=Fixed(tau))
    else:
        raise ValueError(dust_type)
    if lyc_in_energy_balance:
        dust["lyc_in_energy_balance"] = True
    return SEDModel.build(
        ssp_data=ssp,
        met={"type": "delta", "logzsol": Fixed(0.0), "all_params": Fixed(DEFAULT)},
        sfh=_sfh(),
        neb=neb,
        dust_attenuation=dust,
        redshift=Fixed(0.0),
    )


# (dust_type, lyc_reprocessed_by, is young-credited population)
ATTENUATORS = [
    pytest.param("single_component", "young", False, id="single_component"),
    pytest.param("two_component", "young", True, id="two_component-lyc_reprocessed_by_young"),
    pytest.param("two_component", "all", False, id="two_component-lyc_reprocessed_by_all"),
    pytest.param("wg00", "young", False, id="wg00"),
]


def _build_nodust(
    ssp, *, fesc=0.0, fdust=0.0, neb_type: str = "cue", young_split_cut: bool = False
) -> SEDModel:
    """A twin model with dust attenuation disabled entirely.

    ``state.sed_intrinsic`` is never reassigned by a dust component (every
    attenuator does ``sed_intrinsic=attenuated``/``sed_total`` post-screen,
    #2539), so this twin's ``sed_intrinsic`` is the TRUE combined
    (stellar + nebular) pre-dust SED -- the nebular fesc/fdust masking runs
    upstream of, and independent of, any dust component.

    Deliberately NOT a ``tau=0`` dust twin: WG00's tabulated (Witt & Gordon
    2000) attenuation grid does not reach transmission 1.0 at ``tau_v=0``
    (measured floor ~0.37 at the shortest wavelengths in this grid, a
    genuine grid-boundary effect of the tabulated model, not a #2539 defect),
    so a ``tau=0`` wg00 build is not a screen-transparent proxy.
    """
    neb: dict = {
        "type": neb_type,
        **({"ionizing_combine": "per_age"} if neb_type == "cue" else {}),
        "all_params": Fixed(DEFAULT),
    }
    if neb_type == "cue" and young_split_cut:
        # The twin shares the dust model's Cue configuration: counting only the ages the
        # 'young' split removes (<= t_birth_yr = 1e7).
        neb["lyc_max_age_yr"] = 1.0e7
    if neb_type != "none":
        neb["neb_fesc"] = Fixed(fesc)
        neb["neb_fdust_frac"] = Fixed(fdust)
    return SEDModel.build(
        ssp_data=ssp,
        met={"type": "delta", "logzsol": Fixed(0.0), "all_params": Fixed(DEFAULT)},
        sfh=_sfh(),
        neb=neb,
        dust_attenuation={"type": "none"},
        redshift=Fixed(0.0),
    )


def _pre_screen_state(ssp, dust_type: str, *, fesc: float, fdust: float, lyc_reprocessed_by: str):
    """The pre-screen (screen-transparent) state, from whichever twin
    reconstructs it exactly for this attenuator.

    ``two_component`` with ``lyc_reprocessed_by='young'`` reprocesses only the
    YOUNG/birth-cloud population's LyC (#2539 item 3); that per-age
    young/old split is reconstructed inside ``DustSEDComponent.apply()``
    itself (the ``lyc_factor`` weighting), so recovering it needs a REAL
    ``tau=0`` two_component build (its calzetti screen gives
    transmission exactly 1.0 at ``tau=0``, verified against
    ``dust_diff_transmission``) -- a no-dust twin would instead read back
    the nebular component's own UNIFORM (all-ages) fesc mask, which is a
    different, coarser quantity. wg00 has no such per-age reconstruction
    (single population, no birth-cloud split), so its screen-transparent
    proxy is the no-dust twin (see ``_build_nodust``), sidestepping the
    WG00 grid's non-unity floor at ``tau_v=0``.
    """
    if dust_type == "wg00":
        m0 = _build_nodust(ssp, fesc=fesc, fdust=fdust)
    else:
        m0 = _build(
            ssp, dust_type, fesc=fesc, fdust=fdust, lyc_reprocessed_by=lyc_reprocessed_by, tau=0.0
        )
    s0 = m0.predict_state({})
    return s0, np.asarray(s0.wave)


class TestFdustCreditIdentity:
    """The core identity for every attenuator: reassigning 0.3 of the LyC
    budget from escape to HII-region dust changes ``log_L_absorbed`` by
    EXACTLY ``0.3 * L_LyC`` of the credited population. See the module
    docstring for why the comparison is fesc-for-fdust rather than
    fdust-vs-zero directly.
    """

    @pytest.mark.parametrize("dust_type,lyc_reprocessed_by,young_only", ATTENUATORS)
    def test_identity(self, synthetic_ssp_wide, dust_type, lyc_reprocessed_by, young_only):
        m_escape = _build(
            synthetic_ssp_wide,
            dust_type,
            fesc=0.3,
            fdust=0.0,
            lyc_reprocessed_by=lyc_reprocessed_by,
        )
        m_dust = _build(
            synthetic_ssp_wide,
            dust_type,
            fesc=0.0,
            fdust=0.3,
            lyc_reprocessed_by=lyc_reprocessed_by,
        )
        s_escape = m_escape.predict_state({})
        s_dust = m_dust.predict_state({})
        L_escape = float(10.0 ** np.asarray(s_escape.derived["log_L_absorbed"]))
        L_dust = float(10.0 ** np.asarray(s_dust.derived["log_L_absorbed"]))
        assert np.isfinite(L_escape) and np.isfinite(L_dust)

        lnu_credited = _credited_lnu(s_escape, young_only=young_only)
        expected = 0.3 * _l_lyc(np.asarray(s_escape.wave), lnu_credited)
        assert expected > 0.0, "setup: credited population has zero LyC luminosity"
        np.testing.assert_allclose(L_dust - L_escape, expected, rtol=1e-6)

    @pytest.mark.parametrize("dust_type,lyc_reprocessed_by,young_only", ATTENUATORS)
    def test_sed_intrinsic_lyc_region_no_double_count(
        self, synthetic_ssp_wide, dust_type, lyc_reprocessed_by, young_only
    ):
        """The LyC that gas/HII-dust consumed is actually removed from the
        SED a screen would see (#2539 item 2): the final (tau=0, so
        attenuation-transparent) ``sed_intrinsic`` -- what every attenuator
        threads on to downstream components -- has EXACTLY ``fesc`` of the
        credited population's raw LyC below 912 A -- never the fdust or
        gas-ionizing shares -- so there is nothing left for
        ``lyc_in_energy_balance=True`` to double-count against the #2539 credit.

        single_component/wg00 (and two_component with lyc_reprocessed_by='all')
        mask the WHOLE population uniformly by fesc. two_component with
        lyc_reprocessed_by='young' (default) only masks the YOUNG/birth-cloud
        population -- the per-age lyc_factor leaves old-star LyC completely
        unmasked (point 3: "populations not reprocessed... their LyC meets
        the screen as usual") -- so the expected observed LyC there is
        ``fesc * L_lyc(young) + 1.0 * L_lyc(old)``, not ``fesc *
        L_lyc(total)``.
        """
        s, wave = _pre_screen_state(
            synthetic_ssp_wide,
            dust_type,
            fesc=0.3,
            fdust=0.3,
            lyc_reprocessed_by=lyc_reprocessed_by,
        )
        lnu_total = np.sum(np.asarray(s.derived["lnu_age"]), axis=0)
        raw_lyc_total = _l_lyc(wave, lnu_total)
        observed_lyc = _l_lyc(wave, np.asarray(s.sed_intrinsic))

        if dust_type == "two_component" and lyc_reprocessed_by == "young":
            lnu_young = _credited_lnu(s, young_only=True)
            raw_lyc_young = _l_lyc(wave, lnu_young)
            raw_lyc_old = raw_lyc_total - raw_lyc_young
            expected = 0.3 * raw_lyc_young + 1.0 * raw_lyc_old
        else:
            expected = 0.3 * raw_lyc_total
        np.testing.assert_allclose(observed_lyc, expected, rtol=1e-6)

    @pytest.mark.parametrize("dust_type", ["single_component", "two_component", "wg00"])
    def test_screen_absorbed_lyc_independent_of_fdust(self, synthetic_ssp_wide, dust_type):
        """No double counting (#2539 item 2), the invariant form: the EXTRA
        energy ``lyc_in_energy_balance=True`` finds over the default (the screen's
        own absorption of whatever LyC still remains in ``sed_intrinsic``)
        must depend on ``fesc`` alone -- it can only draw on the ``fesc``
        remainder, which does not depend on ``fdust`` -- never on ``fdust``,
        or the HII-region credit and the screen's own absorption would be
        drawing on the same photons twice.
        """
        screen_absorbed = []
        for fdust in (0.0, 0.15, 0.3):
            m_default = _build(synthetic_ssp_wide, dust_type, fesc=0.4, fdust=fdust)
            m_full = _build(
                synthetic_ssp_wide, dust_type, fesc=0.4, fdust=fdust, lyc_in_energy_balance=True
            )
            L_default = float(
                10.0 ** np.asarray(m_default.predict_state({}).derived["log_L_absorbed"])
            )
            L_full = float(10.0 ** np.asarray(m_full.predict_state({}).derived["log_L_absorbed"]))
            assert L_full > L_default, "setup: lyc_in_energy_balance should add energy"
            screen_absorbed.append(L_full - L_default)
        np.testing.assert_allclose(screen_absorbed, screen_absorbed[0], rtol=1e-6)


class TestLycConservationClosure:
    """LyC conservation closure for a mixed-age SFH (governing requirement
    #2): the raw ionizing budget of every star (young and old) splits,
    without loss or double counting, into exactly four dispositions --

    - **escaped** (reaches the observer): ``fesc`` of the credited
      population's raw LyC, plus the WHOLE raw LyC of any population the
      nebular step does not reprocess (#2539 item 3), minus whatever the
      dust screen itself further removes;
    - **screen-absorbed**: the above screen removal, credited to
      ``log_L_absorbed`` only when ``lyc_in_energy_balance=True``;
    - **gas-ionizing**: the credited population's ``f_gas`` share
      (``lyc_shares(neb_fesc, neb_fdust_frac)[2]``, #2436), which
      photoionizes hydrogen (by construction of the fesc/fdust/k-factor
      split -- not independently re-measurable in erg/s post-recombination,
      see the module docstring);
    - **HII-dust credit**: the credited population's absolute ``f_dust``
      share (``lyc_shares(...)[1]``), which heats dust and enters
      ``log_L_absorbed`` (#2539 item 1).

    Three of the four terms are measured from ACTUAL model outputs (an
    ``log_L_absorbed`` difference for the credit and for the screen
    contribution, a direct SED integral for the escaping fraction); only
    the gas-ionizing share is asserted by construction. ``_sfh()``'s
    delayed law (tau=1 Gyr, age=5 Gyr) spans stellar ages from ~0 to 5 Gyr,
    giving every attenuator (including two_component's young/old split) a
    genuinely mixed-age population to close the budget over.
    """

    @pytest.mark.parametrize("dust_type,lyc_reprocessed_by,young_only", ATTENUATORS)
    def test_closure(self, synthetic_ssp_wide, dust_type, lyc_reprocessed_by, young_only):
        # #2436: neb_fdust_frac is the fraction of the NON-escaping budget, so
        # the absolute f_dust/f_gas shares this closure needs are derived
        # through lyc_shares, not read off (1 - fesc - fdust_frac) directly
        # (which is only correct when fesc == 0 or fdust_frac == 0).
        fesc, fdust_frac = 0.3, 0.3
        f_esc, f_dust, f_gas = (float(x) for x in lyc_shares(fesc, fdust_frac))
        assert np.isclose(f_esc + f_dust + f_gas, 1.0)

        # Pre-screen twin: see _pre_screen_state for why the twin type is
        # dust_type-aware (tau=0 real dust for single/two_component,
        # no-dust for wg00).
        s0, wave = _pre_screen_state(
            synthetic_ssp_wide,
            dust_type,
            fesc=fesc,
            fdust=fdust_frac,
            lyc_reprocessed_by=lyc_reprocessed_by,
        )

        lnu_total = np.sum(np.asarray(s0.derived["lnu_age"]), axis=0)
        lnu_credited = _credited_lnu(s0, young_only=young_only)
        lnu_uncredited = lnu_total - lnu_credited
        L_lyc_total = _l_lyc(wave, lnu_total)
        L_lyc_credited = _l_lyc(wave, lnu_credited)
        L_lyc_uncredited = _l_lyc(wave, lnu_uncredited)
        assert L_lyc_credited > 0.0, "setup: credited population has zero LyC"

        # -- escaped (pre-screen): formula vs. the actual sed_intrinsic --
        # Unaffected by #2436: NebularSEDComponent's sed_intrinsic masking
        # uses neb_fesc alone (lyc_shares' f_esc == neb_fesc exactly).
        escaped_measured = _l_lyc(wave, np.asarray(s0.sed_intrinsic))
        escaped_expected = f_esc * L_lyc_credited + L_lyc_uncredited
        np.testing.assert_allclose(escaped_measured, escaped_expected, rtol=1e-6)

        # -- gas-ionizing: by construction (see class docstring) --
        gas_ionizing = f_gas * L_lyc_credited

        # -- HII-dust credit: an ACTUAL log_L_absorbed difference, isolated
        # by trading escape for HII-region dust at fixed TOTAL (f_esc +
        # f_dust) -- holds k, hence the nebular-continuum absorption term,
        # exactly fixed; see module docstring. m_escape_only's neb_fesc is
        # the ABSOLUTE (f_esc + f_dust), not (fesc + fdust_frac).
        m_default = _build(
            synthetic_ssp_wide,
            dust_type,
            fesc=fesc,
            fdust=fdust_frac,
            lyc_reprocessed_by=lyc_reprocessed_by,
        )
        m_escape_only = _build(
            synthetic_ssp_wide,
            dust_type,
            fesc=f_esc + f_dust,
            fdust=0.0,
            lyc_reprocessed_by=lyc_reprocessed_by,
        )
        s_default = m_default.predict_state({})
        L_absorbed_default = float(10.0 ** np.asarray(s_default.derived["log_L_absorbed"]))
        L_absorbed_escape_only = float(
            10.0 ** np.asarray(m_escape_only.predict_state({}).derived["log_L_absorbed"])
        )
        hii_dust_credit = L_absorbed_default - L_absorbed_escape_only
        np.testing.assert_allclose(hii_dust_credit, f_dust * L_lyc_credited, rtol=1e-6)

        # -- screen-absorbed: an ACTUAL log_L_absorbed difference across the
        # lyc_in_energy_balance toggle, cross-checked against a direct SED integral
        # of the pre-screen vs. post-screen LyC content. ``post_screen_measured``
        # reads ``s_default.sed_intrinsic`` (every attenuator reassigns it to
        # its own combined post-screen SED, #2539), not the ``sed_dust_attenuated``
        # derived key -- that key is documented STELLAR-ONLY for two_component,
        # and this leg needs the full stellar+nebular+shock+agn combination
        # ``log_L_absorbed`` itself integrates.
        m_full = _build(
            synthetic_ssp_wide,
            dust_type,
            fesc=fesc,
            fdust=fdust_frac,
            lyc_reprocessed_by=lyc_reprocessed_by,
            lyc_in_energy_balance=True,
        )
        L_absorbed_full = float(
            10.0 ** np.asarray(m_full.predict_state({}).derived["log_L_absorbed"])
        )
        screen_absorbed_measured = L_absorbed_full - L_absorbed_default

        post_screen_measured = _l_lyc(wave, np.asarray(s_default.sed_intrinsic))
        # Derived purely from independent SED integrals already verified above
        # (escaped_measured against escaped_expected; post_screen_measured is
        # the model's own combined post-screen SED): this is the quantity that
        # closes the four-way budget by construction, so it is what the
        # closure sum below uses.
        screen_absorbed_derived = escaped_measured - post_screen_measured

        # Two_component's ``lyc_in_energy_balance=True`` integral used to read a
        # UNIFORM (all-ages) fesc-masked bookkeeping value
        # (``sed_intrinsic_stellar``) for the newly-unmasked LyC region
        # instead of the per-age young/old-split value ``sed_attenuated``
        # itself uses -- a sibling defect in the same LyC energy budget,
        # fixed alongside #2539 (``sed_intrinsic_stellar_eb`` in
        # ``two_component.py``, honoring the SAME ``lyc_factor`` split for
        # both the exact and LUT paths). The model's own measured toggle
        # diff and the independent SED-integral derivation now agree exactly
        # for every attenuator x lyc_reprocessed_by combination.
        np.testing.assert_allclose(screen_absorbed_measured, screen_absorbed_derived, rtol=1e-6)

        # -- closure: nothing counted twice, nothing lost --
        np.testing.assert_allclose(
            post_screen_measured + screen_absorbed_derived + gas_ionizing + hii_dust_credit,
            L_lyc_total,
            rtol=1e-6,
        )


class TestWG00LycInEnergyBalance:
    """wg00 + lyc_in_energy_balance (#2539 item 1): the grammar accepted the key for
    dust_type='wg00' but a bug in ``groups.py``'s wg00 branch (an early
    ``return`` before the generic lyc_in_energy_balance translation) meant it was
    silently never read; ``component_factory.py`` also never forwarded it.
    Both are fixed; wg00's absorbed-energy integral uses the SAME
    ``bolometric_absorbed_log10`` call with the SAME Lyman-edge switch as
    single_component, verified here by an independent manual integral
    (not by comparing to single_component's numerically different curve).
    """

    def test_toggle_reaches_forward_pass_and_matches_manual_integral(self, synthetic_ssp_wide):
        m_default = _build(synthetic_ssp_wide, "wg00", fesc=0.2, fdust=0.0)
        m_full = _build(
            synthetic_ssp_wide, "wg00", fesc=0.2, fdust=0.0, lyc_in_energy_balance=True
        )
        assert (
            m_default.spec.to_groups()["dust_attenuation"].get("lyc_in_energy_balance") is not True
        )
        assert m_full.spec.to_groups()["dust_attenuation"]["lyc_in_energy_balance"] is True

        s_default = m_default.predict_state({})
        s_full = m_full.predict_state({})
        L_default = float(10.0 ** np.asarray(s_default.derived["log_L_absorbed"]))
        L_full = float(10.0 ** np.asarray(s_full.derived["log_L_absorbed"]))
        assert L_full > L_default, "lyc_in_energy_balance is a no-op for wg00"

        # Independent manual integral of the extra (now-unmasked) LyC energy
        # the SAME screen absorbs: the TRUE pre-screen SED (a no-dust twin,
        # since wg00's tabulated grid does not reach transmission 1.0 at
        # tau_v=0 -- see ``_build_nodust``) minus ``s_full``'s own combined
        # post-screen SED (``s_full.sed_intrinsic``, reassigned by wg00's
        # apply() -- NOT the ``sed_dust_attenuated`` derived key, which is
        # bit-identical to ``sed_intrinsic`` here and so cannot independently
        # verify anything).
        m_nodust = _build_nodust(synthetic_ssp_wide, fesc=0.2, fdust=0.0)
        sed_intrinsic = np.asarray(m_nodust.predict_state({}).sed_intrinsic)
        wave = np.asarray(s_full.wave)
        sed_attenuated = np.asarray(s_full.sed_intrinsic)
        absorbed = sed_intrinsic.astype(np.float64) - sed_attenuated.astype(np.float64)
        # side="all" (lyc_in_energy_balance=True) minus side="nonionizing" (default)
        # is exactly side="ionizing" of the SAME integrand -- reuse the same
        # independent step-model oracle as the LyC credit (_l_lyc) rather
        # than a second, plain-masked-trapezoid formula for what is the same
        # quantity.
        extra_lyc_absorbed = _l_lyc(wave, absorbed)
        assert extra_lyc_absorbed > 0.0, (
            "setup: lyc_in_energy_balance should unmask nonzero LyC energy"
        )
        np.testing.assert_allclose(L_full - L_default, extra_lyc_absorbed, rtol=1e-6)


class TestDefaultsBitIdentical:
    """neb_fdust_frac unset (Fixed(0.0), the declared default) must leave
    log_L_absorbed identical to a model with the #2539 credit path disabled,
    and every output finite. The cheapest faithful means of comparing against
    origin/main behavior without checking out a second copy of the repo:
    log_L_lyc_dust must be EXACTLY -inf (log10_fdust_lyc_credit's value
    branch, not merely small), and log10_add(x, -inf) == x exactly by
    log10_add's own -inf sentinel contract (tengri.utils.scale.log10_add) --
    so the addition this fix adds to every attenuator is verified to be a
    true no-op at the default, not just numerically negligible.
    """

    @pytest.mark.parametrize("dust_type,lyc_reprocessed_by,young_only", ATTENUATORS)
    def test_defaults_are_noop_and_finite(
        self, synthetic_ssp_wide, dust_type, lyc_reprocessed_by, young_only
    ):
        m = _build(synthetic_ssp_wide, dust_type, lyc_reprocessed_by=lyc_reprocessed_by)
        s = m.predict_state({})
        log_lyc_dust = s.derived.get("log_L_lyc_dust")
        if log_lyc_dust is not None:
            assert float(np.asarray(log_lyc_dust)) == float("-inf")
        log_l_absorbed = np.asarray(s.derived["log_L_absorbed"])
        assert np.all(np.isfinite(np.asarray(s.sed_intrinsic)))
        assert np.isfinite(float(log_l_absorbed))

        # Independent recomputation with NO #2539 involvement at all: the
        # exact pre-#2539 formula (LyC-masked absorbed_integrand over a
        # no-dust twin's TRUE pre-screen sed_intrinsic vs this model's own
        # combined post-screen SED, ``s.sed_intrinsic`` -- every attenuator
        # reassigns it to its own post-screen SED, #2539 -- not the
        # ``sed_dust_attenuated`` derived key, which is documented
        # STELLAR-ONLY for two_component and so is not the quantity
        # ``log_L_absorbed`` itself integrates).
        from tengri.forward.energy_balance import bolometric_absorbed_log10

        m_nodust = _build_nodust(
            synthetic_ssp_wide,
            young_split_cut=dust_type == "two_component" and lyc_reprocessed_by == "young",
        )
        sed_intrinsic = np.asarray(m_nodust.predict_state({}).sed_intrinsic)
        sed_attenuated = np.asarray(s.sed_intrinsic)
        wave = np.asarray(s.wave)
        nu = np.asarray(C_AA) / wave
        expected_log_l, _ = bolometric_absorbed_log10(
            jnp.asarray(sed_intrinsic),
            jnp.asarray(sed_attenuated),
            jnp.asarray(nu),
            wave=jnp.asarray(wave),
        )
        np.testing.assert_allclose(float(log_l_absorbed), float(expected_log_l), rtol=1e-6)


def _fd_grad(f, x: float, h: float = 1e-6) -> float:
    """Central finite difference, second-order one-sided when ``x - h`` would go negative.

    ``f_dust``/``neb_fdust_frac`` is bounded at 0, so the finite-difference
    estimate near that boundary (fdust=0, 1e-8) must not sample a negative
    value. There the three-point forward stencil
    ``(-3 f(x) + 4 f(x + h) - f(x + 2h)) / (2 h)`` has an O(h^2) truncation error
    like the central difference; the two-point forward difference it replaces has
    O(h), which is ``h * ln(10) * g / 2`` relative for ``f = log10(A + x L)`` with
    slope ``g`` and so exceeded the test's ``rtol=1e-4`` once ``g > 0.217``.
    """
    if x - h < 0.0:
        return (-3.0 * f(x) + 4.0 * f(x + h) - f(x + 2.0 * h)) / (2.0 * h)
    return (f(x + h) - f(x - h)) / (2.0 * h)


class TestGradientSafety:
    """Item 3: ``log10_add_fdust_credit`` (the fused combine that replaced the
    double-where ``log10_fdust_lyc_credit`` + ``log10_add`` pairing) is exact
    at f_dust == 0 AND has a FINITE, NONZERO gradient everywhere --
    including at fdust == 0, where L_absorbed's TRUE derivative w.r.t. fdust
    is L_LyC (a finite nonzero constant: L_absorbed is exactly LINEAR in
    fdust). ``log10_fdust_lyc_credit`` alone still (correctly, for that
    isolated quantity) clamps its own gradient to zero at fdust == 0 -- see
    its docstring and ``log10_add_fdust_credit``'s -- so gradient assertions
    here target the COMBINED quantity, matching how every dust attenuator
    actually uses it.
    """

    @pytest.mark.parametrize("fdust", [0.0, 1e-8, 0.3])
    def test_log10_add_fdust_credit_gradient_matches_finite_difference(self, fdust):
        log_l_absorbed = jnp.asarray(44.0)  # representative dex value
        log_l_lyc = jnp.asarray(45.0)  # independent of fdust

        def value(f):
            return log10_add_fdust_credit(log_l_absorbed, log_l_lyc, jnp.asarray(f))

        g = float(jax.grad(lambda f: value(f))(jnp.asarray(fdust)))
        assert np.isfinite(g), f"grad at fdust={fdust} is not finite: {g}"
        assert g != 0.0, (
            f"grad at fdust={fdust} collapsed to zero -- L_absorbed is linear "
            "in fdust, so its gradient must be a nonzero constant everywhere"
        )
        fd = _fd_grad(lambda x: float(value(x)), fdust)
        np.testing.assert_allclose(g, fd, rtol=1e-4)

    def test_log10_add_fdust_credit_value_bit_identical_at_zero(self):
        log_l_absorbed = jnp.asarray(44.0)
        log_l_lyc = jnp.asarray(45.0)
        value = log10_add_fdust_credit(log_l_absorbed, log_l_lyc, jnp.asarray(0.0))
        assert float(value) == float(log_l_absorbed)

    def test_log10_fdust_lyc_credit_value_bit_identical_at_zero(self):
        log_l_lyc = jnp.asarray(45.0)
        value = log10_fdust_lyc_credit(log_l_lyc, jnp.asarray(0.0))
        assert float(value) == float("-inf")

    def test_end_to_end_gradient_finite_through_single_component(self, synthetic_ssp_wide):
        """Finite, NONZERO gradient through the full forward pass, matching a
        finite-difference estimate -- not just the helper (item 3).

        neb_fesc is held FIXED at 0.1 here, so the absolute f_dust =
        neb_fdust_frac * 0.9 (lyc_shares, #2436) is itself linear in
        neb_fdust_frac -- the gradient-wrt-frac property below follows
        directly from log10_add_fdust_credit's gradient-wrt-f_dust property.
        """
        m = _build(synthetic_ssp_wide, "single_component", fesc=0.1, free_fdust=True)
        base_params = dict(m.spec.sample(jax.random.PRNGKey(0)))

        def loss(fdust):
            p = dict(base_params)
            p["neb_fdust_frac"] = fdust
            state = m.predict_state(p)
            return jnp.asarray(state.derived["log_L_absorbed"])

        for fdust in (0.0, 1e-8, 0.3):
            g = float(jax.grad(loss)(jnp.asarray(fdust)))
            assert np.isfinite(g), f"end-to-end grad at fdust={fdust} is not finite: {g}"
            assert g != 0.0, (
                f"end-to-end grad at fdust={fdust} collapsed to zero -- "
                "L_absorbed is linear in fdust"
            )
            fd = _fd_grad(lambda x: float(loss(x)), fdust, h=1e-4)
            np.testing.assert_allclose(g, fd, rtol=1e-4)


def _build_two_component_lut(
    ssp,
    approx,
    *,
    fesc=0.0,
    fdust=0.0,
    lyc_reprocessed_by="young",
    lyc_in_energy_balance=False,
    tau=0.5,
    neb_type="cue",
) -> SEDModel:
    """Like module-level ``_build``, but carries a ``dust_emission`` block (so
    ``needs_l_ir`` engages the WavePrecomp energy-balance LUT at all, #2539
    item 1) and an explicit ``approx``.
    """
    neb: dict = {
        "type": neb_type,
        **({"ionizing_combine": "per_age"} if neb_type == "cue" else {}),
        "all_params": Fixed(DEFAULT),
    }
    if neb_type == "cue" and lyc_reprocessed_by == "young":
        # Cue counts only the ages the 'young' split removes (<= t_birth_yr = 1e7).
        neb["lyc_max_age_yr"] = 1.0e7
    if neb_type != "none":
        neb["neb_fesc"] = Fixed(fesc)
        neb["neb_fdust_frac"] = Fixed(fdust)
    return SEDModel.build(
        ssp_data=ssp,
        met={"type": "delta", "logzsol": Fixed(0.0), "all_params": Fixed(DEFAULT)},
        sfh=_sfh(),
        neb=neb,
        dust_attenuation={
            "type": "two_component",
            "law_bc": "calzetti",
            "law_diff": "calzetti",
            "tau_bc": Fixed(tau),
            "tau_diff": Fixed(tau),
            "lyc_reprocessed_by": lyc_reprocessed_by,
            "lyc_in_energy_balance": lyc_in_energy_balance,
            "all_params": Fixed(DEFAULT),
        },
        dust_emission={"type": "modified_blackbody", "all_params": Fixed(DEFAULT)},
        redshift=Fixed(0.0),
        approx=approx,
    )


class TestLutFescExact:
    """#2539 item 1: the WavePrecomp energy-balance LUT is now EXACT in a
    live nebular ``neb_fesc`` (affine combine A(fesc) = A_0 + fesc*A_1)
    instead of declining to the exact path whenever ``lyc_in_energy_balance=True``
    meets a live photoionized nebular component. Also item 4: the fdust
    identity, the LyC closure, and the fdust sign relation must hold on the
    LUT path exactly as they do on the exact path.
    """

    @pytest.mark.parametrize("lyc_in_energy_balance", [False, True])
    @pytest.mark.parametrize("lyc_reprocessed_by", ["young", "all"])
    @pytest.mark.parametrize("fesc", [0.1, 0.3, 0.9])
    def test_lut_matches_exact_l_absorbed(
        self, synthetic_ssp_wide, lyc_in_energy_balance, lyc_reprocessed_by, fesc
    ):
        """LUT vs exact parity for the full L_absorbed (integration check),
        across every combination of lyc_in_energy_balance and lyc_reprocessed_by, at
        three fesc values.

        ``tau_bc``/``tau_diff`` are ``Fixed`` (a single LUT node), so this is
        not exercising the bilinear tau interpolation at all. ``rtol=0.02``
        is the LUT's own documented approximation budget
        (``tests/contract/test_energy_balance_lut.py::
        test_eb_lut_engages_and_matches_exact``).

        This end-to-end L_absorbed is NOT, on its own, a sensitive probe of
        the stellar fesc-affine combine specifically: the credited LyC-only
        term is a ~0.1% correction against the dominant non-LyC absorption
        (measured on this fixture), and the nebular-continuum term (a
        SEPARATE combine, unaffected by item 1) carries its own, much
        larger, correctly-computed fesc dependence via
        ``lyc_dust_escape_factor``'s k-factor -- so a bug confined to the
        stellar B_fesc/G_fesc combine can hide under a 2% end-to-end budget.
        ``test_lut_stellar_term_matches_exact_affine_combine`` below isolates
        the stellar term directly, with no such dilution.
        """
        m_lut = _build_two_component_lut(
            synthetic_ssp_wide,
            WavePrecomp(),
            fesc=fesc,
            lyc_reprocessed_by=lyc_reprocessed_by,
            lyc_in_energy_balance=lyc_in_energy_balance,
        )
        m_exact = _build_two_component_lut(
            synthetic_ssp_wide,
            None,
            fesc=fesc,
            lyc_reprocessed_by=lyc_reprocessed_by,
            lyc_in_energy_balance=lyc_in_energy_balance,
        )
        assert getattr(m_lut, "_energy_balance_lut_cache", None) is not None
        lut = m_lut._energy_balance_lut_cache
        if lyc_in_energy_balance:
            # The fesc-exact family only needs to exist when it can matter.
            assert lut.B_fesc is not None and lut.G_fesc is not None
        L_lut = float(10.0 ** np.asarray(m_lut.predict_state({}).derived["log_L_absorbed"]))
        L_exact = float(10.0 ** np.asarray(m_exact.predict_state({}).derived["log_L_absorbed"]))
        assert np.isfinite(L_lut) and np.isfinite(L_exact)
        np.testing.assert_allclose(L_lut, L_exact, rtol=0.02)

    @pytest.mark.parametrize("lyc_reprocessed_by", ["young", "all"])
    @pytest.mark.parametrize("fesc", [0.1, 0.3, 0.9])
    def test_lut_stellar_term_matches_exact_affine_combine(
        self, synthetic_ssp_wide, lyc_reprocessed_by, fesc
    ):
        """Direct, undiluted check of ``lut_l_absorbed_stellar_log10``'s
        fesc-affine combine (#2539 item 1): the STELLAR-only contribution
        against an independent exact per-age integral, built by hand from
        the raw SSP cube with the SAME ``lyc_factor(age) = 1 -
        y_age*(1-fesc)`` weighting ``two_component.py``'s §2a applies (or,
        under ``lyc_reprocessed_by='all'``, the uniform ``fesc`` weight over every
        age). See ``test_lut_matches_exact_l_absorbed`` above for why the
        full end-to-end ``log_L_absorbed`` cannot be trusted to catch a bug
        confined to this term alone.
        """
        ssp = synthetic_ssp_wide
        ssp_ages_yr = (10.0 ** np.asarray(ssp.ssp_lg_age_gyr)) * 1e9
        tau_bc = tau_diff = 0.5
        # Per-node young mass fractions, deliberately fractional across the grid
        # (a smooth ramp through 10 Myr): the LUT mixes populations at runtime.
        y_age = jnp.clip(0.5 - (jnp.log10(jnp.asarray(ssp_ages_yr)) - 7.0) / 1.5, 0.0, 1.0)

        from tengri.components.dust.attenuation import two_component_dust
        from tengri.components.dust.energy_balance_precompute import (
            build_energy_balance_lut,
            lut_l_absorbed_stellar_log10,
        )

        lut = build_energy_balance_lut(
            jnp.asarray(ssp.ssp_flux),
            jnp.asarray(ssp.ssp_wave),
            law_bc="calzetti",
            law_diff="calzetti",
            f_obscuration=0.0,
            lyman_cutoff_aa=0.0,
            lyc_in_energy_balance=True,
            tau_bc_grid=jnp.asarray([tau_bc]),
            tau_diff_grid=jnp.asarray([tau_diff]),
            fesc_exact=True,
            lyc_reprocessed_by=lyc_reprocessed_by,
        )
        assert lut.B_fesc is not None and lut.G_fesc is not None

        n_met, n_age = ssp.ssp_flux.shape[:2]
        rng = np.random.default_rng(7)
        joint_weights = np.abs(rng.random((n_met, n_age)))
        joint_weights /= joint_weights.sum()
        log_mass_scale = 43.0  # representative dex offset

        # The two stellar populations' own transmissions (every node wholly young,
        # then wholly old), mixed by hand below with each node's young fraction.
        def _population(young: float):
            return two_component_dust(
                wavelength=jnp.asarray(ssp.ssp_wave),
                younger_fraction=jnp.full((n_age,), young),
                tau_v1=jnp.asarray(tau_bc),
                tau_v2=jnp.asarray(tau_diff),
                law_bc="calzetti",
                law_diff="calzetti",
                f_obscuration=jnp.asarray(0.0),
                bc_params={},
                diff_params={},
                lyman_cutoff_aa=0.0,
            )[0]  # (n_wave,)

        t_young, t_old = _population(1.0), _population(0.0)
        lnu_age = jnp.einsum("ma,maw->aw", jnp.asarray(joint_weights), jnp.asarray(ssp.ssp_flux))
        nu = C_AA / jnp.asarray(ssp.ssp_wave)

        lyc_t = jnp.where(jnp.asarray(ssp.ssp_wave) < LYC_CUTOFF_AA, fesc, 1.0)
        # The gas around the birth clouds reprocesses the young population's LyC
        # ('all': every population's); each node mixes its populations by y.
        gate_young = lyc_t
        gate_old = lyc_t if lyc_reprocessed_by == "all" else jnp.ones_like(lyc_t)
        y = y_age[:, None]
        intrinsic_factor = y * gate_young[None, :] + (1.0 - y) * gate_old[None, :]
        observed_factor = (
            y * (t_young * gate_young)[None, :] + (1.0 - y) * (t_old * gate_old)[None, :]
        )
        sed_intrinsic = jnp.sum(lnu_age * intrinsic_factor, axis=0)
        sed_attenuated = jnp.sum(lnu_age * observed_factor, axis=0)
        from tengri.forward.energy_balance import bolometric_absorbed_log10

        log_exact, _ = bolometric_absorbed_log10(
            sed_intrinsic,
            sed_attenuated,
            nu,
            wave=jnp.asarray(ssp.ssp_wave),
            lyman_cutoff_aa=None,
        )
        log_exact = float(log_exact) + log_mass_scale

        log_lut, sign_lut = lut_l_absorbed_stellar_log10(
            lut,
            jnp.asarray(joint_weights),
            jnp.asarray(log_mass_scale),
            jnp.asarray(tau_bc),
            jnp.asarray(tau_diff),
            fesc=jnp.asarray(fesc),
            younger_fraction=y_age,
        )
        assert np.isfinite(float(log_lut))
        # Sign convention (L2, one-Lyman-edge): B/G are now reduced through
        # edge_trapezoid, which is positively oriented (follows the sign of
        # the integrand itself), not the grid orientation of a descending
        # nu -- see the module docstring of ``tengri.forward.energy_balance``.
        # A normal positive absorbed integrand now gives +1.0, not -1.0.
        assert float(sign_lut) == 1.0, "positively-oriented sign must stay +1 (module docstring)"
        np.testing.assert_allclose(float(log_lut), log_exact, rtol=1e-5)

    def test_fdust_identity_holds_on_lut_path(self, synthetic_ssp_wide):
        """TestFdustCreditIdentity.test_identity's fesc-for-fdust identity,
        reproduced under approx=WavePrecomp() -- the fdust credit
        (log10_add_fdust_credit, item 2/3) is unconditional and applied
        AFTER the fast/slow branches converge to one log_l_absorbed, so it
        must give the identical answer either way, exactly as it does on the
        exact path.

        ``lyc_in_energy_balance=False`` (the default, left unset here) is
        deliberate, matching the module docstring's warning: with
        ``lyc_in_energy_balance=True`` the screen's OWN LyC absorption also differs
        between the two builds (``sed_intrinsic``'s LyC content depends on
        fesc), confounding this identity with a second effect. That
        lyc_in_energy_balance=True + live-fesc combination is exactly what
        ``test_lut_matches_exact_l_absorbed`` already covers (the fesc-exact
        LUT family, item 1); this test isolates the credit (item 2/3) alone,
        so the LUT's B_fesc family need not even engage here (it does not,
        at lyc_in_energy_balance=False) -- the credit itself is what is under test.
        ``lyc_reprocessed_by='all'`` gives a whole-population credit, so
        ``_credited_lnu`` needs no per-age reconstruction.
        """
        m_escape = _build_two_component_lut(
            synthetic_ssp_wide,
            WavePrecomp(),
            fesc=0.3,
            fdust=0.0,
            lyc_reprocessed_by="all",
        )
        m_dust = _build_two_component_lut(
            synthetic_ssp_wide,
            WavePrecomp(),
            fesc=0.0,
            fdust=0.3,
            lyc_reprocessed_by="all",
        )
        s_escape = m_escape.predict_state({})
        s_dust = m_dust.predict_state({})
        L_escape = float(10.0 ** np.asarray(s_escape.derived["log_L_absorbed"]))
        L_dust = float(10.0 ** np.asarray(s_dust.derived["log_L_absorbed"]))
        assert np.isfinite(L_escape) and np.isfinite(L_dust)

        lnu_credited = _credited_lnu(s_escape, young_only=False)
        expected = 0.3 * _l_lyc(np.asarray(s_escape.wave), lnu_credited)
        assert expected > 0.0, "setup: credited population has zero LyC luminosity"
        np.testing.assert_allclose(L_dust - L_escape, expected, rtol=1e-6)
        # Sign check (#2539 item 4): trading escape for HII-region dust
        # strictly increases L_absorbed, since expected > 0 above.
        assert L_dust > L_escape

    def test_lyc_closure_holds_on_lut_path(self, synthetic_ssp_wide):
        """TestLycConservationClosure.test_closure's four-way LyC budget,
        reproduced under approx=WavePrecomp() for the three legs that measure
        actual ``log_L_absorbed`` differences (the pre-screen twin needs a
        real tau=0 exact build regardless of approx, unrelated to LUT
        engagement -- see ``_pre_screen_state``).
        """
        # #2436: derive the absolute f_dust/f_gas shares through lyc_shares
        # (see TestLycConservationClosure.test_closure's comment).
        fesc, fdust_frac = 0.3, 0.3
        f_esc, f_dust, f_gas = (float(x) for x in lyc_shares(fesc, fdust_frac))
        dust_type, lyc_reprocessed_by, young_only = "two_component", "all", False

        s0, wave = _pre_screen_state(
            synthetic_ssp_wide,
            dust_type,
            fesc=fesc,
            fdust=fdust_frac,
            lyc_reprocessed_by=lyc_reprocessed_by,
        )
        lnu_total = np.sum(np.asarray(s0.derived["lnu_age"]), axis=0)
        lnu_credited = _credited_lnu(s0, young_only=young_only)
        lnu_uncredited = lnu_total - lnu_credited
        L_lyc_total = _l_lyc(wave, lnu_total)
        L_lyc_credited = _l_lyc(wave, lnu_credited)
        L_lyc_uncredited = _l_lyc(wave, lnu_uncredited)
        assert L_lyc_credited > 0.0, "setup: credited population has zero LyC"

        escaped_measured = _l_lyc(wave, np.asarray(s0.sed_intrinsic))
        escaped_expected = f_esc * L_lyc_credited + L_lyc_uncredited
        np.testing.assert_allclose(escaped_measured, escaped_expected, rtol=1e-6)

        gas_ionizing = f_gas * L_lyc_credited

        m_default = _build_two_component_lut(
            synthetic_ssp_wide,
            WavePrecomp(),
            fesc=fesc,
            fdust=fdust_frac,
            lyc_reprocessed_by=lyc_reprocessed_by,
        )
        m_escape_only = _build_two_component_lut(
            synthetic_ssp_wide,
            WavePrecomp(),
            fesc=f_esc + f_dust,
            fdust=0.0,
            lyc_reprocessed_by=lyc_reprocessed_by,
        )
        s_default = m_default.predict_state({})
        L_absorbed_default = float(10.0 ** np.asarray(s_default.derived["log_L_absorbed"]))
        L_absorbed_escape_only = float(
            10.0 ** np.asarray(m_escape_only.predict_state({}).derived["log_L_absorbed"])
        )
        hii_dust_credit = L_absorbed_default - L_absorbed_escape_only
        np.testing.assert_allclose(hii_dust_credit, f_dust * L_lyc_credited, rtol=1e-6)

        m_full = _build_two_component_lut(
            synthetic_ssp_wide,
            WavePrecomp(),
            fesc=fesc,
            fdust=fdust_frac,
            lyc_reprocessed_by=lyc_reprocessed_by,
            lyc_in_energy_balance=True,
        )
        L_absorbed_full = float(
            10.0 ** np.asarray(m_full.predict_state({}).derived["log_L_absorbed"])
        )
        screen_absorbed_measured = L_absorbed_full - L_absorbed_default

        # ``s_default`` comes from a dust_emission-carrying build (needed to
        # engage the LUT at all, #2539 item 1), whose wave grid has far-IR
        # points APPENDED past the pre-screen twin's (dust-emission-free)
        # grid (tengri always extends the wavelength axis by appending, never
        # rewriting existing nodes), so use ITS OWN wave here rather than the
        # pre-screen twin's ``wave``: the LyC-region nodes ``_l_lyc`` actually
        # integrates over are identical either way, only the irrelevant
        # far-IR tail differs in length.
        post_screen_measured = _l_lyc(
            np.asarray(s_default.wave), np.asarray(s_default.sed_intrinsic)
        )
        screen_absorbed_derived = escaped_measured - post_screen_measured
        np.testing.assert_allclose(screen_absorbed_measured, screen_absorbed_derived, rtol=1e-6)

        np.testing.assert_allclose(
            post_screen_measured + screen_absorbed_derived + gas_ionizing + hii_dust_credit,
            L_lyc_total,
            rtol=1e-6,
        )

    @pytest.mark.parametrize("use_lut", [False, True])
    def test_l_absorbed_increases_with_fdust(self, synthetic_ssp_wide, use_lut):
        """Sign check (#2539 item 4): L_absorbed with 0.3 of the LyC budget
        assigned to HII-region dust (fdust=0.3) exceeds the same budget left
        as escape (fdust=0.0), on BOTH the exact path and the LUT path.

        Holds fesc+fdust fixed at 0.3 (module docstring's own technique,
        also used by TestFdustCreditIdentity.test_identity): comparing
        fdust=0.3 against fdust=0.0 at a FIXED fesc instead would vary two
        things at once (the credit AND the nebular-continuum absorption via
        the fesc+fdust-dependent k-factor, module docstring) and the second
        effect can dominate and flip the sign -- measured, not hypothetical.
        Trading escape for dust at fixed total isolates the credit alone,
        which is strictly positive whenever the credited population has any
        LyC luminosity (verified directly in
        ``test_fdust_identity_holds_on_lut_path``); this test only re-checks
        the resulting sign, on both paths, as its own explicit assertion.
        """
        approx = WavePrecomp() if use_lut else None
        m_escape = _build_two_component_lut(
            synthetic_ssp_wide, approx, fesc=0.3, fdust=0.0, lyc_reprocessed_by="all"
        )
        m_dust = _build_two_component_lut(
            synthetic_ssp_wide, approx, fesc=0.0, fdust=0.3, lyc_reprocessed_by="all"
        )
        if use_lut:
            assert getattr(m_escape, "_energy_balance_lut_cache", None) is not None
        L_escape = float(10.0 ** np.asarray(m_escape.predict_state({}).derived["log_L_absorbed"]))
        L_dust = float(10.0 ** np.asarray(m_dust.predict_state({}).derived["log_L_absorbed"]))
        assert np.isfinite(L_escape) and np.isfinite(L_dust)
        assert L_dust > L_escape, (
            f"L_absorbed did not increase with fdust (use_lut={use_lut}): "
            f"L(fdust=0)={L_escape:.6e}, L(fdust=0.3)={L_dust:.6e}"
        )
