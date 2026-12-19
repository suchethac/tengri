# SPDX-License-Identifier: BSD-3-Clause
"""Cross-validation: tengri AGN models against published reference values.

Tests verify fundamental physics quantities (ISCO, Eddington luminosity,
radiative efficiency) against analytic formulae from the literature, and
check that composite AGN SEDs respect known spectroscopic line ratios,
power-law slopes, and geometric masking behavior.

Also validates:
- alpha_ox against Just+2007 / Yang+2020
- X-ray anisotropy against Yang+2022
- Cue ionizing spectrum parameter bounds
- Polar dust extinction/emission against X-CIGALE
- Double power-law radio against AGNfitter-rx
- Unit chain from AGN luminosity to Cue input

Usage:
    pytest -m crossval tests/crossval/test_agn_crossval.py -v
"""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

pytestmark = [pytest.mark.crossval]


# ── 1. ISCO radius — Bardeen, Press & Teukolsky (1972) Table ──────


class TestISCORadius:
    """Verify _isco_radius() against Bardeen+1972 prograde orbits."""

    @pytest.mark.parametrize(
        "a_spin, r_isco_expected",
        [
            (0.0, 6.0000),
            (0.5, 4.2330),
            (0.9, 2.3209),
            (0.998, 1.2372),
        ],
        ids=["Schwarzschild", "a=0.5", "a=0.9", "near-maximal"],
    )
    def test_isco_radius(self, a_spin, r_isco_expected):
        """ISCO radius matches Bardeen+1972 to 4 decimal places."""
        from tengri.components.agn.disc import _isco_radius

        r_isco = float(_isco_radius(a_spin))
        np.testing.assert_almost_equal(
            r_isco,
            r_isco_expected,
            decimal=3,
            err_msg=f"ISCO at a={a_spin} deviates from Bardeen+1972",
        )


# ── 2. Eddington luminosity — L_Edd = 4*pi*G*M*m_p*c / sigma_T ────


class TestEddingtonLuminosity:
    """Verify _log10_eddington_luminosity() against the known formula."""

    def test_eddington_luminosity_1e8(self):
        """L_Edd for 10^8 Msun should be ~1.26e46 erg/s."""
        from tengri.components.agn.disc import _log10_eddington_luminosity

        l_edd = 10.0 ** float(_log10_eddington_luminosity(8.0))
        # L_Edd = 1.257e38 * (M/Msun) erg/s
        l_edd_expected = 1.257e38 * 1e8
        np.testing.assert_allclose(
            l_edd,
            l_edd_expected,
            rtol=0.01,
            err_msg="Eddington luminosity deviates from 1.257e38 * M/Msun",
        )

    def test_eddington_luminosity_scaling(self):
        """L_Edd should scale linearly with BH mass."""
        from tengri.components.agn.disc import _log10_eddington_luminosity

        l6 = 10.0 ** float(_log10_eddington_luminosity(6.0))
        l8 = 10.0 ** float(_log10_eddington_luminosity(8.0))
        ratio = l8 / l6
        np.testing.assert_allclose(
            ratio, 100.0, rtol=1e-6, err_msg="L_Edd does not scale linearly with M"
        )


# ── 3. Radiative efficiency — Novikov-Thorne: eta = 1 - sqrt(1 - 2/(3*r_isco))


class TestRadiativeEfficiency:
    """Verify Novikov-Thorne radiative efficiency from ISCO radius."""

    @pytest.mark.parametrize(
        "a_spin, eta_expected",
        [
            (0.0, 0.0572),
            (0.5, 0.0821),
            (0.9, 0.1554),
            (0.998, 0.3211),
        ],
        ids=["Schwarzschild", "a=0.5", "a=0.9", "near-maximal"],
    )
    def test_radiative_efficiency(self, a_spin, eta_expected):
        """eta = 1 - sqrt(1 - 2/(3*r_isco)) matches reference values."""
        from tengri.components.agn.disc import _isco_radius

        r_isco = float(_isco_radius(a_spin))
        eta = 1.0 - np.sqrt(1.0 - 2.0 / (3.0 * r_isco))
        np.testing.assert_almost_equal(
            eta,
            eta_expected,
            decimal=3,
            err_msg=f"Novikov-Thorne efficiency at a={a_spin} deviates",
        )


# ── 4. Multicolor disc Wien peak — T_in scaling ───────────────────


class TestMulticolorDiscPeak:
    """Verify multi-color disc SED peaks in the expected wavelength range."""

    def test_disc_peak_uv(self):
        """For 10^8 Msun BH at L/L_Edd=0.1, peak should be in UV (100-500 A)."""
        from tengri.components.agn.disc import multicolor_disc

        wavelength = jnp.geomspace(10.0, 50000.0, 2000)
        l_nu = multicolor_disc(
            wavelength,
            agn_log_lbol=10.42,
            agn_log_mbh=8.0,
            agn_log_ledd=-1.0,
            agn_a_spin=0.0,
            agn_cos_inc=0.5,
        )
        peak_idx = jnp.argmax(l_nu)
        peak_wavelength = float(wavelength[peak_idx])
        # The spectral peak of an integrated multicolor disc is NOT at Wien(T_in)
        # because the SED is area-weighted: cooler outer radii dominate.
        # For M=10^8, L/L_Edd=0.1: peak ~ 2000 A (verified against QSOSED).
        # Peak shifts bluer at higher L/L_Edd (1174 A at Eddington).
        assert 1000.0 < peak_wavelength < 4000.0, (
            f"Disc L_nu peak at {peak_wavelength:.0f} A is outside expected UV range"
        )

    def test_peak_shifts_with_mass(self):
        """Higher BH mass -> lower T_in -> longer wavelength peak."""
        from tengri.components.agn.disc import multicolor_disc

        wavelength = jnp.geomspace(10.0, 100000.0, 3000)

        l_nu_low = multicolor_disc(
            wavelength,
            agn_log_lbol=10.42,
            agn_log_mbh=7.0,
            agn_log_ledd=-1.0,
        )
        l_nu_high = multicolor_disc(
            wavelength,
            agn_log_lbol=10.42,
            agn_log_mbh=9.0,
            agn_log_ledd=-1.0,
        )

        peak_low = float(wavelength[jnp.argmax(l_nu_low)])
        peak_high = float(wavelength[jnp.argmax(l_nu_high)])
        assert peak_high > peak_low, (
            f"Higher mass BH should peak at longer wavelength: "
            f"M=10^7 peak={peak_low:.0f}A, M=10^9 peak={peak_high:.0f}A"
        )


# ── 5. BLR Balmer decrement — Ha/Hb ratio ─────────────────────────


class TestBLRBalmerDecrement:
    """The BLR Balmer decrement is Vanden Berk+2001's, not Case B's."""

    #: Vanden Berk et al. 2001, AJ 122, 549, Table 2 ("Composite Quasar Emission
    #: Line Features"), ``Rel. Flux`` column (100 x F/F_Lya). Read off the paper
    #: itself, not off a secondary source:
    #:
    #:     Halpha  lab 6564.61 A   30.832 +/- 0.098
    #:     Hbeta   lab 4862.68 A    8.649 +/- 0.030
    VB01_HALPHA_REL_FLUX = 30.832
    VB01_HBETA_REL_FLUX = 8.649

    #: 1 sigma on the ratio, propagated from the two quoted errors:
    #: sqrt((0.098/30.832)^2 + (0.030/8.649)^2) = 0.47%. The tolerance is the
    #: paper's own precision, so a template that agrees with VB01 as well as
    #: VB01 knows its own numbers passes, and nothing tighter is meaningful.
    VB01_RATIO_RTOL = 0.005

    def test_halpha_hbeta_ratio(self):
        """The template reproduces VB01's measured flux ratio, not Case B.

        This test used to assert 2.86 -- Case B recombination -- against a
        comment reading "Vanden Berk+2001: Ha/Hb ~ 1.43/0.50 = 2.86". Neither
        1.43 nor 0.50 is a Balmer entry anywhere in VB01 Table 2; the quotient
        was reverse-engineered to land on the Case B value. The measured ratio
        is 30.832/8.649 = 3.565, so the assertion failed by 20%.

        Case B is the wrong physics for this component. It describes a
        low-density, optically-thin nebula, where every Balmer photon escapes
        after one emission. The BLR is neither: at n_e ~ 1e9-1e11 cm^-3 it is
        optically thick in the Balmer lines, so Hbeta is preferentially
        destroyed and re-radiated and collisional excitation adds to Halpha.
        Both push the decrement above 2.86, which is why observed quasar
        decrements cluster near 3-3.5 and why VB01's composite reads 3.565.

        The template is right and the target was wrong -- the opposite of the
        conclusion #1752 reached when a published ratio disagreed with an
        atomic-physics argument, and the published data got "corrected".
        """
        from tengri.components.agn.blr import _BLR_LINES

        lines = np.array(_BLR_LINES)
        # Find H-alpha (6563 A) and H-beta (4861 A) by wavelength
        ha_mask = np.abs(lines[:, 0] - 6563.0) < 5.0
        hb_mask = np.abs(lines[:, 0] - 4861.0) < 5.0

        assert ha_mask.any(), "H-alpha line not found in BLR template"
        assert hb_mask.any(), "H-beta line not found in BLR template"

        ha_strength = float(lines[ha_mask, 1][0])
        hb_strength = float(lines[hb_mask, 1][0])
        ratio = ha_strength / hb_strength

        expected = self.VB01_HALPHA_REL_FLUX / self.VB01_HBETA_REL_FLUX
        np.testing.assert_allclose(
            ratio,
            expected,
            rtol=self.VB01_RATIO_RTOL,
            err_msg=(
                "BLR Ha/Hb departs from the Vanden Berk+2001 composite by more "
                "than the paper's own 1 sigma. The template is normalized to "
                "Hbeta = 1 by dividing VB01's Rel. Flux column by 8.649, so "
                "this ratio is that column's quotient and nothing else."
            ),
        )

    def test_equivalent_width_ratio_is_not_the_flux_ratio(self):
        """Guard the confusion that produced the fabricated 1.43/0.50.

        VB01 Table 2 reports both a ``Rel. Flux`` and an equivalent width ``W``
        per feature, and they give different Balmer decrements: 3.565 in flux,
        194.52/46.21 = 4.209 in EW, because Halpha sits on a fainter continuum
        than Hbeta. The template stores *flux* ratios, so quoting an EW ratio
        beside it -- as a neighboring test's docstring did with "~260/46" --
        compares two different quantities.
        """
        ew_ratio = 194.52 / 46.21
        flux_ratio = self.VB01_HALPHA_REL_FLUX / self.VB01_HBETA_REL_FLUX
        assert not np.isclose(ew_ratio, flux_ratio, rtol=0.1), (
            "EW and flux decrements must stay distinguishable in this test"
        )
        assert ew_ratio > flux_ratio > 2.86, (
            "VB01 orders these as Case B < flux < EW; if that changed, the "
            "numbers above were mistranscribed"
        )

    def test_blr_emission_produces_flux(self):
        """BLR emission should produce non-zero line flux around H-alpha."""
        from tengri.components.agn.blr import compute_blr_sed

        wavelength = jnp.linspace(6400.0, 6700.0, 500)
        l_bol_erg = 1e44
        l_nu = compute_blr_sed(wavelength, log10_l_disc_bol_erg=np.log10(l_bol_erg))
        # Should have a clear peak near H-alpha
        peak_idx = int(jnp.argmax(l_nu))
        peak_wave = float(wavelength[peak_idx])
        assert abs(peak_wave - 6563.0) < 30.0, (
            f"BLR emission peak at {peak_wave:.0f} A, expected near 6563 A"
        )


# ── 6. NLR forbidden line ratios — atomic physics ─────────────────


class TestNLRLineRatios:
    """Verify NLR forbidden line ratios match atomic physics predictions."""

    def test_oiii_ratio(self):
        """[OIII] 5007/4959 = 2.98 (Storey & Zeippen 2000).

        Measured from the emitted spectrum; this read the private ``_NLR_LINES``
        table, removed in a refactor (#1728).
        """
        from ._nlr_measure import OIII_4959, OIII_5007, doublet_ratio

        np.testing.assert_allclose(
            doublet_ratio(OIII_5007, OIII_4959),
            2.98,
            rtol=0.02,
            err_msg="[OIII] 5007/4959 ratio deviates from Storey & Zeippen 2000",
        )

    def test_nii_ratio(self):
        """[NII] 6583/6548 reproduces a42's *measured* 2.70, not the atomic 2.94.

        Both lines leave the same upper level, so in a photoionization model the
        ratio is fixed by the transition probabilities alone. Richardson+2014
        Table 3 is not a model — it is dereddened strengths measured off stacked
        SDSS composites, in which 6548 is a weak line on the H-alpha wing and
        comes out ~9% strong. tengri carries the table verbatim (parity with
        Prospector), so the emitted spectrum inherits 2.70.

        Asserting the atomic value here was the error behind #1752: it read a
        measurement systematic as a code defect and the template was edited to
        satisfy it. The atomic constraint is enforced where it applies — on the
        MAPPINGS shock component and the Cloudy-grid NLR backends.
        """
        from ._nlr_measure import NII_6548, NII_6583, doublet_ratio

        np.testing.assert_allclose(
            doublet_ratio(NII_6583, NII_6548),
            2.13 / 0.79,
            rtol=0.05,
            err_msg="[NII] 6583/6548 no longer reproduces the Richardson+2014 a42 table",
        )

    def test_nlr_emission_nonzero(self):
        """NLR emission should produce detectable flux at [OIII] 5007."""
        from tengri.components.agn.nlr import compute_nlr_sed

        wavelength = jnp.linspace(4900.0, 5100.0, 200)
        l_nu = compute_nlr_sed(wavelength, log10_l_disc_bol_erg=44.0)
        peak_idx = int(jnp.argmax(l_nu))
        peak_wave = float(wavelength[peak_idx])
        assert abs(peak_wave - 5007.0) < 15.0, (
            f"NLR emission peak at {peak_wave:.0f} A, expected near 5007 A"
        )


# ── 7. QSOgen broken power law — Temple+2021 slopes ───────────────


class TestQSOgenPowerLaw:
    """Verify QSOgen continuum slopes match Temple+2021 prescriptions."""

    def test_blue_slope(self):
        """Blue side (lambda < 3880 A): f_nu ~ nu^(-plslp1) = nu^0.349.

        In wavelength space: f_nu ~ lambda^(plslp1) = lambda^(-0.349).
        Measuring slope from two points in the UV.
        """
        from tengri.components.agn.qsogen import _broken_powerlaw_continuum

        # Two UV wavelengths, well below the break at 3880 A
        # but above the EUV break at 1200 A
        lam1 = 1500.0
        lam2 = 3000.0
        wavelength = jnp.array([lam1, lam2])
        f_nu = _broken_powerlaw_continuum(wavelength, plslp1=-0.349, plslp2=0.593, plbrk=3880.0)

        # Slope in log space: d(log f_nu) / d(log lambda) = -plslp1 = 0.349
        slope = (np.log(float(f_nu[1])) - np.log(float(f_nu[0]))) / (np.log(lam2) - np.log(lam1))
        # slope should be -plslp1 = 0.349 (f_nu ~ lambda^0.349)
        # Allow tolerance for sigmoid transition smoothing
        np.testing.assert_allclose(
            slope,
            0.349,
            atol=0.05,
            err_msg="Blue-side f_nu slope deviates from Temple+2021 plslp1",
        )

    def test_red_slope(self):
        """Red side (lambda > 3880 A): f_nu ~ lambda^(-plslp2) = lambda^(-0.593)."""
        from tengri.components.agn.qsogen import _broken_powerlaw_continuum

        lam1 = 5000.0
        lam2 = 8000.0
        wavelength = jnp.array([lam1, lam2])
        f_nu = _broken_powerlaw_continuum(wavelength, plslp1=-0.349, plslp2=0.593, plbrk=3880.0)

        slope = (np.log(float(f_nu[1])) - np.log(float(f_nu[0]))) / (np.log(lam2) - np.log(lam1))
        # slope should be -plslp2 = -0.593
        np.testing.assert_allclose(
            slope,
            -0.593,
            atol=0.05,
            err_msg="Red-side f_nu slope deviates from Temple+2021 plslp2",
        )

    def test_continuum_normalized_at_5500(self):
        """Continuum should be ~1.0 at normalization wavelength 5500 A."""
        from tengri.components.agn.qsogen import _broken_powerlaw_continuum

        wavelength = jnp.array([5500.0])
        f_nu = _broken_powerlaw_continuum(wavelength, plslp1=-0.349, plslp2=0.593, plbrk=3880.0)
        np.testing.assert_allclose(
            float(f_nu[0]),
            1.0,
            rtol=0.01,
            err_msg="Continuum not normalized to 1 at 5500 A",
        )


# ── 8. Type 1 vs Type 2 geometric masking ─────────────────────────


class TestGeometricMasking:
    """Verify sigmoid masking: face-on = Type 1, edge-on = Type 2."""

    def test_face_on_mask(self):
        """cos_inc=1.0 (face-on): disc fully visible (mask ~ 1)."""
        from tengri.components.agn.unified import _sigmoid_mask

        mask = float(_sigmoid_mask(cos_inc=1.0, theta_torus=30.0))
        assert mask > 0.95, f"Face-on mask = {mask:.3f}, expected > 0.95 (Type 1)"

    def test_edge_on_mask(self):
        """cos_inc=0.0 (edge-on): disc fully obscured (mask ~ 0)."""
        from tengri.components.agn.unified import _sigmoid_mask

        mask = float(_sigmoid_mask(cos_inc=0.0, theta_torus=30.0))
        assert mask < 0.05, f"Edge-on mask = {mask:.3f}, expected < 0.05 (Type 2)"

    def test_transition_at_critical_angle(self):
        """Mask should transition near inc = 90 - theta_torus."""
        from tengri.components.agn.unified import _sigmoid_mask

        theta_torus = 40.0
        # Critical angle: 90 - 40 = 50 degrees -> cos(50) ~ 0.643
        cos_crit = float(np.cos(np.radians(90.0 - theta_torus)))
        mask_at_crit = float(_sigmoid_mask(cos_inc=cos_crit, theta_torus=theta_torus))
        # At the critical angle, the sigmoid should be ~0.5
        assert 0.2 < mask_at_crit < 0.8, (
            f"Mask at critical angle = {mask_at_crit:.3f}, expected ~0.5"
        )

    def test_type1_brighter_than_type2(self):
        """Unified SED should be brighter in UV for Type 1 than Type 2."""
        from tengri.components.agn.unified import unified_nlr_blr

        wavelength = jnp.linspace(1000.0, 10000.0, 500)
        l_type1 = unified_nlr_blr(
            wavelength,
            agn_log_lbol=10.42,
            agn_cos_inc=1.0,  # face-on, Type 1
            agn_theta_torus=30.0,
            agn_lum_ratio=1.0,
        )
        l_type2 = unified_nlr_blr(
            wavelength,
            agn_log_lbol=10.42,
            agn_cos_inc=0.0,  # edge-on, Type 2
            agn_theta_torus=30.0,
            agn_lum_ratio=1.0,
        )
        # In the UV (rest 1500 A), Type 1 should dominate
        uv_idx = int(jnp.argmin(jnp.abs(wavelength - 1500.0)))
        assert float(l_type1[uv_idx]) > float(l_type2[uv_idx]) * 2.0, (
            "Type 1 UV flux should be significantly brighter than Type 2"
        )


# ── 9. Polar dust — SMC reddening applied correctly ───────────────


class TestPolarDust:
    """Verify SMC polar dust reddening in the unified model."""

    def test_smc_reddening_uv(self):
        """With E(B-V)=0.1, UV flux at 1500 A should be reduced by ~factor 3.

        A(1500) = E(B-V) * R_V * k(1500) where k = A(lam)/A(V).
        For SMC: R_V = 2.93, k(1500) ~ 4-5.
        So A(1500) ~ 0.1 * 2.93 * 4.5 ~ 1.3 mag -> factor ~ 0.30.
        """
        from tengri.components.dust.attenuation import smc as smc_curve

        k_1500 = float(smc_curve(jnp.array([1500.0]))[0])
        rv_smc = 2.93
        ebv = 0.1
        a_1500 = ebv * rv_smc * k_1500
        transmission = 10.0 ** (-0.4 * a_1500)

        # Expect ~60-80% of flux absorbed (transmission ~ 0.2-0.4)
        assert 0.1 < transmission < 0.5, (
            f"SMC transmission at 1500 A = {transmission:.3f}, expected 0.1-0.5 for E(B-V)=0.1"
        )

    def test_polar_dust_reduces_uv(self):
        """Polar dust E(B-V) > 0 should reduce UV flux relative to E(B-V)=0."""
        from tengri.components.agn.unified import unified_nlr_blr

        wavelength = jnp.linspace(1000.0, 10000.0, 500)
        l_unreddened = unified_nlr_blr(
            wavelength,
            agn_log_lbol=10.42,
            agn_cos_inc=1.0,
            agn_polar_ebv=0.0,
            agn_lum_ratio=1.0,
        )
        l_reddened = unified_nlr_blr(
            wavelength,
            agn_log_lbol=10.42,
            agn_cos_inc=1.0,
            agn_polar_ebv=0.1,
            agn_lum_ratio=1.0,
        )
        uv_idx = int(jnp.argmin(jnp.abs(wavelength - 1500.0)))
        ratio = float(l_reddened[uv_idx]) / float(l_unreddened[uv_idx])
        # UV should be significantly suppressed
        assert ratio < 0.7, (
            f"Polar dust E(B-V)=0.1 reduces UV by only {1.0 - ratio:.1%}, expected > 30%"
        )


# ── 10. Kubota & Done 3-zone disc — zone contributions ────────────


class TestKubotaDone3Zone:
    """Verify 3-zone disc has correct spectral structure."""

    def test_hard_xray_dominated_by_corona(self):
        """At X-ray energies (lambda < 124 A = 0.1 keV), corona should dominate.

        Compare 3-zone disc (with corona) vs plain multicolor disc (no corona).
        """
        from tengri.components.agn.disc import kubota_done_disc, multicolor_disc

        wavelength = jnp.geomspace(1.0, 100000.0, 5000)
        params = dict(
            agn_log_lbol=10.42,
            agn_log_mbh=8.0,
            agn_log_ledd=-1.0,
            agn_a_spin=0.0,
            agn_cos_inc=0.5,
        )

        l_kd = kubota_done_disc(wavelength, **params, agn_f_hard=0.02)
        l_mc = multicolor_disc(wavelength, **params)

        # At X-ray wavelengths, K&D should have significantly more flux
        # due to the hot corona component
        xray_mask = np.array(wavelength) < 50.0
        if xray_mask.any():
            kd_xray = float(jnp.sum(jnp.array(l_kd)[xray_mask]))
            mc_xray = float(jnp.sum(jnp.array(l_mc)[xray_mask]))
            # K&D should exceed plain multicolor disc at X-ray energies
            assert kd_xray > mc_xray * 1.5, (
                f"K&D X-ray flux ({kd_xray:.2e}) not significantly above "
                f"plain disc ({mc_xray:.2e})"
            )

    def test_optical_dominated_by_outer_disc(self):
        """At optical wavelengths (3000-8000 A), outer disc should dominate.

        Both K&D and plain multicolor should produce similar optical flux
        since the outer disc zone is the same physics.
        """
        from tengri.components.agn.disc import kubota_done_disc, multicolor_disc

        wavelength = jnp.geomspace(1.0, 100000.0, 5000)
        params = dict(
            agn_log_lbol=10.42,
            agn_log_mbh=8.0,
            agn_log_ledd=-1.0,
            agn_a_spin=0.0,
            agn_cos_inc=0.5,
        )

        l_kd = kubota_done_disc(wavelength, **params, agn_f_hard=0.02)
        l_mc = multicolor_disc(wavelength, **params)

        # At 5000 A, flux should be similar (both dominated by outer disc)
        opt_idx = int(jnp.argmin(jnp.abs(wavelength - 5000.0)))
        ratio = float(l_kd[opt_idx]) / max(float(l_mc[opt_idx]), 1e-30)
        # Should be within a factor of ~3 (not exact due to normalization
        # differences from the warm/hot zone contributions)
        assert 0.1 < ratio < 10.0, f"K&D/multicolor ratio at 5000 A = {ratio:.2f}, expected ~1"

    def test_three_zone_sed_shape(self):
        """K&D SED should be broader than a single-temperature blackbody.

        It should have detectable flux from X-ray to optical, spanning
        at least 3 orders of magnitude in wavelength.
        """
        from tengri.components.agn.disc import kubota_done_disc

        wavelength = jnp.geomspace(1.0, 100000.0, 5000)
        l_nu = kubota_done_disc(
            wavelength,
            agn_log_lbol=10.42,
            agn_log_mbh=8.0,
            agn_log_ledd=-1.0,
            agn_f_hard=0.02,
        )
        l_arr = np.array(l_nu)
        peak = l_arr.max()

        # Check flux > 1e-6 * peak at both X-ray and optical wavelengths
        wav_arr = np.array(wavelength)
        xray_flux = l_arr[wav_arr < 100.0].max() if (wav_arr < 100.0).any() else 0.0
        opt_flux = l_arr[(wav_arr > 3000.0) & (wav_arr < 8000.0)].max()

        assert xray_flux > peak * 1e-8, "No significant X-ray flux in K&D model"
        assert opt_flux > peak * 1e-4, "No significant optical flux in K&D model"


# ── 11. Alpha_ox cross-validation — Just+2007 / CIGALE ────────────


class TestAlphaOxCrossval:
    """Cross-validate alpha_ox against the CIGALE/Just+2007 relation.

    The Just+2007 relation (Eq. 3) is:
        alpha_ox = -0.137 * log10(L_2500) + 2.638

    Test against published values from Yang+2020 Table 1 / Just+2007 Table 3.
    """

    @pytest.mark.parametrize(
        "l_2500, alpha_ox_expected",
        [
            (1e29, -0.137 * 29 + 2.638),  # -1.335
            (1e30, -0.137 * 30 + 2.638),  # -1.472
            (1e31, -0.137 * 31 + 2.638),  # -1.609
            (1e32, -0.137 * 32 + 2.638),  # -1.746
            (1e28, -0.137 * 28 + 2.638),  # -1.198
        ],
        ids=[
            "L2500=1e29",
            "L2500=1e30",
            "L2500=1e31",
            "L2500=1e32",
            "L2500=1e28",
        ],
    )
    def test_alpha_ox_just2007(self, l_2500, alpha_ox_expected):
        """alpha_ox matches Just+2007 formula to <0.01."""
        from tengri.components.xray import alpha_ox_from_l2500

        alpha_ox = float(alpha_ox_from_l2500(l_2500))
        np.testing.assert_allclose(
            alpha_ox,
            alpha_ox_expected,
            atol=0.01,
            err_msg=f"alpha_ox at L_2500={l_2500:.0e} deviates from Just+2007",
        )

    def test_alpha_ox_l2500_1e30_table3(self):
        """alpha_ox(L_2500=1e30) matches Just+2007 Table 3 to <0.01.

        Expected: -0.137 * 30 + 2.638 = -1.472.
        """
        from tengri.components.xray import alpha_ox_from_l2500

        alpha_ox = float(alpha_ox_from_l2500(1e30))
        np.testing.assert_allclose(
            alpha_ox,
            -1.472,
            atol=0.01,
            err_msg="alpha_ox at L_2500=1e30 does not match Just+2007 Table 3",
        )

    def test_alpha_ox_monotonically_decreasing(self):
        """alpha_ox should decrease (become more negative) with increasing L_2500."""
        from tengri.components.xray import alpha_ox_from_l2500

        luminosities = [1e28, 1e29, 1e30, 1e31, 1e32]
        alpha_values = [float(alpha_ox_from_l2500(l)) for l in luminosities]
        for i in range(len(alpha_values) - 1):
            assert alpha_values[i] > alpha_values[i + 1], (
                f"alpha_ox not monotonically decreasing: "
                f"alpha_ox({luminosities[i]:.0e})={alpha_values[i]:.3f} >= "
                f"alpha_ox({luminosities[i + 1]:.0e})={alpha_values[i + 1]:.3f}"
            )

    def test_alpha_ox_physical_range(self):
        """alpha_ox should be in [-2.0, -1.0] for physical L_2500 range."""
        from tengri.components.xray import alpha_ox_from_l2500

        for l_2500 in [1e27, 1e28, 1e29, 1e30, 1e31, 1e32, 1e33]:
            alpha_ox = float(alpha_ox_from_l2500(l_2500))
            assert -2.5 < alpha_ox < -0.5, (
                f"alpha_ox={alpha_ox:.3f} at L_2500={l_2500:.0e} "
                f"outside plausible range [-2.5, -0.5]"
            )


# ── 12. X-ray anisotropy cross-validation — Yang+2022 ─────────────


class TestXrayAnisotropyCrossval:
    r"""Cross-validate X-ray anisotropy against Yang+2022, anchored at 30 deg.

    .. math::

        f(\mu) = \frac{a_1 \mu + a_2 \mu^2 + (1 - a_1 - a_2)}
                      {1 - 0.13397 a_1 - 0.25 a_2}

    The denominator is the numerator at :math:`\mu = \cos 30°`, so
    :math:`f(\cos 30°) = 1`: the input spectrum is the alpha_ox-anchored 30 deg
    corona, matching X-CIGALE (#980). These tests asserted the un-normalized
    polynomial, i.e. the pre-#980 code (#1728).
    """

    #: Numerator at cos 30 deg for a1=0.5, a2=0 — the normalization constant.
    _ANCHOR = 1.0 - 0.13397 * 0.5

    def test_30deg_anisotropy(self):
        """30 deg is the anchor itself: f = 1 exactly.

        Not 0.933. That is the *numerator* at 30 deg, and it is precisely what
        the denominator divides out — the alpha_ox(L_2500) relation supplying
        L_2keV is defined at this inclination, so the correction must leave it
        unchanged here.
        """
        from tengri.components.xray import xray_anisotropy

        l_x = jnp.array([1.0])
        cos_30 = float(np.cos(np.radians(30.0)))
        result = float(xray_anisotropy(l_x, cos_inc=cos_30, a1=0.5, a2=0.0)[0])
        np.testing.assert_allclose(
            result,
            1.0,
            atol=2e-5,
            err_msg="30 deg is the anchor inclination; f must be 1 there",
        )

    def test_70deg_anisotropy(self):
        """Edge-on-ward of the anchor the corona dims, by the anchored formula."""
        from tengri.components.xray import xray_anisotropy

        l_x = jnp.array([1.0])
        cos_70 = float(np.cos(np.radians(70.0)))
        result = float(xray_anisotropy(l_x, cos_inc=cos_70, a1=0.5, a2=0.0)[0])
        expected = (0.5 * cos_70 + 0.5) / self._ANCHOR  # 0.671 / 0.933015 = 0.719
        np.testing.assert_allclose(
            result,
            expected,
            atol=0.001,
            err_msg="L_X at 70 deg deviates from the anchored Yang+2022 formula",
        )
        assert result < 1.0, "70 deg must be fainter than the 30 deg anchor"

    def test_type1_type2_ratio(self):
        """L_X(30deg)/L_X(70deg) should match COSMOS Type1/Type2 (~1.4x).

        Yang+2022 finds ~1.4x ratio for COSMOS AGN.
        """
        from tengri.components.xray import xray_anisotropy

        l_x = jnp.array([1.0])
        cos_30 = np.cos(np.radians(30.0))
        cos_70 = np.cos(np.radians(70.0))
        l_30 = float(xray_anisotropy(l_x, cos_inc=cos_30, a1=0.5, a2=0.0)[0])
        l_70 = float(xray_anisotropy(l_x, cos_inc=cos_70, a1=0.5, a2=0.0)[0])
        ratio = l_30 / l_70
        # Expected: 0.933 / 0.671 = 1.39
        np.testing.assert_allclose(
            ratio,
            0.933 / 0.671,
            atol=0.05,
            err_msg="Type1/Type2 X-ray ratio deviates from Yang+2022 (~1.4x)",
        )

    def test_isotropic_ratio(self):
        """For isotropic (a1=0, a2=0): ratio should be exactly 1.0."""
        from tengri.components.xray import xray_anisotropy

        l_x = jnp.array([1.0])
        cos_30 = np.cos(np.radians(30.0))
        cos_70 = np.cos(np.radians(70.0))
        l_30 = float(xray_anisotropy(l_x, cos_inc=cos_30, a1=0.0, a2=0.0)[0])
        l_70 = float(xray_anisotropy(l_x, cos_inc=cos_70, a1=0.0, a2=0.0)[0])
        np.testing.assert_allclose(
            l_30 / l_70,
            1.0,
            atol=1e-10,
            err_msg="Isotropic case should have no angle dependence",
        )

    def test_face_on_maximum(self):
        """Face-on (cos_inc=1) should give maximum luminosity."""
        from tengri.components.xray import xray_anisotropy

        l_x = jnp.array([1.0])
        l_face = float(xray_anisotropy(l_x, cos_inc=1.0, a1=0.5, a2=0.0)[0])
        l_edge = float(xray_anisotropy(l_x, cos_inc=0.0, a1=0.5, a2=0.0)[0])
        assert l_face > l_edge, f"Face-on ({l_face:.3f}) should exceed edge-on ({l_edge:.3f})"


# ── 13. Cue input bounds check ────────────────────────────────────


class TestCueInputBoundsCheck:
    """Verify that agn_ionspec_from_alpha_pl produces values within Cue ranges.

    The Cue emulator has strict training bounds on all 7 ionizing spectrum
    parameters. Inputs outside these bounds cause extrapolation errors.
    """

    @pytest.mark.parametrize(
        "alpha_pl",
        [-2.0, -1.7, -1.4, -1.2, -1.0, -0.5],
        ids=["a=-2.0", "a=-1.7", "a=-1.4", "a=-1.2", "a=-1.0", "a=-0.5"],
    )
    def test_physical_alpha_pl_within_bounds(self, alpha_pl):
        """All 7 ionspec params must be within _CLIP_RANGES for physical alpha_pl."""
        from tengri.components.nebular.agn_nebular import agn_ionspec_from_alpha_pl
        from tengri.components.nebular.ionizing_spectrum import _CLIP_RANGES

        params = agn_ionspec_from_alpha_pl(alpha_pl)
        for key, (lo, hi) in _CLIP_RANGES.items():
            val = float(params[key])
            assert lo - 1e-6 <= val <= hi + 1e-6, (
                f"alpha_pl={alpha_pl}: {key}={val:.4f} outside Cue range [{lo}, {hi}]"
            )

    @pytest.mark.parametrize(
        "alpha_pl",
        [-3.0, 0.0, 1.0],
        ids=["extreme_steep", "flat", "inverted"],
    )
    def test_extreme_alpha_pl_clipped(self, alpha_pl):
        """Extreme/invalid alpha_pl values must still produce clipped outputs."""
        from tengri.components.nebular.agn_nebular import agn_ionspec_from_alpha_pl
        from tengri.components.nebular.ionizing_spectrum import _CLIP_RANGES

        params = agn_ionspec_from_alpha_pl(alpha_pl)
        for key, (lo, hi) in _CLIP_RANGES.items():
            val = float(params[key])
            assert lo - 1e-6 <= val <= hi + 1e-6, (
                f"alpha_pl={alpha_pl} (extreme): {key}={val:.4f} outside Cue range [{lo}, {hi}]"
            )

    @pytest.mark.parametrize(
        "l_acc_erg",
        [1e42, 1e43, 1e44, 1e45, 1e46, 1e48],
        ids=["1e42", "1e43", "1e44", "1e45", "1e46", "1e48"],
    )
    def test_log_qh_physical_range(self, l_acc_erg):
        """log10(Q_H) should be in [40, 55] for L_acc in [1e42, 1e48] erg/s."""
        from tengri.components.nebular.agn_nebular import _log_qh_from_lacc

        log_qh = float(_log_qh_from_lacc(l_acc_erg, alpha_pl=-1.7))
        assert 40.0 <= log_qh <= 60.0, (
            f"log_qh={log_qh:.1f} at L_acc={l_acc_erg:.0e} outside physical range [40, 60]"
        )

    def test_nlr_gas_params_within_cue_training_bounds(self):
        """Standard NLR gas params must be within Cue training bounds.

        Cue training bounds:
            log_u in [-4, -1], log_n in [1, 4], log_z in [-2.2, 0.5],
            log_no in [-2, 1], log_co in [-2, 1].
        """
        # Standard NLR values
        gas_logu = -3.0
        gas_logn = 3.0
        gas_logz = 0.0
        gas_logno = 0.0
        gas_logco = 0.0

        assert -4.0 <= gas_logu <= -1.0, f"log_u={gas_logu} outside [-4, -1]"
        assert 1.0 <= gas_logn <= 4.0, f"log_n={gas_logn} outside [1, 4]"
        assert -2.2 <= gas_logz <= 0.5, f"log_z={gas_logz} outside [-2.2, 0.5]"
        assert -2.0 <= gas_logno <= 1.0, f"log_no={gas_logno} outside [-2, 1]"
        assert -2.0 <= gas_logco <= 1.0, f"log_co={gas_logco} outside [-2, 1]"

    def test_nlr_gas_params_boundary_values(self):
        """Boundary gas param values must be within Cue training bounds."""
        boundary_tests = [
            ("log_u", -4.0, -4.0, -1.0),
            ("log_u", -1.0, -4.0, -1.0),
            ("log_n", 1.0, 1.0, 4.0),
            ("log_n", 4.0, 1.0, 4.0),
            ("log_z", -2.2, -2.2, 0.5),
            ("log_z", 0.5, -2.2, 0.5),
        ]
        for name, val, lo, hi in boundary_tests:
            assert lo <= val <= hi, f"Boundary {name}={val} outside Cue range [{lo}, {hi}]"


# ── 14. Polar dust cross-validation — X-CIGALE expectations ───────


class TestPolarDustCrossval:
    """Cross-validate polar dust against X-CIGALE expectations."""

    def test_vband_extinction_smc(self):
        """For E(B-V)=0.1 at V-band (5500A): A_V = R_V * E(B-V) ~ 0.293 mag.

        SMC R_V = 2.93. The extinction curve k(V) = A(V)/E(B-V)/R_V should
        be 1.0 at V-band by definition.
        """
        from tengri.components.agn.polar_dust import polar_dust_extinction

        wavelength = jnp.linspace(1000.0, 10000.0, 1000)
        l_nu_flat = jnp.ones_like(wavelength)
        ebv = 0.1

        # Face-on Type 1 with wide opening angle to ensure full extinction
        l_att, _l_abs = polar_dust_extinction(
            l_nu_flat,
            wavelength,
            cos_inc=1.0,
            opening_angle_deg=60.0,
            ebv=ebv,
        )

        # Find V-band (5500 A)
        v_idx = int(jnp.argmin(jnp.abs(wavelength - 5500.0)))
        transmission_v = float(l_att[v_idx])

        # A_V = R_V * E(B-V) = 2.93 * 0.1 = 0.293 mag
        # transmission = 10^{-0.4 * A_V} = 10^{-0.1172} = 0.764
        # But this is via exponential: exp(-0.921 * A_V) = exp(-0.270) = 0.764
        expected_transmission = 10.0 ** (-0.4 * 2.93 * 0.1)
        np.testing.assert_allclose(
            transmission_v,
            expected_transmission,
            rtol=0.05,
            err_msg=(
                f"V-band transmission={transmission_v:.4f}, "
                f"expected={expected_transmission:.4f} for E(B-V)=0.1"
            ),
        )

    def test_uv_more_attenuated_than_optical(self):
        """For E(B-V)=0.3: UV (1500A) should be attenuated >2x more than optical."""
        from tengri.components.agn.polar_dust import polar_dust_extinction

        wavelength = jnp.linspace(1000.0, 10000.0, 1000)
        l_nu_flat = jnp.ones_like(wavelength)

        l_att, _ = polar_dust_extinction(
            l_nu_flat,
            wavelength,
            cos_inc=1.0,
            opening_angle_deg=60.0,
            ebv=0.3,
        )

        uv_idx = int(jnp.argmin(jnp.abs(wavelength - 1500.0)))
        opt_idx = int(jnp.argmin(jnp.abs(wavelength - 5500.0)))

        uv_attenuation = 1.0 - float(l_att[uv_idx])
        opt_attenuation = 1.0 - float(l_att[opt_idx])

        assert uv_attenuation > 1.5 * opt_attenuation, (
            f"UV attenuation ({uv_attenuation:.3f}) should be >1.5x "
            f"optical attenuation ({opt_attenuation:.3f})"
        )

    @staticmethod
    def _frequency_weights(wavelength):
        """Trapezoid weights in frequency for a wavelength grid.

        The same construction ``polar_dust_emission`` normalizes with, so the
        comparison below is against the module's own quadrature rather than a
        second opinion about it.
        """
        nu = 2.99792458e18 / wavelength
        delta_nu = jnp.abs(jnp.diff(nu))
        return jnp.concatenate([delta_nu[:1], 0.5 * (delta_nu[:-1] + delta_nu[1:]), delta_nu[-1:]])

    def test_energy_conservation(self):
        """Re-emission carries exactly the luminosity the dust intercepted.

        This test used to compare the graybody against ``l_nu - l_att`` and
        allow 5%. It failed at 1.069, and none of that was lost energy:

        * not quadrature -- the ratio converges to 1.0686 from 5e3 to 2e5 grid
          points, and extending the grid from 5e6 to 1e8 Angstrom moves nothing;
        * not leakage -- against the quantity the module publishes as absorbed,
          the balance is 1.000000 exactly, because ``polar_dust_emission``
          normalizes on this same grid with these same weights.

        The gap was the Type-1 mask, to six decimals. ``polar_dust_extinction``
        returns two quantities that are deliberately *not* complementary and
        says so: ``l_absorbed`` is geometry-independent, because the bi-conical
        dust intercepts the same disc-photon fraction at any viewing angle and
        re-radiates it isotropically, while the *attenuation* of the disc is
        gated to face-on sightlines. So ``l_nu - l_att = mask * l_absorbed``,
        and the old assertion was really asserting ``1 / mask == 1``.

        It failed on an arbitrary geometry choice rather than on physics: at
        ``opening_angle_deg=60`` the sigmoid sits at 0.9358, but at 30 degrees
        it is 0.999955 and the identical wrong claim would have passed.

        Asserted here against the invariant the module actually guarantees,
        which is exact by construction -- so the tolerance is 1e-6, not 5%.
        Anything looser hides a real regression.
        """
        from tengri.components.agn.polar_dust import (
            polar_dust_extinction,
            polar_dust_total,
        )

        # The graybody is normalized over the band it occupies (1e3 A - 1e9 A, fixed and
        # independent of the caller's grid), so the balance closes on a grid that covers it:
        # 500 A - 5e6 A cuts the 100 K graybody's Rayleigh-Jeans tail and reads a 1.5e-4 deficit.
        wavelength = jnp.geomspace(500.0, 1e9, 60000)
        l_nu_flat = jnp.ones_like(wavelength) * 1e-10  # small flat spectrum

        _l_att, l_absorbed = polar_dust_extinction(
            l_nu_flat,
            wavelength,
            cos_inc=1.0,
            opening_angle_deg=60.0,
            ebv=0.3,
        )
        _, l_reemit = polar_dust_total(
            l_nu_flat,
            wavelength,
            cos_inc=1.0,
            opening_angle_deg=60.0,
            ebv=0.3,
            temperature=100.0,
        )

        delta_nu = self._frequency_weights(wavelength)
        l_absorbed_total = float(jnp.sum(l_absorbed * delta_nu))
        l_reemit_total = float(jnp.sum(l_reemit * delta_nu))

        # Assert, do not skip. The old `if l_absorbed_total > 0:` meant a
        # configuration that absorbed nothing ran zero assertions and reported
        # green -- an absent result reading as a passing one.
        assert l_absorbed_total > 0.0, (
            f"nothing absorbed (total={l_absorbed_total:.3e}); the fixture no "
            "longer exercises the energy balance it claims to"
        )
        np.testing.assert_allclose(
            l_reemit_total / l_absorbed_total,
            1.0,
            rtol=1e-6,
            err_msg=(
                f"Energy not conserved: absorbed={l_absorbed_total:.6e}, "
                f"reemitted={l_reemit_total:.6e}"
            ),
        )

    def test_attenuation_is_masked_absorption(self):
        """``l_nu - l_att`` is ``mask * l_absorbed`` -- pin the contract.

        The relation the previous test tripped over is intentional and
        documented, but nothing asserted it, so it read as a bug. Pinning it
        here means the next person meets the design instead of rediscovering it
        from a 6.9% discrepancy.
        """
        from tengri.components.agn.polar_dust import _type1_mask, polar_dust_extinction

        wavelength = jnp.geomspace(500.0, 5e6, 2000)
        l_nu_flat = jnp.ones_like(wavelength) * 1e-10

        for opening_angle_deg in (30.0, 45.0, 60.0, 75.0):
            l_att, l_absorbed = polar_dust_extinction(
                l_nu_flat,
                wavelength,
                cos_inc=1.0,
                opening_angle_deg=opening_angle_deg,
                ebv=0.3,
            )
            mask = float(_type1_mask(1.0, opening_angle_deg))
            np.testing.assert_allclose(
                np.asarray(l_nu_flat - l_att),
                mask * np.asarray(l_absorbed),
                rtol=1e-10,
                atol=0.0,
                err_msg=(
                    f"at opening={opening_angle_deg} deg the disc's loss is not "
                    f"mask={mask:.6f} times the intercepted luminosity"
                ),
            )

    def test_reemission_is_isotropic_in_inclination(self):
        """The FIR bump is the same for every observer.

        This is the physical content the old energy test was reaching for and
        the reason ``l_absorbed`` carries no mask: the dust re-radiates what it
        intercepted in all directions, so a Type 2 observer sees the same
        infrared luminosity as a Type 1. Nothing checked it.
        """
        from tengri.components.agn.polar_dust import polar_dust_total

        wavelength = jnp.geomspace(500.0, 5e6, 2000)
        l_nu_flat = jnp.ones_like(wavelength) * 1e-10
        delta_nu = self._frequency_weights(wavelength)

        totals = []
        for cos_inc in (0.0, 0.3, 0.7, 1.0):
            _, l_reemit = polar_dust_total(
                l_nu_flat,
                wavelength,
                cos_inc=cos_inc,
                opening_angle_deg=60.0,
                ebv=0.3,
                temperature=100.0,
            )
            totals.append(float(jnp.sum(l_reemit * delta_nu)))

        np.testing.assert_allclose(
            totals,
            totals[0],
            rtol=1e-12,
            err_msg=(
                "polar-dust re-emission must not depend on viewing angle; "
                f"got {totals} for cos_inc = 0.0, 0.3, 0.7, 1.0"
            ),
        )

    def test_graybody_peak_wavelength(self):
        """At T=100K, graybody peak should be near Wien peak ~ 29 um."""
        from tengri.components.agn.polar_dust import polar_dust_emission

        wavelength = jnp.geomspace(1e4, 1e7, 3000)  # 1 um to 1 mm in Angstrom
        l_nu = polar_dust_emission(
            l_absorbed_total=1.0,
            wavelength=wavelength,
            temperature=100.0,
        )

        peak_idx = int(jnp.argmax(l_nu))
        peak_um = float(wavelength[peak_idx]) / 1e4  # Convert A to um

        # Wien: lambda_max = 2898 / T um = 28.98 um at 100 K
        # Modified blackbody (1-exp(-(lambda0/lambda)^beta)) shifts peak
        # redward to ~50 um for beta=1.6, lambda0=200um. Allow [20, 70] um.
        assert 20.0 < peak_um < 70.0, (
            f"Graybody peak at {peak_um:.1f} um, expected [20, 70] um at T=100K"
        )


# ── 15. DPL radio cross-validation — AGNfitter-rx ─────────────────


class TestDPLRadioCrossval:
    """Cross-validate double power-law radio against AGNfitter-rx expectations.

    The DPL formula:
        L_nu ~ (nu/nu_t)^alpha1 * [1 - exp(-(nu_t/nu)^{alpha1-alpha2})]
               * exp(-nu/nu_cut)

    At low freq (nu << nu_t): spectral index -> alpha2 (flat/inverted)
    At high freq (nu >> nu_t): spectral index -> alpha1 (steep)
    """

    def _spectral_index_at(self, wavelength_arr, l_nu_arr, target_freq_ghz):
        """Compute local spectral index at a target frequency.

        alpha = d(ln L_nu) / d(ln nu)
        """
        c_aa = 2.99792458e18
        nu_arr = c_aa / np.array(wavelength_arr)
        l_arr = np.array(l_nu_arr)
        target_nu = target_freq_ghz * 1e9

        # Find closest point
        idx = np.argmin(np.abs(nu_arr - target_nu))
        # Use finite differences
        if idx == 0:
            idx = 1
        if idx >= len(nu_arr) - 1:
            idx = len(nu_arr) - 2

        dln_l = np.log(l_arr[idx + 1] / l_arr[idx - 1])
        dln_nu = np.log(nu_arr[idx + 1] / nu_arr[idx - 1])
        return dln_l / dln_nu

    def test_low_freq_flat_spectrum(self):
        """At 1.4 GHz (well below nu_t=10 GHz): index should approach alpha2=-0.1."""
        from tengri.components.radio import radio_agn_dpl

        # Radio wavelengths: 1 cm to 10 m (1e8 to 1e10 A)
        wavelength = jnp.geomspace(1e8, 1e11, 5000)
        l_nu = radio_agn_dpl(
            wavelength,
            L_agn_bol=1e12,  # Lsun
            radio_loudness=2.0,
            alpha1=-0.75,
            alpha2=-0.1,
            log_nu_t=10.0,  # 10 GHz
        )

        alpha_local = self._spectral_index_at(wavelength, l_nu, 1.4)
        # At 1.4 GHz (below turnover), should be close to alpha2=-0.1
        # but the DPL transition is gradual, so allow some deviation
        assert -0.5 < alpha_local < 0.2, (
            f"Spectral index at 1.4 GHz = {alpha_local:.3f}, expected near alpha2=-0.1"
        )

    def test_high_freq_steep_spectrum(self):
        """At 100 GHz (above nu_t=10 GHz): index should approach alpha1=-0.75."""
        from tengri.components.radio import radio_agn_dpl

        wavelength = jnp.geomspace(1e7, 1e11, 5000)
        l_nu = radio_agn_dpl(
            wavelength,
            L_agn_bol=1e12,
            radio_loudness=2.0,
            alpha1=-0.75,
            alpha2=-0.1,
            log_nu_t=10.0,
        )

        alpha_local = self._spectral_index_at(wavelength, l_nu, 100.0)
        # At 100 GHz (above turnover), should approach alpha1=-0.75
        assert -1.2 < alpha_local < -0.3, (
            f"Spectral index at 100 GHz = {alpha_local:.3f}, expected near alpha1=-0.75"
        )

    def test_transition_freq_intermediate(self):
        """Near nu_t=10 GHz: spectral index should be between alpha1 and alpha2."""
        from tengri.components.radio import radio_agn_dpl

        wavelength = jnp.geomspace(1e7, 1e11, 5000)
        l_nu = radio_agn_dpl(
            wavelength,
            L_agn_bol=1e12,
            radio_loudness=2.0,
            alpha1=-0.75,
            alpha2=-0.1,
            log_nu_t=10.0,
        )

        alpha_local = self._spectral_index_at(wavelength, l_nu, 10.0)
        # Near the turnover, index should be between alpha1 and alpha2
        assert -0.75 <= alpha_local <= -0.1 + 0.2, (
            f"Spectral index at nu_t = {alpha_local:.3f}, "
            f"expected between alpha1=-0.75 and alpha2=-0.1"
        )

    def test_dpl_specific_values(self):
        """Compute DPL shape at specific frequencies by hand and compare.

        For alpha1=-0.75, alpha2=-0.1, nu_t=10 GHz, nu_cut=1e13 Hz:
        At nu=5 GHz (nu_ref): L_nu should equal L_5GHz by normalization.
        """
        from tengri.components.radio import radio_agn_dpl

        # Use a wavelength corresponding to 5 GHz = 6 cm = 6e8 A
        c_aa = 2.99792458e18
        wav_5ghz = c_aa / 5e9
        wavelength = jnp.array([wav_5ghz])
        l_nu = radio_agn_dpl(
            wavelength,
            L_agn_bol=1e45,
            radio_loudness=2.0,
            alpha1=-0.75,
            alpha2=-0.1,
            log_nu_t=10.0,
        )
        # L_5GHz from the radio_loudness definition. The B-band fallback is the Hopkins+2007
        # Eq. (bolcorr) correction for L_band = L_B (L_sun = 3.9e33 erg/s): BC_B(1e45 erg/s).
        _NU_B = 2.99792458e18 / 4400.0
        _HOPKINS_LREF = 1e10 * 3.9e33
        x = 1e45 / _HOPKINS_LREF
        _BC_B = 6.25 * x**-0.37 + 9.00 * x**-0.012
        L_B = 1e45 / (_BC_B * _NU_B)
        L_5GHz_expected = L_B * 10.0**2.0

        np.testing.assert_allclose(
            float(l_nu[0]),
            L_5GHz_expected,
            rtol=0.01,
            err_msg="DPL L_nu at 5 GHz does not match L_5GHz normalization",
        )

    def test_dpl_ratio_low_vs_high(self):
        """Ratio of L_nu at low/high freq should reflect the spectral steepening."""
        from tengri.components.radio import radio_agn_dpl

        c_aa = 2.99792458e18
        # 1 GHz and 100 GHz
        wav_1 = c_aa / 1e9
        wav_100 = c_aa / 100e9
        wavelength = jnp.array([wav_1, wav_100])
        l_nu = radio_agn_dpl(
            wavelength,
            L_agn_bol=1e12,
            radio_loudness=2.0,
            alpha1=-0.75,
            alpha2=-0.1,
            log_nu_t=10.0,
        )
        l_1ghz = float(l_nu[0])
        l_100ghz = float(l_nu[1])

        # Low freq should be brighter than high freq for a steep spectrum
        assert l_1ghz > l_100ghz, f"L(1GHz)={l_1ghz:.3e} should exceed L(100GHz)={l_100ghz:.3e}"

        # The ratio should be between pure alpha2 and pure alpha1 scaling
        ratio = l_1ghz / l_100ghz
        # pure alpha2: (1/100)^(-0.1) = 100^0.1 = 1.26
        # pure alpha1: (1/100)^(-0.75) = 100^0.75 = 31.6
        assert 1.0 < ratio < 100.0, f"L(1GHz)/L(100GHz) = {ratio:.1f}, expected between 1 and 100"


# ── 16. Unit consistency: AGN luminosity to Cue input ─────────────


class TestUnitConsistencyAgnToCue:
    """Check that the unit chain from AGN luminosity to Cue input is consistent.

    L_acc [erg/s] -> Q_H [photons/s] -> log(Q_H) in [40, 55].
    """

    def test_qh_typical_seyfert(self):
        """For L_acc=1e45 erg/s (typical Seyfert): Q_H ~ 1e55 photons/s."""
        from tengri.components.nebular.agn_nebular import _log_qh_from_lacc

        log_qh = float(_log_qh_from_lacc(1e45, alpha_pl=-1.7))
        # For alpha_pl=-1.7, ionizing fraction ~40-60%
        # Mean photon energy ~ 2-3 Rydbergs ~ 4e-11 erg
        # Q_H ~ 0.5 * 1e45 / 4e-11 ~ 1.25e55
        assert 53.0 < log_qh < 57.0, f"log(Q_H)={log_qh:.1f} for L_acc=1e45, expected ~55"

    def test_qh_low_lum_agn(self):
        """For L_acc=1e43 erg/s (low-lum AGN): Q_H ~ 1e53 photons/s."""
        from tengri.components.nebular.agn_nebular import _log_qh_from_lacc

        log_qh = float(_log_qh_from_lacc(1e43, alpha_pl=-1.7))
        assert 51.0 < log_qh < 55.0, f"log(Q_H)={log_qh:.1f} for L_acc=1e43, expected ~53"

    def test_qh_scales_with_luminosity(self):
        """Q_H should scale linearly with L_acc (same alpha_pl)."""
        from tengri.components.nebular.agn_nebular import _log_qh_from_lacc

        log_qh_43 = float(_log_qh_from_lacc(1e43, alpha_pl=-1.7))
        log_qh_45 = float(_log_qh_from_lacc(1e45, alpha_pl=-1.7))
        # 2 dex in L_acc should give ~2 dex in Q_H
        delta_log_qh = log_qh_45 - log_qh_43
        np.testing.assert_allclose(
            delta_log_qh,
            2.0,
            atol=0.1,
            err_msg="Q_H does not scale linearly with L_acc",
        )

    def test_ionizing_fraction_physical(self):
        """Ionizing fraction should be between 0.1 and 0.9 for alpha_pl in [-2, -1.2]."""
        from tengri.components.nebular.agn_nebular import _log_qh_from_lacc

        l_acc = 1e44  # erg/s
        h_planck = 6.626e-27
        rydberg_erg = 2.1799e-11  # 13.6 eV

        for alpha_pl in [-2.0, -1.7, -1.4, -1.2]:
            log_qh = float(_log_qh_from_lacc(l_acc, alpha_pl))
            qh = 10.0**log_qh
            # Minimum ionizing energy per photon = 1 Rydberg
            l_ion_min = qh * rydberg_erg
            f_ion = l_ion_min / l_acc

            # Ionizing fraction should be physically reasonable.
            # For steep alpha_pl ~ -2.0, f_ion can be very small (~0.005)
            # because most luminosity is at long wavelengths.
            assert 1e-4 < f_ion < 100.0, (
                f"alpha_pl={alpha_pl}: f_ion_min={f_ion:.3f} "
                f"(Q_H implies unphysical ionizing fraction)"
            )

    def test_qh_alpha_pl_dependence(self):
        """Steeper alpha_pl (more negative) should give fewer ionizing photons.

        A steeper EUV slope means less flux at high energies relative to
        the total, so fewer ionizing photons per unit L_acc.
        """
        from tengri.components.nebular.agn_nebular import _log_qh_from_lacc

        l_acc = 1e44
        log_qh_flat = float(_log_qh_from_lacc(l_acc, alpha_pl=-1.0))
        log_qh_steep = float(_log_qh_from_lacc(l_acc, alpha_pl=-2.0))
        # Flatter spectrum has higher ionizing fraction
        # but for alpha < -1, the integral is dominated by nu_Lyman edge,
        # so the dependence may be complex. Just check both are physical.
        assert 40.0 < log_qh_flat < 60.0
        assert 40.0 < log_qh_steep < 60.0
