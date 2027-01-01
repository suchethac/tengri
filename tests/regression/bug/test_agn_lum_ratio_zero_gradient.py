# SPDX-License-Identifier: BSD-3-Clause
r"""``agn_lum_ratio = 0`` gives an exact zero SED with an exact, finite gradient (#2767).

``kubota_done_disc`` and ``adaf_spectrum`` used to fold ``log10(agn_lum_ratio)`` into the
normalization exponent. At a ratio of 0 that logarithm is ``-inf``, and the reverse pass
forms ``0 * inf = NaN``, which also reached the ``agn_log_lbol`` gradient.

The fix normalizes at the UNIT ratio (the exponent carries ``agn_log_lbol`` only) and
multiplies the spectrum by ``agn_lum_ratio`` linearly. The ratio then enters without a
logarithm, so at 0 the SED is exactly 0 and the derivative with respect to the ratio is the
SED at unit ratio, which is the true value.

For the kubota_done, multicolor_disc and ADAF models, in float32 and float64, this checks:

(a) the SED at ratio 0 is exactly 0;
(b) ``jax.grad`` with respect to ``agn_lum_ratio`` and ``agn_log_lbol`` at ratio 0 is finite;
(c) the ratio derivative at 0 matches a central finite difference, and equals the SED at
    unit ratio. The step is 1e-3 in float64 and 1e-2 in float32 (the float32 rounding of the
    difference is O(eps / h), so the larger step keeps it well below the 1e-3 tolerance the
    neighboring float32 gradient guards use);
(d) at ratio 0.5 the float64 SED equals the golden values to 1e-12. The golden pins the
    post-#2733 SED (the kubota_done corona of 243acb9a3; the pre-#2733 SED is 4.8% lower in
    sum). The ratio-0 fix itself moves nothing at ratio 0.5: 1a6cb3b83^ vs 1a6cb3b83 agree to
    1.7e-15 relative for kubota_done, and multicolor and ADAF are exactly equal.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.regression_bug

_WAVE = np.geomspace(200.0, 1.0e7, 3000)
_LOG_LBOL = 11.0
_LOG_MBH = 8.0
_MODELS = ("kubota_done", "multicolor", "adaf")
_DTYPES = (jnp.float32, jnp.float64)

#: Central-difference step and the rtol it must meet, per dtype.
_STEP = {jnp.float64: 1e-3, jnp.float32: 1e-2}
_FD_RTOL = {jnp.float64: 1e-6, jnp.float32: 1e-3}

#: SED at ratio 0.5, log L_bol = 11, log M_BH = 8, float64, on ``_WAVE``. Post-#2733 values
#: (243acb9a3, the kubota_done corona carries exactly its counted l_hot): the head SED equals
#: them exactly, and the pre-#2733 SED (b4e2cb526^) is 4.8% lower in sum for kubota_done.
#: The kubota_done golden carries two attributed changes. (1) #2919 (43020af08): the converged
#: corona log-log integral, sum 3.8327887527784238e31 -> 3.8327907332299085e31 (+5.2e-7), point 0
#: +6.35e-6 (see the note at the entry). (2) The owner ruling of 2026-10-20 (#3052): Mdot is
#: inferred so the disc's total Page-Thorne dissipation equals L_bol (it was L_bol / (eta c^2),
#: 2-13% larger than that), sum 3.8327907332299085e31 -> 3.9045697300814117e31 (+1.87%); the eight
#: points move between -1.2% and +4.6%, recomputed from the final model (main with #2919 plus the
#: ruling).
#: (3) #3015: the zones emit their own dissipation (no rescale) and the disc stops at R_out =
#: r_sg, as in Kubota & Done (2018) and RELQSO; the unemitted share R = 0.0493 of L_bol (closed
#: form, `kubota_done_unemitted_fraction`) is left out. sum 3.9045697300814117e31 ->
#: 3.362566147245588e31 (-13.88%); the disc-dominated points 4-7 move by exactly
#: -R/(1 - s) = -14.408% (s = 0.02/lambda_Edd = 0.658 the corona's share, lambda_Edd = 0.0304),
#: the corona-dominated points 0-3 by -8.0% to -14.2%.
#: multicolor is unaffected by #2733. The ADAF golden is re-recorded after #2883 (see below).
_GOLDEN_IDX = (0, 137, 500, 1001, 1500, 2002, 2500, 2999)
_GOLDEN = {
    # re-captured 2026-10-21: #2919 43020af08 converged corona log-log integral (was 2000-pt
    # trapezoid, 1.6e-5 off converged; now 8000-pt log-log, 1.2e-7 off). Cause attributed by
    # reverting only that hunk: the revert reproduces the pins above exactly, and origin/main
    # 5dde4ad11 gives the same values as the revert. Old -> new, relative: point 0 +6.35e-6,
    # point 1 +5.0e-6, point 2 +2.0e-6, point 3 +2.3e-7, points 4-7 below 2e-10, sum +5.2e-7.
    # Only the corona term is rescaled, so the shift is largest where the corona dominates
    # (point 0, the hard end) and vanishes where the disc does (points 4-7).
    # Re-captured for #3066: the warm zone is normalized on the template's own nodes, where the
    # trapezoid is exact (the old constant was 1.7e-6 to 1.9e-6 off a 4-million-node integral).
    # Sum +2.85e-7 relative; points 0-3, where the warm zone and corona contribute, move most.
    # Re-captured for #4518: isco_radius no longer takes 3 - Z_1 as a difference, which was
    # round-off at the spin floor of 1e-9 and put the innermost orbit 5.3e-10 off a 60-digit
    # evaluation (now 4.5e-17). Sum +1.2e-11 relative, points up to 1.5e-10. Putting only the old
    # isco_radius back reproduces the previous values to 1.3e-15.
    "kubota_done": {
        "sum": 3.3625671055650344e31,
        "pts": (
            9.686046847397823e26,
            1.7318772253932002e27,
            9.136699686623544e27,
            5.48580861142511e28,
            5.395391113794746e27,
            1.7696067332202275e26,
            5.027609223491556e24,
            1.3802924352171028e23,
        ),
    },
    # Re-captured for #3066: sigma_SB is pi times the Planck-integral constant, 3.3e-11 from the
    # tabulated value. Sum +8e-12 relative, points up to 6.5e-11.
    # Re-captured for #4518, the isco_radius change described above (1.7e-11 off at spin 0, now
    # exact): sum +5.5e-12 relative, points up to 6.5e-11; the old function reproduces the
    # previous values exactly.
    "multicolor": {
        "sum": 5.958577707839578e31,
        "pts": (
            1.4235669564918303e26,
            3.8925519393499366e27,
            6.189159407890879e28,
            5.657572510479231e28,
            4.875581548932757e27,
            1.566427664325909e26,
            4.4370088169219625e24,
            1.2175515723549671e23,
        ),
    },
    # re-recorded after #2883 (ADAF electron temperature and accretion rate from Mahadevan's full
    # energy balance), which moved T_e and mdot; old→new sum 4.6983704894797534e29 →
    # 3.5288250491902174e30 (x7.51). Cross-checked: T_e matches tests/_adaf_reference.py at the
    # clipped mdot_crit (0.0252) to 5.5e-11 relative.
    "adaf": {
        "sum": 3.5288250491902174e30,
        "pts": (
            7.285264141465997e25,
            9.17485539926163e25,
            1.6903294846688506e26,
            3.9287355631545565e26,
            9.100897765461202e26,
            2.1185886721672956e27,
            2.545108388734324e27,
            1.2294080340508839e27,
        ),
    },
}


def _x64(dtype):
    return jax.enable_x64(dtype == jnp.float64)


def _sed(name, ratio, log_lbol, dtype):
    """The model's L_nu on ``_WAVE`` at the given ratio and log L_bol, in ``dtype``."""
    if name == "kubota_done":
        from tengri.components.agn.disc import kubota_done_disc as model
    elif name == "multicolor":
        from tengri.components.agn.disc import multicolor_disc as model
    else:
        from tengri.components.agn.adaf import adaf_spectrum as model
    w = jnp.asarray(_WAVE, dtype=dtype)
    return model(
        w,
        agn_log_lbol=jnp.asarray(log_lbol, dtype=dtype),
        agn_lum_ratio=jnp.asarray(ratio, dtype=dtype),
        agn_log_mbh=jnp.asarray(_LOG_MBH, dtype=dtype),
    )


@pytest.mark.parametrize("dtype", _DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("name", _MODELS)
def test_sed_at_zero_ratio_is_exactly_zero(name, dtype):
    with _x64(dtype):
        sed = np.asarray(_sed(name, 0.0, _LOG_LBOL, dtype))
    assert sed.dtype == np.dtype(dtype)
    assert np.all(sed == 0.0), "SED at agn_lum_ratio = 0 must be exactly zero"


@pytest.mark.parametrize("dtype", _DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("name", _MODELS)
def test_gradient_at_zero_ratio_is_finite(name, dtype):
    def total(ratio, log_lbol):
        return jnp.sum(_sed(name, ratio, log_lbol, dtype))

    with _x64(dtype):
        g_ratio, g_lbol = jax.grad(total, argnums=(0, 1))(
            jnp.asarray(0.0, dtype=dtype), jnp.asarray(_LOG_LBOL, dtype=dtype)
        )
    assert np.isfinite(float(g_ratio)), f"d/d(agn_lum_ratio) at 0 is {float(g_ratio)}"
    assert float(g_ratio) != 0.0, "d/d(agn_lum_ratio) at 0 collapsed to zero"
    # grad-assert: finite-only — at ratio 0 the SED is identically zero for every log L_bol, so
    # d/d(agn_log_lbol) is exactly 0 by construction; the exact-zero check below pins that value.
    assert np.isfinite(float(g_lbol)), f"d/d(agn_log_lbol) at ratio 0 is {float(g_lbol)}"
    assert float(g_lbol) == 0.0, f"d/d(agn_log_lbol) at ratio 0 must be exactly 0, got {g_lbol}"


@pytest.mark.parametrize("dtype", _DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("name", _MODELS)
def test_ratio_derivative_at_zero_matches_finite_difference(name, dtype):
    def total(ratio):
        return jnp.sum(_sed(name, ratio, _LOG_LBOL, dtype))

    h = _STEP[dtype]
    with _x64(dtype):
        r0 = jnp.asarray(0.0, dtype=dtype)
        analytic = float(jax.grad(total)(r0))
        fd = (float(total(r0 + h)) - float(total(r0 - h))) / (2.0 * h)
        unit = float(jnp.sum(_sed(name, 1.0, _LOG_LBOL, dtype)))
    assert np.isfinite(analytic) and analytic != 0.0, f"analytic derivative is {analytic}"
    rtol = _FD_RTOL[dtype]
    assert abs(analytic - fd) <= rtol * abs(fd), (
        f"{name} {dtype.__name__}: analytic {analytic!r} vs central FD {fd!r} (h={h})"
    )
    # Linear in the ratio, so the derivative at 0 is the SED at unit ratio (the true value).
    assert abs(analytic - unit) <= rtol * abs(unit), (
        f"{name} {dtype.__name__}: derivative {analytic!r} vs SED at unit ratio {unit!r}"
    )


#: The float64 goldens hold to 1e-12 on every platform. The kubota_done warm zone reads the
#: nthcomp table, whose logarithm is taken in float64 and rounded once
#: (``tengri.utils.table_log.log_table_f32``); a float32 ``np.log`` there differed by 1 ulp on
#: Linux x86_64 in 131k of 6M entries and moved the corona-dominated points by up to 7.5e-8.
_GOLDEN_RTOL = 1e-12


@pytest.mark.parametrize("name", _MODELS)
def test_half_ratio_sed_matches_pre_change_golden_in_float64(name):
    with _x64(jnp.float64):
        sed = np.asarray(_sed(name, 0.5, _LOG_LBOL, jnp.float64))
    golden = _GOLDEN[name]
    np.testing.assert_allclose(
        sed[list(_GOLDEN_IDX)], np.asarray(golden["pts"]), rtol=_GOLDEN_RTOL, atol=0.0
    )
    np.testing.assert_allclose(float(sed.sum()), golden["sum"], rtol=_GOLDEN_RTOL, atol=0.0)


def test_adaf_sed_is_linear_in_ratio_in_float64():
    """``agn_lum_ratio`` is a pure linear factor of the ADAF SED (#2733, #2883).

    The golden above moves with the ADAF physics (T_e, mdot), so it cannot be what guards the
    ratio's role. This does: halving the ratio halves every point of the SED.
    """
    with _x64(jnp.float64):
        half = np.asarray(_sed("adaf", 0.5, _LOG_LBOL, jnp.float64))
        unit = np.asarray(_sed("adaf", 1.0, _LOG_LBOL, jnp.float64))
    np.testing.assert_allclose(half, 0.5 * unit, rtol=1e-12, atol=0.0)
