# SPDX-License-Identifier: BSD-3-Clause
r"""Regression: a declared prior may be wider than the grid consuming it (#1586).

A parameter carries two supports and only one is written down. The declaration
records a prior; a template-backed block also has an *implicit* support — the
axes of the grid it interpolates. ``create_slone_netzer_from_grid`` clips both
of its parameters onto those axes, so any value outside them collapses onto the
edge node.

The failure is invisible from the forward pass. There is no NaN, no warning and
no error: the SED is **bit-identical** across the excess, and because
``jnp.clip`` is flat outside its bounds the gradient there is **exactly** zero,
not merely small. A gradient-based fit initialized in that region gets no
signal and cannot move the parameter at all.

Measured against the shipped ``data/slone_netzer_disc_grid.h5``:

============= ======================= ====================== ======
parameter     declared prior          SN12 grid axis         live
============= ======================= ====================== ======
agn_log_mbh   ``Uniform(6.0, 10.0)``  ``[7.4, 9.8]``         60%
agn_log_ledd  ``Uniform(-2.0, 0.5)``  ``[-4.0, -1.9586]``    1.7%
============= ======================= ====================== ======

Both declared *defaults* — ``(7.0, -1.0)`` — are outside the grid, so both are
gradient-dead.

Why the fix is a composition-time check and not a narrower declaration:
``agn_log_mbh`` / ``agn_log_ledd`` are shared with the analytic disc models
(``kd18_disc_model``, ``adaf``, ``unified``, ``disc``), which have no grid and
legitimately want the wide physical support. Narrowing the shared declaration
would wrongly constrain them, and a ``ParamDeclaration.bound_check`` is global
to the declaration, so it cannot say "only when this block is selected". The
constraint belongs to the ``(block, parameter)`` pair, so ``Rule 9`` of
:func:`~tengri.components.agn.blocks.runner.validate_block_recipe` checks it.

Two existing guards miss this by construction, and neither is broken — the
question they answer is simply a different one:

* ``tools/check_param_defaults.py`` (#1564) compares a *default* against its
  *declared prior*. Here the default sits comfortably inside ``[6, 10]``; it is
  the prior itself that overruns the grid.
* ``tests/contract/test_agn_block_consumes.py`` perturbs every parameter across
  its prior to find inert ones, but it exempts ``slone_netzer`` and detects only
  *fully* inert parameters, not 98%-dead ones. (That exemption is justified in
  ``_consumes.py`` as "requires a data grid absent from CI" — but
  ``data/slone_netzer_disc_grid.h5`` is git-tracked, as are the ``cat3d_wind``
  and ``grahsp`` grids, so the stated reason no longer holds.)

The grid *is* shipped, so every test below runs in CI. The ``_sn12_grid`` skip
is a safety net for a stripped install, not the expected path — if these start
skipping, the data file has gone missing rather than the check being untested.
Rule 9's own logic is additionally driven with a synthetic support table so it
stays testable independently of any data file.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import pytest

from tengri.components import grid_support as grid_support_mod
from tengri.components.agn._params import PARAMS
from tengri.components.agn.blocks._grid_support import (
    block_grid_support,
    is_contained,
    live_fraction,
)
from tengri.components.agn.blocks.runner import validate_block_recipe

pytestmark = pytest.mark.regression_bug

#: Every non-disc selector off, so a recipe exercises the disc block alone.
_QUIET = {
    "agn_nlr_block": "none",
    "agn_blr_block": "none",
    "agn_feii_block": "none",
    "agn_torus_block": "none",
    "agn_attenuation_block": "none",
}

#: Substring unique to a Rule 9 message, used to separate it from Rules 2-7.
_RULE9 = "bit-identical to the edge node"


def _declared_prior(name: str) -> tuple[float, float]:
    """Read a declared prior's bounds from the registry, never hand-copied."""
    for decl in PARAMS:
        if decl.name == name:
            return decl.prior.bounds
    raise AssertionError(f"{name} is no longer declared in agn PARAMS")


def _rule9_issues(**kwargs) -> list[str]:
    """Return only the Rule 9 issues from one recipe validation."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        issues = validate_block_recipe(**{**_QUIET, **kwargs})
    return [i for i in issues if _RULE9 in i]


def _sn12_grid() -> dict[str, tuple[float, float]]:
    """The shipped grid's support, or skip if the data file is absent."""
    support = block_grid_support("disc", "slone_netzer")
    if not support:
        pytest.skip("slone_netzer grid not installed")
    return support


# --------------------------------------------------------------------------
# The containment arithmetic (no data file needed).
# --------------------------------------------------------------------------


def test_live_fraction_measures_the_overlap():
    """A half-overhanging prior is half live; a contained one is fully live."""
    assert live_fraction((0.0, 10.0), (0.0, 10.0)) == pytest.approx(1.0)
    assert live_fraction((0.0, 10.0), (5.0, 10.0)) == pytest.approx(0.5)
    assert live_fraction((2.0, 4.0), (0.0, 10.0)) == pytest.approx(1.0)
    # Entirely outside: every reachable value clips to one edge node.
    assert live_fraction((20.0, 30.0), (0.0, 10.0)) == 0.0
    # A fixed value is live only if it sits on the grid.
    assert live_fraction((5.0, 5.0), (0.0, 10.0)) == 1.0
    assert live_fraction((50.0, 50.0), (0.0, 10.0)) == 0.0
    # No finite grid can contain an unbounded prior.
    assert live_fraction((-jnp.inf, jnp.inf), (0.0, 10.0)) == 0.0


def test_containment_tolerates_a_hand_entered_bound():
    """A prior written to match the axis must not be reported as overrunning.

    The SN12 log_edd axis ends at -1.958607314841775. A prior hand-entered as
    -1.95860731 overhangs by ~5e-9 — unreachable by any fit. Comparing exactly
    flagged it and then printed a self-contradictory "0% of its range lies
    outside", which is what this guards against.
    """
    grid = (-4.0, -1.958607314841775)
    assert is_contained((-4.0, -1.95860731), grid)
    assert is_contained(grid, grid)
    # A real overrun is still caught: 0.5 dex past the top of a 2 dex axis.
    assert not is_contained((-4.0, -1.5), grid)


# --------------------------------------------------------------------------
# Rule 9, driven with a synthetic block so it gates without the data file.
# --------------------------------------------------------------------------


@pytest.fixture
def synthetic_grid_block(monkeypatch):
    """Give the analytic 'multicolor' disc a pretend grid support.

    Registers in the component-generic table, which is the single source every
    lookup consults; the AGN spelling ``('disc', 'multicolor')`` is just the
    dotted key with its ``agn.`` prefix stripped.
    """
    monkeypatch.setitem(
        grid_support_mod.GRID_SUPPORT,
        ("agn.disc", "multicolor"),
        lambda: {"agn_log_mbh": (7.4, 9.8)},
    )
    return ("disc", "multicolor")


def test_rule9_fires_when_a_prior_overruns_the_grid(synthetic_grid_block):
    """The whole point: an overrunning prior must stop being silent."""
    issues = _rule9_issues(
        agn_disc_block="multicolor",
        param_support={"agn_log_mbh": (6.0, 10.0)},
    )
    assert len(issues) == 1, issues
    message = issues[0]
    assert "agn_log_mbh" in message
    # The message must be actionable: it names the extent to narrow to...
    assert "[7.4, 9.8]" in message
    # ...and how much of the declared range is unreachable (40% here).
    assert "40%" in message


def test_rule9_warns_rather_than_only_returning(synthetic_grid_block):
    """Issues are also emitted as warnings, like every other recipe rule."""
    from tengri.components.agn.blocks.runner import RecipeWarning

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validate_block_recipe(
            agn_disc_block="multicolor",
            **_QUIET,
            param_support={"agn_log_mbh": (6.0, 10.0)},
        )
    assert any(
        issubclass(w.category, RecipeWarning) and _RULE9 in str(w.message) for w in caught
    ), [str(w.message) for w in caught]


def test_rule9_is_silent_when_the_prior_fits(synthetic_grid_block):
    """No warning when nothing can be clipped — or the rule is just noise."""
    assert (
        _rule9_issues(
            agn_disc_block="multicolor",
            param_support={"agn_log_mbh": (7.4, 9.8)},
        )
        == []
    )
    assert (
        _rule9_issues(
            agn_disc_block="multicolor",
            param_support={"agn_log_mbh": (8.0, 9.0)},
        )
        == []
    )


def test_rule9_reports_a_fully_inert_parameter_distinctly(synthetic_grid_block):
    """A prior wholly off-grid is inert, not merely truncated."""
    issues = _rule9_issues(
        agn_disc_block="multicolor",
        param_support={"agn_log_mbh": (10.5, 11.0)},
    )
    assert len(issues) == 1, issues
    assert "entirely inert" in issues[0]


def test_rule9_does_not_call_an_unbounded_prior_inert(synthetic_grid_block):
    """An untruncated Gaussian reports (-inf, inf) — its tails clip, but most
    of its mass may sit on the grid, so "entirely inert" would be false."""
    issues = _rule9_issues(
        agn_disc_block="multicolor",
        param_support={"agn_log_mbh": (-float("inf"), float("inf"))},
    )
    assert len(issues) == 1, issues
    assert "unbounded" in issues[0]
    assert "entirely inert" not in issues[0]
    # A percentage of an infinite support is not informative; do not quote one.
    assert "%" not in issues[0]


def test_rule9_catches_an_off_grid_fixed_value(synthetic_grid_block):
    """A pinned value outside the grid is clipped just as silently."""
    issues = _rule9_issues(
        agn_disc_block="multicolor",
        param_support={"agn_log_mbh": (7.0, 7.0)},
    )
    assert len(issues) == 1, issues
    assert "fixed value 7" in issues[0]


def test_a_block_with_no_grid_is_never_constrained():
    """The constraint from #1586: analytic discs keep the wide support.

    ``agn_log_mbh`` / ``agn_log_ledd`` are shared with grid-free models, so a
    wide prior on them is correct there and must not warn. This is why the
    check is scoped per block rather than narrowed on the declaration.
    """
    assert block_grid_support("disc", "multicolor") == {}
    assert (
        _rule9_issues(
            agn_disc_block="multicolor",
            param_support={
                "agn_log_mbh": _declared_prior("agn_log_mbh"),
                "agn_log_ledd": _declared_prior("agn_log_ledd"),
            },
        )
        == []
    )


def test_rule9_is_skipped_without_param_support(synthetic_grid_block):
    """Callers that pass no support get the old behavior, not a crash."""
    assert _rule9_issues(agn_disc_block="multicolor") == []
    assert _rule9_issues(agn_disc_block="multicolor", param_support={}) == []


# --------------------------------------------------------------------------
# The shipped grid (skipped when the data file is absent, e.g. in CI).
# --------------------------------------------------------------------------


def test_the_grid_support_is_read_from_the_file():
    """Bounds come from the axes, so they cannot go stale if it is rebuilt."""
    support = _sn12_grid()
    assert set(support) == {"agn_log_mbh", "agn_log_ledd"}
    for name, (lo, hi) in support.items():
        assert lo < hi, f"{name} axis is not ascending: {(lo, hi)}"


def test_the_declared_priors_overrun_the_shipped_grid():
    """The defect itself, stated against the live registry and live grid."""
    support = _sn12_grid()
    for name in ("agn_log_mbh", "agn_log_ledd"):
        declared = _declared_prior(name)
        assert not is_contained(declared, support[name]), (
            f"{name} is now contained in the grid — if the declaration was "
            "narrowed on purpose, this regression test should be updated"
        )
    # agn_log_ledd is the severe one: almost none of its prior is reachable.
    assert live_fraction(_declared_prior("agn_log_ledd"), support["agn_log_ledd"]) < 0.05


def test_composing_slone_netzer_with_its_declared_priors_warns():
    """End-to-end: the user-facing guarantee, with nothing hand-copied."""
    _sn12_grid()
    issues = _rule9_issues(
        agn_disc_block="slone_netzer",
        param_support={
            "agn_log_mbh": _declared_prior("agn_log_mbh"),
            "agn_log_ledd": _declared_prior("agn_log_ledd"),
        },
    )
    assert len(issues) == 2, issues
    assert any("agn_log_mbh" in i for i in issues)
    assert any("agn_log_ledd" in i for i in issues)


def test_the_block_pins_stay_on_grid():
    """#1578/#1586 pinned the block's own defaults on-grid; keep them there.

    Reverting either to the shared declared default (7.0 / -1.0) would put it
    back outside the axes, where it is clipped and gradient-dead. This fails
    the moment someone "tidies" the pins to match the declaration.
    """
    import inspect

    from tengri.components.agn.blocks.disc import slone_netzer_disc_block

    support = _sn12_grid()
    sig = inspect.signature(slone_netzer_disc_block)
    for name, (lo, hi) in support.items():
        pin = sig.parameters[name].default
        assert lo <= pin <= hi, (
            f"{name} block default {pin} is outside the SN12 grid [{lo}, {hi}] "
            "— it would be silently clipped and gradient-dead"
        )


def _rule9_warnings_from_parameters(**kwargs) -> list[str]:
    """Build a composable AGN Parameters and return its Rule 9 warnings."""
    from tengri.components.agn.blocks.runner import RecipeWarning
    from tengri.parameters.parameters import Parameters

    base = {"agn_model": "composable", **_QUIET}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Parameters(mean_sfh_type=["dpl", "field"], **base, **kwargs)
    return [
        str(w.message)
        for w in caught
        if issubclass(w.category, RecipeWarning) and _RULE9 in str(w.message)
    ]


def test_building_parameters_with_slone_netzer_warns():
    """The seam a user actually touches, not just the validator underneath.

    ``Parameters`` is what has to pass the active support down; a rule that
    only fires when called directly would be invisible in practice.
    """
    _sn12_grid()
    found = _rule9_warnings_from_parameters(agn_disc_block="slone_netzer")
    assert len(found) == 2, found
    assert any("agn_log_mbh" in m for m in found)
    assert any("agn_log_ledd" in m for m in found)


def test_building_parameters_with_on_grid_priors_is_silent():
    """Narrowing to the grid, as the warning advises, must silence it."""
    from tengri.parameters.priors import Fixed, Uniform

    support = _sn12_grid()
    assert (
        _rule9_warnings_from_parameters(
            agn_disc_block="slone_netzer",
            agn_log_mbh=Uniform(*support["agn_log_mbh"]),
            agn_log_ledd=Uniform(*support["agn_log_ledd"]),
        )
        == []
    )
    assert (
        _rule9_warnings_from_parameters(
            agn_disc_block="slone_netzer",
            agn_log_mbh=Fixed(8.6),
            agn_log_ledd=Fixed(-2.0),
        )
        == []
    )


def test_building_parameters_with_an_analytic_disc_is_silent():
    """No data file needed: an analytic disc has no grid to overrun."""
    assert _rule9_warnings_from_parameters(agn_disc_block="multicolor") == []


def test_the_forward_pass_is_bit_identical_across_the_dead_zone():
    """Why the warning is warranted: the excess does literally nothing.

    Bit-identical is a stronger probe than a tolerance comparison, and it
    *derives* the zero gradient rather than needing to measure it separately.
    """
    support = _sn12_grid()
    from tengri.components.agn.slone_netzer import slone_netzer_sed

    wave = jnp.logspace(2.5, 5.0, 400)
    edd_hi = support["agn_log_ledd"][1]
    reference = slone_netzer_sed(wave, agn_log_mbh=8.6, agn_log_ledd=edd_hi)
    for off_grid in (-1.5, -1.0, 0.0, 0.5):
        probe = slone_netzer_sed(wave, agn_log_mbh=8.6, agn_log_ledd=off_grid)
        assert jnp.array_equal(probe, reference), (
            f"agn_log_ledd={off_grid} is off-grid but no longer clips to the "
            "edge node — the premise of #1586 has changed"
        )


def test_the_gradient_is_exactly_zero_at_the_declared_defaults():
    """jnp.clip is flat outside its bounds: not small, exactly 0.0."""
    _sn12_grid()
    from tengri.components.agn.slone_netzer import slone_netzer_sed

    wave = jnp.logspace(2.5, 5.0, 400)

    def total(log_mbh, log_ledd):
        return jnp.sum(slone_netzer_sed(wave, agn_log_mbh=log_mbh, agn_log_ledd=log_ledd))

    grad = jax.grad(total, argnums=(0, 1))

    d_mbh, d_ledd = grad(7.0, -1.0)  # the declared defaults
    assert float(d_mbh) == 0.0, f"expected an exactly dead gradient, got {d_mbh}"
    assert float(d_ledd) == 0.0, f"expected an exactly dead gradient, got {d_ledd}"

    # Anti-vacuity: on-grid, the same gradient is emphatically alive, so the
    # zeros above are the clip and not a broken derivative.
    live_mbh, live_ledd = grad(8.6, -2.5)
    assert float(live_mbh) != 0.0
    assert jnp.all(jnp.isfinite(float(live_mbh))), (
        "`float(live_mbh)` is non-finite — non-zero is not enough, `nan != 0.0` is True "
        "and a NaN satisfies a non-zero assertion (#2178)"
    )
    assert float(live_ledd) != 0.0
    assert jnp.all(jnp.isfinite(float(live_ledd))), (
        "`float(live_ledd)` is non-finite — non-zero is not enough, `nan != 0.0` is True "
        "and a NaN satisfies a non-zero assertion (#2178)"
    )


# --------------------------------------------------------------------------
# Narrowing: the same mechanism, on the disc block that started all this.
# --------------------------------------------------------------------------


def _spec_with_disc(disc: str):
    """Composable AGN spec on ``disc``, everything freed, advisories muted."""
    from tengri.components.agn.blocks.runner import RecipeWarning
    from tengri.parameters import FREE, parse_groups

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RecipeWarning)
        return parse_groups(
            sfh={"type": "dpl"},
            agn={"type": "composable", "disc": {"type": disc}, "all_params": FREE},
            redshift=0.1,
        )


def test_log_mbh_is_narrowed_onto_the_sn12_grid():
    """40% of the declared range was inert; freeing it now yields only the grid.

    ``FREE`` asks for a parameter to be *sampled* and takes the range from the
    declaration, so intersecting with the grid delivers what was asked for. The
    declaration itself is untouched.
    """
    _sn12_grid()
    spec = _spec_with_disc("slone_netzer")
    assert spec._distributions["agn_log_mbh"].bounds == pytest.approx((7.4, 9.8))
    assert spec._group_provenance["agn_log_mbh"].endswith("_grid")


def test_log_ledd_free_resolves_to_the_grid_though_the_overlap_is_small():
    """A 1.7% overlap resolves to the grid, not declined (owner ruling 2026-10-14, #2626).

    ``Uniform(-2, 0.5)`` against a grid ending at -1.9586 used to retain 0.04 dex
    and be declined. The free prior now resolves to the backend's own support
    and carries the ``_grid`` tag, so ``summary()`` shows the resolution and no
    overhang remains to warn about.
    """
    _sn12_grid()
    spec = _spec_with_disc("slone_netzer")
    lo, hi = _sn12_grid()["agn_log_ledd"]
    assert spec._distributions["agn_log_ledd"].bounds == pytest.approx((lo, hi), abs=1e-6)
    assert spec._group_provenance["agn_log_ledd"].endswith("_grid")

    from tengri.parameters import FREE, parse_groups

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parse_groups(
            sfh={"type": "dpl"},
            agn={
                "type": "composable",
                "disc": {"type": "slone_netzer"},
                "all_params": FREE,
            },
            redshift=0.1,
        )
    messages = [str(w.message) for w in caught if "agn_log_ledd" in str(w.message)]
    assert messages == []


def test_narrowing_does_not_touch_a_grid_free_disc():
    """The declaration is shared; only the *selected* component constrains it.

    An analytic disc has no grid, so the same wildcard must leave the full
    physical range intact. Without keying on the selection, narrowing for one
    block would quietly constrain every model sharing the parameter -- the
    exact failure this module argues against.
    """
    spec = _spec_with_disc("multicolor")
    assert spec._distributions["agn_log_mbh"].bounds == pytest.approx((6.0, 10.0))
    assert not spec._group_provenance["agn_log_mbh"].endswith("_grid")


def test_slone_netzer_consumes_log_ledd_measured_inside_its_own_grid():
    """The block's Eddington ratio is live -- when measured on the grid.

    ``AGN_BLOCK_CONSUMES`` decides what a sub-block wildcard frees, so a name
    left out of the entry is fixed at its declared default rather than sampled.
    ``agn_log_ledd``'s declared default ``-1.0`` sits outside the SN12 axis
    ``[-4, -1.9586]`` and is clipped onto the edge node, where the gradient is
    exactly zero by construction -- the dead baseline this whole module is
    about. Measuring at prior points that fall *inside* the axis instead:

    ========== ==========================
    log_ledd   d(log sum L_lambda)/d
    ========== ==========================
    -1.0000    0.0        (clipped)
    -1.9586    0.0        (edge node)
    -2.0000    +5.93e-02
    -2.5000    +8.80e-01
    -3.5000    +1.19e-01
    ========== ==========================

    with a 754% relative SED change between -3.5 and -2.0. So the entry must
    list it, and this test measures the liveness rather than restating the
    table.
    """
    import jax
    import jax.numpy as jnp

    from tengri.components.agn.blocks._consumes import AGN_BLOCK_CONSUMES
    from tengri.components.agn.blocks.disc import slone_netzer_disc_block

    wave = jnp.geomspace(1e3, 1e6, 400)

    def obj(log_ledd):
        L = slone_netzer_disc_block(
            wave, agn_log_lbol=12.0, agn_log_mbh=8.6, agn_log_ledd=log_ledd
        )
        return jnp.log(jnp.sum(L))

    grads = [abs(float(jax.grad(obj)(x))) for x in (-2.0, -2.5, -3.0, -3.5)]
    assert min(grads) > 1e-3, grads

    assert "agn_log_ledd" in AGN_BLOCK_CONSUMES[("disc", "slone_netzer")]


# --------------------------------------------------------------------------
# #3470: the Kubota & Done composable disc overruns its nthcomp table.
# --------------------------------------------------------------------------


def test_kt_warm_is_narrowed_onto_the_nthcomp_table():
    """#3470 item 1: the declared prior U(0.1, 1.0) put 56 % of its width
    (0.5 of 0.9 keV) above the nthcomp kte_grid (0.05 to 0.5 keV), where the
    SED is constant and the gradient exactly zero."""
    spec = _spec_with_disc("kubota_done")
    assert spec._distributions["agn_kt_warm"].bounds == pytest.approx((0.05, 0.5), abs=1e-6)
    assert spec._group_provenance["agn_kt_warm"].endswith("_grid")


def test_kt_warm_support_is_read_from_the_table_file():
    """The support must track the shipped axis, not a hand-typed copy."""
    import h5py

    from tengri._data_setup import find_data

    path = find_data("nthcomp_templates.h5")
    if path is None:
        pytest.skip("nthcomp templates not installed")
    with h5py.File(path) as f:
        kte = f["kte_grid"][:]
    result = grid_support_mod.grid_support("agn.disc", "kubota_done")
    lo, hi = result["agn_kt_warm"]
    assert lo == pytest.approx(float(kte.min()))
    assert hi == pytest.approx(float(kte.max()))


def test_explicit_kt_warm_prior_above_the_table_is_refused():
    """An explicit U(0.1, 1.0) that overruns the grid must raise, not clip."""
    from tengri.config.exceptions import ParameterError
    from tengri.parameters import Uniform, parse_groups

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ParameterError, match="agn_kt_warm"):
            parse_groups(
                sfh={"type": "dpl"},
                agn={
                    "type": "composable",
                    "disc": {"type": "kubota_done", "agn_kt_warm": Uniform(0.1, 1.0)},
                },
                redshift=0.1,
            )


def test_kt_warm_gradient_is_live_inside_the_narrowed_prior_and_dead_above_it():
    """The mechanism of #3470 item 1: the SED stops responding above the table (0.5 keV)."""
    import numpy as np

    from tengri.components.agn.blocks.disc import kubota_done_disc_block

    wave = jnp.asarray(np.logspace(1.0, 5.0, 400))

    def objective(kt):
        disc = kubota_done_disc_block(
            wave, agn_log_lbol=12.0, agn_log_mbh=8.0, agn_log_ledd=-0.5, agn_kt_warm=kt
        )
        return jnp.log(jnp.sum(disc))

    spec = _spec_with_disc("kubota_done")
    lo, hi = spec._distributions["agn_kt_warm"].bounds
    for kt in (lo + 0.15, 0.5 * (lo + hi), hi - 0.05):
        assert abs(float(jax.grad(objective)(kt))) > 1e-3, kt
    assert float(jax.grad(objective)(hi + 0.2)) == 0.0
