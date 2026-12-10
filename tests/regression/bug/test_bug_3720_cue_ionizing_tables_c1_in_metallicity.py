# SPDX-License-Identifier: BSD-3-Clause
"""#3720: Cue's ionizing tables are read over metallicity by monotone PCHIP, C1 at SSP nodes.

The ionizing tables were bilinear in (log Z, log age), so the derivative in log Z jumped at
every SSP metallicity node and a fit could rest on one. The metallicity axis is now read by
the same node-exact monotone PCHIP as the stellar spectra (#3434); age stays linear.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tengri.components.nebular.ionizing_spectrum import (
    interpolate_ionizing_params,
    interpolate_ionizing_seglum,
)

pytestmark = pytest.mark.regression_bug

LG_MET = np.array([-1.5, -0.8, -0.2, 0.4, 1.1])
LOG_AGE = np.array([6.0, 7.0, 8.0, 9.0])
EPS = 1e-6
TOL_SLOPE = 1e-4


def _table(n_cols: int) -> np.ndarray:
    """Smooth, curved in log Z; a different positive scale per age row."""
    scale = np.array([1.0, 1.4, 0.8, 1.9])
    base = np.exp(-(LG_MET**2))[:, None, None] * (1.0 + 0.3 * np.arange(n_cols))
    return base * scale[None, :, None]


def _ionspec_inputs():
    ionspec = _table(7)
    logqion = _table(1)[..., 0] + 40.0
    return jnp.asarray(ionspec), jnp.asarray(logqion)


def _params_logqion(log_z, table_i, table_q, log_age):
    _, logqion = interpolate_ionizing_params(
        table_i, table_q, jnp.asarray(LG_MET), jnp.asarray(LOG_AGE), log_z, log_age
    )
    return logqion


def _seglum_component(log_z, table_s, log_age):
    return interpolate_ionizing_seglum(
        table_s, jnp.asarray(LG_MET), jnp.asarray(LOG_AGE), log_z, log_age
    )[0]


def _seglum_inputs():
    return jnp.asarray(_table(4))


def _interior_nodes():
    return LG_MET[1:-1]


def _pair(table_q, k, log_age):
    ia = int(np.clip(np.searchsorted(LOG_AGE, log_age) - 1, 0, LOG_AGE.size - 2))
    fa = (log_age - LOG_AGE[ia]) / (LOG_AGE[ia + 1] - LOG_AGE[ia])
    t = np.asarray(table_q)
    return (1 - fa) * t[k, ia] + fa * t[k, ia + 1]


def _pair_seg(table_s, k, log_age):
    ia = int(np.clip(np.searchsorted(LOG_AGE, log_age) - 1, 0, LOG_AGE.size - 2))
    fa = (log_age - LOG_AGE[ia]) / (LOG_AGE[ia + 1] - LOG_AGE[ia])
    t = np.asarray(table_s)[k, :, 0]
    return (1 - fa) * t[ia] + fa * t[ia + 1]


@pytest.mark.parametrize(
    "which",
    [
        "params",
        "seglum",
    ],
)
def test_a_derivative_in_log_z_is_continuous_at_nodes(which):
    table_i, table_q = _ionspec_inputs()
    table_s = _seglum_inputs()
    log_age = 7.5

    def fun(z):
        if which == "params":
            return _params_logqion(z, table_i, table_q, log_age)
        return _seglum_component(z, table_s, log_age)

    grad = jax.jit(jax.grad(fun))

    for node in _interior_nodes():
        left = float(grad(jnp.asarray(node - EPS)))
        right = float(grad(jnp.asarray(node + EPS)))
        # Relative to the slope, with an absolute floor of TOL_SLOPE: the table has a local
        # maximum at node -0.2 where the PCHIP slope is zero, so a relative test is undefined.
        assert abs(left - right) <= TOL_SLOPE * max(1.0, abs(left), abs(right)), (
            f"{which}: slope jump at node {node}: {left} vs {right}"
        )


@pytest.mark.parametrize("log_age", [6.0, 7.5, 9.0])
def test_b_node_exact_values(log_age):
    table_i, table_q = _ionspec_inputs()
    table_s = _seglum_inputs()
    for k, node in enumerate(LG_MET):
        ion, logq = interpolate_ionizing_params(
            table_i, table_q, jnp.asarray(LG_MET), jnp.asarray(LOG_AGE), node, log_age
        )
        seg = interpolate_ionizing_seglum(
            table_s, jnp.asarray(LG_MET), jnp.asarray(LOG_AGE), node, log_age
        )
        ref_i = np.asarray(table_i)[k]
        ref_q = np.asarray(table_q)[k]
        ref_s = np.asarray(table_s)[k]
        ia = int(np.clip(np.searchsorted(LOG_AGE, log_age) - 1, 0, LOG_AGE.size - 2))
        fa = (log_age - LOG_AGE[ia]) / (LOG_AGE[ia + 1] - LOG_AGE[ia])
        np.testing.assert_allclose(
            np.asarray(ion), (1 - fa) * ref_i[ia] + fa * ref_i[ia + 1], atol=1e-12
        )
        np.testing.assert_allclose(
            float(logq), (1 - fa) * ref_q[ia] + fa * ref_q[ia + 1], atol=1e-12
        )
        np.testing.assert_allclose(
            np.asarray(seg), (1 - fa) * ref_s[ia] + fa * ref_s[ia + 1], atol=1e-12
        )


def test_c_monotone_cell_does_not_overshoot():
    table_i, table_q = _ionspec_inputs()
    table_s = _seglum_inputs()
    log_age = 7.5
    lo_k, hi_k = 0, 1  # cell [-1.5, -0.8]; values rise from node 0 to node 1
    zs = np.linspace(LG_MET[lo_k], LG_MET[hi_k], 201)

    q_vals = np.array([float(_params_logqion(z, table_i, table_q, log_age)) for z in zs])
    q_lo, q_hi = _pair(table_q, lo_k, log_age), _pair(table_q, hi_k, log_age)
    assert q_lo < q_hi
    assert q_vals.min() >= q_lo - 1e-10
    assert q_vals.max() <= q_hi + 1e-10

    s_vals = np.array([float(_seglum_component(z, table_s, log_age)) for z in zs])
    s_lo, s_hi = _pair_seg(table_s, lo_k, log_age), _pair_seg(table_s, hi_k, log_age)
    assert s_lo < s_hi
    assert s_vals.min() >= s_lo - 1e-10
    assert s_vals.max() <= s_hi + 1e-10


@pytest.mark.parametrize("node", [-0.8, 0.4])
def test_d_age_axis_stays_linear_at_a_node(node):
    table_i, table_q = _ionspec_inputs()
    table_s = _seglum_inputs()
    k = int(np.argmin(np.abs(LG_MET - node)))
    _, logq = interpolate_ionizing_params(
        table_i, table_q, jnp.asarray(LG_MET), jnp.asarray(LOG_AGE), node, 7.4
    )
    fa = (7.4 - 7.0) / (8.0 - 7.0)
    expect_q = (1 - fa) * float(table_q[k, 1]) + fa * float(table_q[k, 2])
    assert float(logq) == pytest.approx(expect_q, abs=1e-12)
    seg = interpolate_ionizing_seglum(
        table_s, jnp.asarray(LG_MET), jnp.asarray(LOG_AGE), node, 7.4
    )
    expect_s = (1 - fa) * np.asarray(table_s)[k, 1] + fa * np.asarray(table_s)[k, 2]
    np.testing.assert_allclose(np.asarray(seg), expect_s, atol=1e-12)


class TestMetallicityReadRule:
    """#3560: the metallicity step is native-slope PCHIP, and a sentinel node cannot leak."""

    @staticmethod
    def _tables(bad_q=None, bad_shape=None):
        # n_met = 6 so the 4-node PCHIP stencil runs; the metallicity curvature is real.
        lgmet = jnp.array([-3.0, -2.5, -2.0, -1.5, -1.0, -0.5])
        log_age = jnp.array([6.0, 7.0, 8.0])
        z = lgmet[:, None, None]
        a = jnp.arange(3.0)[None, :, None]
        k = jnp.arange(1.0, 8.0)[None, None, :]
        ionspec = (jnp.sin(1.7 * z) + 2.0 + 0.1 * a) * k
        logqion = 44.0 + (z[:, :, 0] + 3.0) ** 2 + 0.2 * a[:, :, 0]
        if bad_q is not None:
            ionspec = ionspec.at[3].set(bad_shape)
            logqion = logqion.at[3].set(bad_q)
        return ionspec, logqion, lgmet, log_age

    def test_node_exact_and_between_nodes_differs_from_linear(self):
        from tengri.components.nebular.ionizing_spectrum import interpolate_ionizing_params

        ionspec, logqion, lgmet, log_age = self._tables()
        # Age 6.5 is midway between columns 0 and 1, so the age step is an exact average.
        _, q_node = interpolate_ionizing_params(ionspec, logqion, lgmet, log_age, -2.0, 6.5)
        assert float(q_node) == pytest.approx(
            float(0.5 * (logqion[2, 0] + logqion[2, 1])), rel=1e-12
        )

        _, q_mid = interpolate_ionizing_params(ionspec, logqion, lgmet, log_age, -2.25, 6.5)
        linear_mid = 0.5 * (
            0.5 * (logqion[1, 0] + logqion[1, 1]) + 0.5 * (logqion[2, 0] + logqion[2, 1])
        )
        assert abs(float(q_mid) - float(linear_mid)) > 1e-6

    @pytest.mark.parametrize("bad_q,bad_shape", [(jnp.nan, jnp.nan), (-99.0, 0.0)])
    def test_sentinel_in_stencil_reads_held_node(self, bad_q, bad_shape):
        """Node 3 (stencil end past cell [-2.5, -2.0]) is held to node 2, its nearest photon
        node (tie to the lower node). The read equals the read of the table with node 3 set
        to node 2, and is finite with a finite gradient."""
        from tengri.components.nebular.ionizing_spectrum import interpolate_ionizing_params

        ionspec, logqion, lgmet, log_age = self._tables(bad_q, bad_shape)
        clean_ion, clean_q, _, _ = self._tables()
        held_ion = clean_ion.at[3].set(clean_ion[2])
        held_q = clean_q.at[3].set(clean_q[2])

        def read_q(z):
            return interpolate_ionizing_params(ionspec, logqion, lgmet, log_age, z, 6.5)[1]

        def read_held(z):
            return interpolate_ionizing_params(held_ion, held_q, lgmet, log_age, z, 6.5)[1]

        q = read_q(-2.25)
        assert np.isfinite(float(q))
        assert float(q) == pytest.approx(float(read_held(-2.25)), rel=1e-12)
        assert np.isfinite(float(jax.grad(read_q)(-2.25)))

    def test_sentinel_at_lower_bracket_reads_held_node(self):
        """Node 3 is the lower bracket of cell [3, 4] and node 4 is real: node 3 is held to
        node 2 (tie, lower). The read must equal the held-table read, finite, finite grad."""
        from tengri.components.nebular.ionizing_spectrum import interpolate_ionizing_params

        ionspec, logqion, lgmet, log_age = self._tables(-99.0, 0.0)
        clean_ion, clean_q, _, _ = self._tables()
        held_ion = clean_ion.at[3].set(clean_ion[2])
        held_q = clean_q.at[3].set(clean_q[2])

        def read_q(z):
            return interpolate_ionizing_params(ionspec, logqion, lgmet, log_age, z, 6.5)[1]

        q = read_q(-1.25)
        held = interpolate_ionizing_params(held_ion, held_q, lgmet, log_age, -1.25, 6.5)[1]
        assert np.isfinite(float(q))
        assert float(q) == pytest.approx(float(held), rel=1e-12)
        assert np.isfinite(float(jax.grad(read_q)(-1.25)))

    def test_real_table_stencil_sentinel_reads_held_table(self, ssp_data_fsps):
        """Shipped table, met cell 11, age node 72: row 13 is a no-photon node at the stencil
        end, not a bracket. The read must equal the read of the table with row 13 held to
        row 12 at that age, finite, with a finite gradient."""
        import os

        from tengri.components.nebular.cue import CueBackend
        from tengri.components.nebular.ionizing_spectrum import interpolate_ionizing_params

        if not os.path.exists("data/cue_weights.npz"):
            pytest.skip("Cue weights not found")
        backend = CueBackend("data/cue_weights.npz", ssp_data=ssp_data_fsps)
        lgmet = backend._ssp_lgmet
        log_age = backend._ssp_log_age_yr
        q_tab = backend._logqion_table
        ion_tab = backend._ionspec_table
        iz, node = 11, 72
        assert float(q_tab[13, node]) <= -99.0
        assert float(q_tab[11, node]) > -99.0 and float(q_tab[12, node]) > -99.0

        log_z = 0.5 * (float(lgmet[iz]) + float(lgmet[iz + 1]))
        log_age_node = float(log_age[node])
        held_q = q_tab.at[13, node].set(q_tab[12, node])
        held_ion = ion_tab.at[13, node].set(ion_tab[12, node])

        def read_q(z):
            return interpolate_ionizing_params(ion_tab, q_tab, lgmet, log_age, z, log_age_node)[1]

        q = read_q(log_z)
        held = interpolate_ionizing_params(held_ion, held_q, lgmet, log_age, log_z, log_age_node)
        assert np.isfinite(float(q))
        assert float(q) == pytest.approx(float(held[1]), rel=1e-12)
        assert np.isfinite(float(jax.grad(read_q)(log_z)))

    def test_real_table_upper_bracket_sentinel_reads_held_node(self, ssp_data_fsps):
        """Shipped table, met cell 12, age node 72: node 13 (upper bracket) is no-photon and
        is held to node 12, so the read is flat at node 12's value (24.88), not -37.06."""
        import os

        from tengri.components.nebular.cue import CueBackend
        from tengri.components.nebular.ionizing_spectrum import interpolate_ionizing_params

        if not os.path.exists("data/cue_weights.npz"):
            pytest.skip("Cue weights not found")
        backend = CueBackend("data/cue_weights.npz", ssp_data=ssp_data_fsps)
        lgmet = backend._ssp_lgmet
        log_age = backend._ssp_log_age_yr
        q_tab = backend._logqion_table
        ion_tab = backend._ionspec_table
        iz, node = 12, 72
        assert float(q_tab[13, node]) <= -99.0

        log_z = 0.5 * (float(lgmet[iz]) + float(lgmet[iz + 1]))

        def read_q(z):
            return interpolate_ionizing_params(
                ion_tab, q_tab, lgmet, log_age, z, float(log_age[node])
            )[1]

        q = read_q(log_z)
        assert np.isfinite(float(q))
        assert float(q) == pytest.approx(float(q_tab[iz, node]), rel=1e-12)
        assert np.isfinite(float(jax.grad(read_q)(log_z)))

    def test_real_table_lower_bracket_sentinel_reads_held_node(self, ssp_data_fsps):
        """Shipped table, met cell 13, age node 72: both brackets (13, 14) are no-photon. Both
        are held to node 12 (the nearest photon node), so the read is node 12's value."""
        import os

        from tengri.components.nebular.cue import CueBackend
        from tengri.components.nebular.ionizing_spectrum import interpolate_ionizing_params

        if not os.path.exists("data/cue_weights.npz"):
            pytest.skip("Cue weights not found")
        backend = CueBackend("data/cue_weights.npz", ssp_data=ssp_data_fsps)
        lgmet = backend._ssp_lgmet
        log_age = backend._ssp_log_age_yr
        q_tab = backend._logqion_table
        ion_tab = backend._ionspec_table
        iz, node = 13, 72
        assert float(q_tab[iz, node]) <= -99.0 and float(q_tab[iz + 1, node]) <= -99.0

        log_z = 0.5 * (float(lgmet[iz]) + float(lgmet[iz + 1]))

        def read_q(z):
            return interpolate_ionizing_params(
                ion_tab, q_tab, lgmet, log_age, z, float(log_age[node])
            )[1]

        q = read_q(log_z)
        assert np.isfinite(float(q))
        assert float(q) == pytest.approx(float(q_tab[12, node]), rel=1e-12)
        assert np.isfinite(float(jax.grad(read_q)(log_z)))


def test_e_seglum_sentinel_node_does_not_drag_the_read():
    table_s = np.asarray(_seglum_inputs()).copy()
    bad = table_s.copy()
    bad[2, 1, :] = -99.0  # no-photon node at age row 1, between real nodes 1 and 3
    held = table_s.copy()
    held[2, 1, :] = held[1, 1, :]  # nearest photon node, ties to the lower node
    for z in (-0.5, -0.1):
        got = np.asarray(
            interpolate_ionizing_seglum(
                jnp.asarray(bad), jnp.asarray(LG_MET), jnp.asarray(LOG_AGE), z, 7.5
            )
        )
        ref = np.asarray(
            interpolate_ionizing_seglum(
                jnp.asarray(held), jnp.asarray(LG_MET), jnp.asarray(LOG_AGE), z, 7.5
            )
        )
        assert np.all(np.isfinite(got))
        assert np.all(got > -99.0)
        np.testing.assert_allclose(got, ref, rtol=1e-12)
