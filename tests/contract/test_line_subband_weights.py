# SPDX-License-Identifier: BSD-3-Clause
import numpy as np
import pytest

from tengri.utils.band_projection import delta_line_matrix, line_subband_weights
from tengri.utils.filter_convention import FilterConvention
from tests.contract.test_band_table_adapters import _padded_filters

pytestmark = pytest.mark.contract


def _gaussian_line_subband_ref(lam0, sigma_kms, z, fw, ft, e_lo, e_hi, *, energy=False):
    fw, ft = np.asarray(fw, dtype=np.float64), np.asarray(ft, dtype=np.float64)
    weight = (lambda x: x**-2.0) if energy else (lambda x: 1.0 / x)
    den = np.trapezoid(ft * weight(fw), fw)
    centre = np.log((1.0 + z) * lam0)
    s = sigma_kms / 299792.458
    n_pts = 400001
    if any(np.abs(np.exp(centre) - e) < 2 * s * np.exp(centre) for e in (e_lo, e_hi)):
        n_pts = 4000001
    u = np.linspace(centre - 12 * s, centre + 12 * s, n_pts)
    x = np.exp(u)
    gauss = np.exp(-0.5 * ((u - centre) / s) ** 2) / (s * np.sqrt(2.0 * np.pi))
    trans = np.interp(x, fw, ft, left=0.0, right=0.0)
    trans = np.where((x >= e_lo) & (x <= e_hi), trans, 0.0)
    return np.trapezoid(gauss * (x / (1.0 + z)) / 2.99792458e18 * trans * weight(x) * x, u) / den


def test_line_subband_weights_sum():
    fw_all, ft_all = _padded_filters()
    fw = [fw_all[0], fw_all[2], fw_all[4]]
    ft = [ft_all[0], ft_all[2], ft_all[4]]
    fw_hat = np.linspace(10000.0, 10100.0, 100)
    ft_hat = np.ones_like(fw_hat)
    fw.append(fw_hat)
    ft.append(ft_hat)
    filters = (fw, ft)
    wave_rest = np.linspace(1000.0, 20000.0, 1000)
    n_subbands = 4
    sigma_kms = 100.0

    for convention in (FilterConvention.BESSELL, FilterConvention.ENERGY):
        for z in (0.0, 0.15):
            line_waves = np.array([3500.0 / (1 + z), 10000.0 / (1 + z), 500.0, 20000.0])
            sub_weights = line_subband_weights(
                line_waves, filters, convention, z, wave_rest, n_subbands, sigma_kms=sigma_kms
            )
            total_weights = np.sum(sub_weights, axis=-1)
            expected_total = delta_line_matrix(
                line_waves, filters[0], filters[1], z, convention, sigma_kms=sigma_kms
            )
            np.testing.assert_allclose(total_weights, expected_total, rtol=1e-12, atol=0.0)


def test_line_subband_weights_chunks():
    fw_all, ft_all = _padded_filters()
    fw = [fw_all[0], fw_all[2], fw_all[4]]
    ft = [ft_all[0], ft_all[2], ft_all[4]]
    fw_hat = np.linspace(10000.0, 10100.0, 100)
    ft_hat = np.ones_like(fw_hat)
    fw.append(fw_hat)
    ft.append(ft_hat)
    filters = (fw, ft)
    wave_rest = np.linspace(1000.0, 20000.0, 1000)
    n_subbands = 4
    sigma_kms = 100.0

    for convention in (FilterConvention.BESSELL, FilterConvention.ENERGY):
        for z in (0.0, 0.15):
            line_waves = np.array([3500.0 / (1 + z), 10000.0 / (1 + z), 500.0, 20000.0])
            sub_weights = line_subband_weights(
                line_waves, filters, convention, z, wave_rest, n_subbands, sigma_kms=sigma_kms
            )

            l_idx = 0
            f_idx = 0
            from tengri.utils.grid_interp import (
                _filter_weight_np,
                filter_support_slice,
                subband_edges,
            )

            grid = np.sort(np.concatenate([wave_rest * (1.0 + z), filters[0][f_idx]]))
            lo, hi = filter_support_slice(grid, filters[0][f_idx])
            grid = grid[lo:hi]
            trans_on_grid = np.interp(
                grid, filters[0][f_idx], filters[1][f_idx], left=0.0, right=0.0
            )
            tw_grid = trans_on_grid * _filter_weight_np(grid, convention)
            edges = subband_edges(grid, tw_grid, n_subbands)

            for k in range(n_subbands):
                e_lo, e_hi = edges[k], edges[k + 1]
                ref = _gaussian_line_subband_ref(
                    line_waves[l_idx],
                    sigma_kms,
                    z,
                    filters[0][f_idx],
                    filters[1][f_idx],
                    e_lo,
                    e_hi,
                    energy=(convention == FilterConvention.ENERGY),
                )
                np.testing.assert_allclose(
                    sub_weights[l_idx, f_idx, k], ref, rtol=1e-8, atol=1e-20
                )
