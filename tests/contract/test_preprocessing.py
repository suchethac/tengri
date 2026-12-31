# SPDX-License-Identifier: BSD-3-Clause
"""Unit tests for preprocessing module."""

from __future__ import annotations

import chex
import numpy as np
import pytest

from tengri.preprocessing.upper_limits import (
    detect_upper_limits,
    sigma_upper_limit_from_flux,
)
from tengri.preprocessing.zeropoints import (
    ZeropointEntry,
    apply_zeropoints,
)

pytestmark = pytest.mark.contract


class TestZeropointEntry:
    """Tests for ZeropointEntry dataclass."""

    def test_zeropoint_entry_frozen(self):
        """Verify ZeropointEntry is immutable."""
        entry = ZeropointEntry(
            survey="JADES",
            release="DR5",
            filter_name="F150W",
            mag_offset=0.1,
        )
        # Attempt to mutate should raise FrozenInstanceError (or AttributeError)
        with pytest.raises((AttributeError, TypeError)):
            entry.mag_offset = 0.2

    def test_zeropoint_entry_defaults(self):
        """Verify default values are correct."""
        entry = ZeropointEntry(
            survey="JADES",
            release="DR5",
            filter_name="F150W",
        )
        assert entry.mag_offset == 0.0
        assert entry.fractional_sys_err == 0.0
        assert entry.source == ""

    def test_zeropoint_entry_with_all_fields(self):
        """Verify all fields can be set."""
        entry = ZeropointEntry(
            survey="CEERS",
            release="v1",
            filter_name="F277W",
            mag_offset=0.05,
            fractional_sys_err=0.03,
            source="test source",
        )
        assert entry.survey == "CEERS"
        assert entry.release == "v1"
        assert entry.filter_name == "F277W"
        assert entry.mag_offset == 0.05
        assert entry.fractional_sys_err == 0.03
        assert entry.source == "test source"


class TestZeropointTableRemoved:
    """tengri ships no zero-point table: the lookup and the table raise, no alias."""

    @pytest.mark.parametrize("name", ["lookup_zeropoints", "ZEROPOINT_REGISTRY"])
    def test_attribute_access_raises_naming_the_replacement(self, name):
        """The removed names raise and point at user-built entries."""
        from tengri import preprocessing

        assert name not in preprocessing.__all__
        with pytest.raises(AttributeError, match="apply_zeropoints"):
            getattr(preprocessing, name)


class TestApplyZeropoints:
    """Tests for apply_zeropoints function."""

    def test_apply_zeropoints_shape_preserved(self):
        """Verify flux and error arrays keep their shape."""
        entries = [
            ZeropointEntry(
                survey="TEST",
                release="v1",
                filter_name="F150W",
                mag_offset=0.1,
                fractional_sys_err=0.0,
                source="test",
            ),
            ZeropointEntry(
                survey="TEST",
                release="v1",
                filter_name="F277W",
                mag_offset=0.05,
                fractional_sys_err=0.0,
                source="test",
            ),
        ]
        flux = np.array([[100.0, 50.0], [200.0, 75.0]])
        err = np.array([[5.0, 3.0], [10.0, 4.0]])

        flux_c, err_c = apply_zeropoints(flux, err, entries)

        factor_150 = 10.0 ** (-0.4 * 0.1)
        factor_277 = 10.0 ** (-0.4 * 0.05)
        factors = np.array([factor_150, factor_277])
        np.testing.assert_allclose(flux_c, flux * factors)
        np.testing.assert_allclose(err_c, err * factors)

        chex.assert_equal_shape([flux_c, flux])
        chex.assert_equal_shape([err_c, err])

    def test_apply_zeropoints_zero_offset_unchanged(self):
        """Verify zero offset and zero sys err leave values unchanged."""
        entry = ZeropointEntry(
            survey="TEST",
            release="v1",
            filter_name="F150W",
            mag_offset=0.0,
            fractional_sys_err=0.0,
            source="test",
        )
        flux = np.array([100.0])
        err = np.array([5.0])

        flux_c, err_c = apply_zeropoints(flux, err, [entry])

        np.testing.assert_array_almost_equal(flux_c, flux)
        np.testing.assert_array_almost_equal(err_c, err)

    def test_apply_zeropoints_adds_floor(self):
        """Verify fractional_sys_err increases errors."""
        entry = ZeropointEntry(
            survey="TEST",
            release="v1",
            filter_name="F150W",
            mag_offset=0.0,
            fractional_sys_err=0.1,
            source="test",
        )
        flux = np.array([100.0])
        err = np.array([1.0])

        _, err_c = apply_zeropoints(flux, err, [entry])

        # err_corrected = sqrt(1.0^2 + (0.1 * 100.0)^2) = sqrt(1 + 100) ~ 10.05
        expected_err = np.sqrt(1.0 + 10.0**2)
        np.testing.assert_almost_equal(err_c[0], expected_err)

    def test_apply_zeropoints_mag_offset(self):
        """Verify magnitude offset is applied correctly."""
        # mag_offset = 0.1 multiplies flux and error by 10^(-0.4 * 0.1)
        entry = ZeropointEntry(
            survey="TEST",
            release="v1",
            filter_name="F150W",
            mag_offset=0.1,
            fractional_sys_err=0.0,
            source="test",
        )
        flux = np.array([100.0])
        err = np.array([5.0])

        flux_c, err_c = apply_zeropoints(flux, err, [entry])

        mag_factor = 10.0 ** (-0.4 * 0.1)
        expected_flux = 100.0 * mag_factor
        expected_err = 5.0 * mag_factor

        np.testing.assert_almost_equal(flux_c[0], expected_flux)
        np.testing.assert_almost_equal(err_c[0], expected_err)

    def test_apply_zeropoints_wrong_count_raises(self):
        """Verify ValueError if number of entries doesn't match filters."""
        entries = [
            ZeropointEntry(
                survey="TEST",
                release="v1",
                filter_name="F150W",
                source="test",
            )
        ]
        flux = np.array([100.0, 50.0])  # 2 filters, 1 entry
        err = np.array([5.0, 3.0])

        with pytest.raises(ValueError):
            apply_zeropoints(flux, err, entries)


class TestAddSystematicFloorRemoved:
    """D8 B2: the pre-fit floor utility is retired; the name raises, no alias."""

    def test_attribute_access_raises_naming_the_replacement(self):
        """tengri.preprocessing.add_systematic_floor raises, naming NoiseModel."""
        from tengri import preprocessing

        with pytest.raises(AttributeError) as excinfo:
            _ = preprocessing.add_systematic_floor
        msg = str(excinfo.value)
        assert "NoiseModel(noise_frac_cal=f, scale='observed')" in msg

    def test_error_floor_module_is_gone(self):
        """The old import path no longer resolves."""
        with pytest.raises(ModuleNotFoundError):
            import tengri.preprocessing.error_floor  # noqa: F401

    def test_star_import_does_not_bind_the_name(self):
        """The name is out of ``__all__``, so a star import never binds it."""
        from tengri import preprocessing

        assert "add_systematic_floor" not in preprocessing.__all__


class TestDetectUpperLimits:
    """Tests for detect_upper_limits function."""

    def test_detect_upper_limits_basic(self):
        """Verify upper limits are detected below threshold."""
        flux = np.array([10.0, 0.5, 100.0])
        err = np.array([2.0, 1.0, 5.0])
        sn_threshold = 2.0

        mask = detect_upper_limits(flux, err, sn_threshold=sn_threshold)

        # S/N: [5.0, 0.5, 20.0]
        # Below 2.0: [False, True, False]
        expected = np.array([False, True, False])
        np.testing.assert_array_equal(mask, expected)

    def test_detect_upper_limits_default_threshold(self):
        """Verify default threshold is 1.0."""
        flux = np.array([1.5, 0.5, 100.0])
        err = np.array([1.0, 1.0, 5.0])

        mask = detect_upper_limits(flux, err)

        # S/N: [1.5, 0.5, 20.0], threshold 1.0
        # Below 1.0: [False, True, False]
        expected = np.array([False, True, False])
        np.testing.assert_array_equal(mask, expected)

    def test_detect_upper_limits_negative_flux(self):
        """Verify absolute value is used for flux."""
        flux = np.array([-10.0, 10.0])
        err = np.array([2.0, 2.0])

        mask = detect_upper_limits(flux, err, sn_threshold=3.0)

        # S/N: [5.0, 5.0], threshold 3.0
        # Both above threshold: [False, False]
        expected = np.array([False, False])
        np.testing.assert_array_equal(mask, expected)

    def test_detect_upper_limits_zero_error(self):
        """A zero error is never flagged as an upper limit."""
        # Zero error has no finite S/N: never an upper limit, but invalid data to mask.
        flux = np.array([10.0, 0.0, 100.0])
        err = np.array([0.0, 0.0, 5.0])

        mask = detect_upper_limits(flux, err, sn_threshold=2.0)

        np.testing.assert_array_equal(mask, [False, False, False])

    def test_detect_upper_limits_integer_input_matches_float(self):
        """Integer flux and error arrays give the same mask as float arrays."""
        flux_int = np.array([10, 1])
        err_int = np.array([2, 2])

        mask_int = detect_upper_limits(flux_int, err_int, sn_threshold=2.0)
        mask_float = detect_upper_limits(
            flux_int.astype(float), err_int.astype(float), sn_threshold=2.0
        )

        np.testing.assert_array_equal(mask_int, mask_float)
        np.testing.assert_array_equal(mask_int, [False, True])


class TestSigmaUpperLimit:
    """Tests for sigma_upper_limit_from_flux function."""

    def test_sigma_upper_limit_scales_with_nsigma(self):
        """Verify upper limit scales with n_sigma."""
        err = np.array([1.0, 2.0, 0.5])

        ul_1 = sigma_upper_limit_from_flux(err, n_sigma=1.0)
        ul_3 = sigma_upper_limit_from_flux(err, n_sigma=3.0)

        np.testing.assert_array_almost_equal(ul_1, err)
        np.testing.assert_array_almost_equal(ul_3, 3.0 * err)

    def test_sigma_upper_limit_default_nsigma(self):
        """Verify default n_sigma is 3.0."""
        err = np.array([1.0, 2.0])

        ul = sigma_upper_limit_from_flux(err)

        expected = 3.0 * err
        np.testing.assert_array_almost_equal(ul, expected)

    def test_sigma_upper_limit_array_shape(self):
        """Verify output shape matches input shape."""
        err_1d = np.array([1.0, 2.0, 3.0])
        ul_1d = sigma_upper_limit_from_flux(err_1d)
        chex.assert_equal_shape([ul_1d, err_1d])
        err_2d = np.array([[1.0, 2.0], [3.0, 4.0]])
        ul_2d = sigma_upper_limit_from_flux(err_2d)
        chex.assert_equal_shape([ul_2d, err_2d])

    def test_sigma_upper_limit_zero_error(self):
        """Verify zero error produces zero upper limit."""
        err = np.array([0.0, 1.0, 0.0])

        ul = sigma_upper_limit_from_flux(err, n_sigma=3.0)

        expected = np.array([0.0, 3.0, 0.0])
        np.testing.assert_array_almost_equal(ul, expected)
