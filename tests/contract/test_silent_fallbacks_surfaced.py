# SPDX-License-Identifier: BSD-3-Clause
"""Silent fallbacks that must announce themselves.

Two places used to substitute a value without telling the caller:

1. ``parameters/defaults.py``: a malformed ``~/.tengri/defaults.toml`` fell
   back to a hand-written copy of the packaged defaults, which had drifted
   (``sfh = "tsnorm"`` against the packaged ``"dense_basis"``).
2. ``parameters/parameters.py``: a free ``sfh_field_*`` prior was dropped
   silently when the field was switched off (``stochastic=False``).
"""

from __future__ import annotations

import warnings

import pytest

from tengri import Fixed, Parameters, Uniform
from tengri.parameters import defaults

pytestmark = [pytest.mark.contract]


def _write_malformed_user_toml(tmp_path, monkeypatch):
    user_path = tmp_path / "defaults.toml"
    user_path.write_text('[inference\nmethod = "vi"\n', encoding="utf-8")
    monkeypatch.setattr(defaults, "_USER_DEFAULTS", user_path)
    return user_path


def test_malformed_user_defaults_warn_and_use_packaged_values(tmp_path, monkeypatch):
    user_path = _write_malformed_user_toml(tmp_path, monkeypatch)

    with pytest.warns(UserWarning, match=str(user_path)) as record:
        inference = defaults.get_inference_defaults()

    assert inference["mcmc_auto_d"] == 20
    assert any(str(user_path) in str(w.message) for w in record)


def test_malformed_user_defaults_load_packaged_tree(tmp_path, monkeypatch):
    _write_malformed_user_toml(tmp_path, monkeypatch)

    with pytest.warns(UserWarning):
        raw = defaults.load_defaults()

    assert raw["inference"]["mcmc_auto_d"] == 20  # the packaged tree still loads


def test_empty_optional_dust_defaults_resolve_to_none(tmp_path, monkeypatch):
    """User overrides retain the documented empty-string sentinel for optional dust fields."""
    user = tmp_path / "defaults.toml"
    user.write_text('[dust]\nlaw_diff = ""\nemission = ""\n')
    monkeypatch.setattr(defaults, "_USER_DEFAULTS", user)

    raw = defaults.load_defaults()

    assert raw["dust"]["law_diff"] is None
    assert raw["dust"]["emission"] is None


def test_dropped_free_sfh_field_prior_warns():
    with pytest.warns(UserWarning, match="sfh_field_psd_sigma"):
        Parameters(
            mean_sfh_type="dpl",
            stochastic=False,
            sfh_field_psd_sigma=Uniform(0.1, 1.0),
        )


def test_dropped_fixed_sfh_field_value_is_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        Parameters(
            mean_sfh_type="dpl",
            stochastic=False,
            sfh_field_psd_sigma=Fixed(0.5),
            sfh_field_psd_tau_myr=50.0,
        )
