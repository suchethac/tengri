# SPDX-License-Identifier: BSD-3-Clause
"""A user ``~/.tengri/defaults.toml`` overlays the packaged defaults (#3647).

A user file that sets only some keys keeps every other packaged value. A file
with only ``[from_config]`` keeps the packaged ``[inference]`` table, and a
user ``[inference]`` key overrides just that key.
"""

from __future__ import annotations

import tomllib

import pytest

from tengri.parameters import defaults

pytestmark = [pytest.mark.contract]

_PACKAGED = tomllib.loads(defaults._PACKAGE_DEFAULTS.read_text(encoding="utf-8"))
_PACKAGED_INFERENCE = _PACKAGED["inference"]
_PACKAGED_METHODS = sorted(k for k, v in _PACKAGED_INFERENCE.items() if isinstance(v, dict))


def _set_user_file(tmp_path, monkeypatch, text: str):
    path = tmp_path / "defaults.toml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(defaults, "_USER_DEFAULTS", path)
    return path


def test_from_config_only_file_keeps_packaged_inference(tmp_path, monkeypatch):
    _set_user_file(tmp_path, monkeypatch, '[from_config]\nsfh = "dpl"\n')

    assert defaults.get_from_config_defaults()["sfh"] == "dpl"
    inference = defaults.get_inference_defaults()
    assert inference["method"] == "auto"
    assert inference["mcmc_auto_d"] == 20
    assert defaults.get_mcmc_auto_d() == 20


@pytest.mark.parametrize("method", _PACKAGED_METHODS)
def test_from_config_only_file_keeps_every_method_table(tmp_path, monkeypatch, method):
    _set_user_file(tmp_path, monkeypatch, '[from_config]\nsfh = "dpl"\n')

    assert defaults.get_inference_defaults(method) == _PACKAGED_INFERENCE[method]


def test_user_inference_key_overrides_only_that_key(tmp_path, monkeypatch):
    _set_user_file(tmp_path, monkeypatch, "[inference]\nmcmc_auto_d = 5\n")

    assert defaults.get_mcmc_auto_d() == 5
    assert defaults.get_inference_defaults()["method"] == "auto"
    assert defaults.get_inference_defaults("vi") == _PACKAGED_INFERENCE["vi"]


def test_user_nested_key_overrides_only_that_key(tmp_path, monkeypatch):
    _set_user_file(tmp_path, monkeypatch, "[inference.vi]\nn_iterations = 3\n")

    expected = {**_PACKAGED_INFERENCE["vi"], "n_iterations": 3}
    assert defaults.get_inference_defaults("vi") == expected
    assert defaults.get_mcmc_auto_d() == 20
