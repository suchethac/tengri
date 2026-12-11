Fixed
- **The spatial test dummy describes itself, so the menu row is not blank.** `_DummyProfile` in the spatial-model contract test had no docstring, so when it ran in the same process as the menu contract test, `list_spatial_models()` advertised `dummy_profile` with an empty description. The class now carries a one-line docstring. Test-only; no library behaviour changes.
