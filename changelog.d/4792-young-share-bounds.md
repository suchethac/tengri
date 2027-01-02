Fixed
- `two_component_dust`, `two_component_dust_separable` and `two_component_dust_fast` raise a `ValueError` when `younger_fraction` is not a share between 0 and 1. Ages in years passed there used to give a wrong transmission for the young stars without a message. (#4792)
