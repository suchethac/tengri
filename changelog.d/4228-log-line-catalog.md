Fixed
- `pred.lines.log_all_lums` and `pred.lines.get_log(wavelength)` return line luminosities as log10(L / [erg/s]), finite in float32. `all_lums` and `get` keep their erg/s unit and now warn when a line overflows float32 instead of returning inf silently.
