Added
- **Line luminosities have a float32-safe log10 companion (#3643).** `prediction.lines.all_lums` / `.get` remain in erg/s and now raise a `ValueError` naming the log accessors when a linear value overflows float32; `all_log_lums` / `.get_log` return the log10 carrier directly, and the `EmissionLines` named tuple carries the same field and method. Float64 behavior is unchanged.
