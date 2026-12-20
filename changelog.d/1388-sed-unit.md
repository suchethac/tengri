Added
- **A fixed internal SED unit for float32 (Refs #1388).** `tengri.utils.scale.sed_unit_log10(grid)` returns `100 log10 2` (U = 2**100 erg/s/Hz, a power of two) in float32 arithmetic and exactly 0.0 otherwise, and `ForwardState.sed_unit_log10` carries it as static pytree metadata (default 0.0). Nothing uses it yet; behavior is unchanged in both precisions.
