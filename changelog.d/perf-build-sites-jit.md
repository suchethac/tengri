Changed
- **Fitter construction compiles fewer XLA programs (perf).** The line-IGM transmission of the nebular grid build now runs as one jitted program, and the line-name and line-membership lookups run on host arrays instead of eager device ops. A quickstart `Fitter(...)` compiles 116 programs before this change and 37 after; the output is unchanged.
