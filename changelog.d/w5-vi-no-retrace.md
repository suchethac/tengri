Fixed
- **The Gaussian VI fit (`vi_fullrank`, `vi_meanfield`) no longer recompiles for every galaxy (#3618).** The log-density takes its data and the whitening matrix as traced arguments and the jit is keyed on one cached density object, so a second galaxy on the same model reuses the compiled fit, with and without preconditioning.
