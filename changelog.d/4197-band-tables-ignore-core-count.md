Fixed
- **Precomputed band tables no longer depend on the number of CPU cores.** The wavelength sums that build the photometry and dust energy-balance tables now run on one BLAS thread, so the same model gives bit-identical tables on any core count. Values move by at most 5e-15 relative.
