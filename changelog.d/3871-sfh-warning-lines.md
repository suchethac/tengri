Fixed
- **`SEDModel.build` no longer emits `SFHWeaklyConstrainedWarning` when photometry is fitted together with line fluxes, line ratios or spectral indices (#3871).** The warning is about photometry alone, but only a spectrum silenced it.
