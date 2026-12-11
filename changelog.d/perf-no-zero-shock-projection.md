Changed
- **The exact nebular path publishes no zero `sed_shock` when no shock component runs, so dust no longer projects an all-zero shock SED onto every band.** `sed_shock` is published only by `ShockNebular`, and readers already treat its absence as zero; photometry and spectra are unchanged.
