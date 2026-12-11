Changed
- **The exact nebular path publishes no zero `sed_shock` when no shock component runs, so dust no longer projects an all-zero shock SED onto every band (perf).** `sed_shock` is published only by `ShockNebular`, and readers already treat its absence as zero. Outputs are bit-identical.
- **The Cue continuum no longer sorts its wavelength grid on every call (perf).** The sort index is computed once at weights load and carried with the weights as `CueWeights.cont_sort_idx`. Outputs are bit-identical.
