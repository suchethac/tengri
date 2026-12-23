Fixed
- **Template-mode nebular output omits `sed_nebular` (#3868).** Template-mode models no longer publish `sed_nebular`, which was always zero. Readers should use `.get("sed_nebular")` or treat `None` / absence as zero. Skipping the empty projection lets template-mode spectra compile with ~30% fewer FLOPs.
