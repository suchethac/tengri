Fixed
- The deprecated ``EmissionLines.get``, its ``get_log`` fallback and ``state_to_emission_lines`` raise ``ValueError`` when a line luminosity overflows float32, instead of returning ``inf`` (#4262).
