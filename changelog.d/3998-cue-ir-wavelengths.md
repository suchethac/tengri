Fixed
- **Cue far-infrared line rest wavelengths corrected to laboratory values (#3998).** Cue's
  [C II] 158, [O I] 63, [O I] 145, [C I] 370, [C I] 609 and [N II] 122 and 205 micron lines
  were offset from their laboratory rest wavelengths by up to 306 km/s after the Cloudy
  air-to-vacuum conversion at ingest. The seven lines are now matched to their laboratory values (from the
  shared ``_NAME_TO_WAVELENGTH`` lookup in ``observation/line_list.py``, derived from Leiden
  LAMDA frequencies) within 1.5e-3 relative and replaced with them at load. Every other Cue
  line stays bit-identical. This moves rendered line positions and catalog-line matching for
  these seven lines only.
