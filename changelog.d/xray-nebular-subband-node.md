Fixed
- **X-ray nebular sub-band node at 0 Angstrom.** A band below the nebular SED grid (e.g. `xray_soft`) has exactly zero flux and wavelength moment; reconstruction noise in the flux alone made the centroid `0 / noise = 0` Angstrom, which the dust screen evaluated at lambda=0 and NaN-ed the likelihood. The centroid now takes its band fallback unless both moment and flux are positive.
