Fixed
- **`dpl` photometry no longer lurches as the onset of star formation moves across the age grid** (`#4366`). The integration grid now has knots graded toward the onset. Photometry moves by up to 2.5e-3 (relative) at `sfh_dpl_beta = 0.1`, by about 6e-4 at 0.34 and by under 1e-5 at 1.5.
