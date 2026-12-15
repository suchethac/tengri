Fixed
- **Ionizing slice of the stellar per-age spectrum when no precompute state is built.** The stellar component published the full-wavelength per-age spectrum (shape n_age x n_wave, e.g. 93 x 5994) as `lnu_age_ion` instead of its ionizing slice (wavelengths below twice the Lyman limit, e.g. 93 x 216). The Cue nebular backend then refused the model with "ssp_lnu_ion has shape ...", and emission-line bridges failed. The stellar component now publishes the ionizing slice on both paths.

