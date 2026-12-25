Added
- **`Fitter(presence=...)` marks spectrum pixels absent.** It takes one 0 or 1 per datum: the pixels of a spectrum, or the bands and then the pixels of a joint fit. An absent pixel changes nothing in the fit, as if it had been removed; a pixel covariance or a user-supplied likelihood is refused (#3547).
- **Variational inference no longer fits absent bands.** With `presence=0` and finite numbers stored in the band, VI scored those numbers; the likelihood of every method now ignores them. The variational `detected_chi2_dof` diagnostic still counts them (#3547).
- **A catalog fitted with `mcmc_nuts` or `mcmc_hmc` reads each galaxy's own pixel mask.** Joint and spectrum catalogs accept one entry per datum, or one per band for joint data, and galaxies may mix the two (#3547).
- **A population fit starts from finite values when an absent band holds NaN.** The start of a galaxy whose record marked the band absent was NaN (#3547).
