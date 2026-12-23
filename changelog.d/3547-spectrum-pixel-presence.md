Added
- **`Fitter(presence=...)` marks spectrum pixels absent.** It takes one 0 or 1 per datum: the pixels of a spectrum, or the bands and then the pixels of a joint fit. An absent pixel changes nothing in the fit, as if it had been removed; a pixel covariance or a user-supplied likelihood is refused (#3547).
- **Variational inference no longer fits absent bands.** With `presence=0` and finite numbers stored in the band, VI scored those numbers; they are now ignored by every method (#3547).
