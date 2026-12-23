Changed
- Building a fit raises `ValueError` when the errors of the photometry, spectrum or line fluxes are at least 1e16 times brighter than the model, for example microjansky values passed as erg/s/cm^2/Hz. Such a fit used to run with the model absent from its chi-squared.
