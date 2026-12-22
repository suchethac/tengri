Fixed
- **Fitting a model no longer changes its compile signature.** The `fitter_` handle that `SEDModel.fit` leaves on the model was hashed as model structure when the signature was recomputed after a fit (#4277).
