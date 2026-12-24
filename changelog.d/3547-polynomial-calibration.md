Breaking
- The spectrum calibration polynomial is one object, `Spectroscopy(calibration=PolynomialCalibration(order=, prior_sigma=, marginalize=))`, for per-galaxy and batched fits. `Spectroscopy(calibration_order=, calibration_segments=, cal_prior=, cal_scale_prior=, cal_scale_window=)` and the `calibration_marginalize`, `cal_n_poly` and `cal_prior_sigma` arguments of `Fitter` and the batched spectroscopy functions are removed (#3547)
- `PolynomialCalibration(prior_sigma=)` has no default. Pass 0.1 (sampled coefficients) or 1.0 (marginalized coefficients) to reproduce an earlier fit (#3547)
