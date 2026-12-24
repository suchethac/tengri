Added
- `Photometry.from_names([...], calibration=tengri.ZeroPoints(prior_sigma=0.02))` fits per-band photometric zero-point errors: each band's model flux is multiplied by `1 + e_b`, `e_b ~ Gaussian(0, prior_sigma)`, sampled as `phot_zp_offset_<filter>` per band or integrated out exactly (Gaussian errors) with `marginalize=True` (#3547)
- `prior_sigma` has no default (one number or one per band); refused with an error together with `NoiseModel(calibration_floor=...)` or any `LineTreatment`, and sampled offsets refuse repeated filter names (#3547)
