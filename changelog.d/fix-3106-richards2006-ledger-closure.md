Fixed
- **The `richards2006` disc closes on `L_bol` to 1e-6 (#3106).** The template was normalized on the log-log integral of its nodes but resampled linearly in wavelength, so the disc carried +1.22e-4 more power than `10**agn_log_lbol L_sun`. It is now resampled with the same power-law interpolant (`resample_template`), and the dense integral of the disc matches the normalization to 3e-10.
