Fixed
- A line flux (`tengri.measure.line_flux`) is NaN when the spectrum does not cover the line's feature and side-band windows, instead of 0 or a plausible-looking number, and `compute_line_moments` gives NaN for a line off the wavelength grid; building a line-flux table whose SSP grid misses a window raises an error that names the line.
