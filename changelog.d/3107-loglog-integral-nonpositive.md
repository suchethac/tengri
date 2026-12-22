Fixed
- loglog_integral integrates a segment with a non-positive endpoint as the template resampler interpolates it (F linear in ln x), not as a trapezoid, and takes weight_power; templates with a zero node (the Nenkova torus: 2.1e-4 at tau 30) now integrate to what they emit (#3107).
