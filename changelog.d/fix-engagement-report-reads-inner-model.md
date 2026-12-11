Fixed
- **The engagement report of a `ForwardModel` (and a `Fitter`) reads the SED model it wraps.** Its energy-balance LUT, WavePrecomp, IGM fold and dust-emission facts were read from the wrapper, which does not carry them, so live tables were reported as never attempted.
