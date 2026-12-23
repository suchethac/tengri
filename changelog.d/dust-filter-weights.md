Changed

- With `approx=WavePrecomp()` and one fixed redshift, dust emission models without a tabulated
  band-flux adapter (`dl07`, `dl14`, `themis`, `astrodust` and others) no longer integrate every
  filter on each call when a shape parameter is free. The filter integral is linear in the
  emission, so it is stored once as a matrix; photometry and gradients agree with the per-call
  integral to rounding (#708).
