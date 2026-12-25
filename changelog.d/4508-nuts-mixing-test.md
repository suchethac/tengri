Changed
- The test that NUTS still mixes after its separate warmup now fits a history without the two nearly degenerate shape parameters, at higher signal-to-noise. It no longer passes or fails with the CPU type, and it still fails when the adapted step size or mass matrix is lost. Its limit on divergent draws is 1 % instead of 10 % (#4508).
