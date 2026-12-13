Fixed
- **The Richards 2006 disc and QSOgen normalizations are formed in float64 or as log10 offsets, so a pure float32 process no longer returns an all-zero or NaN disc (#3852).** The Richards bolometric integral (1.28e46) overflowed float32 to `inf`, which zeroed the disc silently; QSOgen formed its integral and L_bol linearly and returned NaN in float32.
