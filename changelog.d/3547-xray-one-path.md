Changed
- **The X-ray binary and hot-gas terms use one formula in float32 and float64.** `xray_xrb_terms` and `xray_hotgas` formed the reference luminosity linearly in float64 and in log space in float32. Both precisions now use the log-space form. Float64 values and gradients change at rounding level only; float32 is unchanged (#3547, #1388).
