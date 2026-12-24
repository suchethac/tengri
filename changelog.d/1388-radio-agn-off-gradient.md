Fixed
- **Gradient with the AGN switched off (#1388).** At `agn_lum_ratio = 0`, the lower edge of its prior, the radio AGN fallback returned zero flux but a NaN gradient for `agn_log_lbol`, in float32 and float64. The gradient is now zero there.
