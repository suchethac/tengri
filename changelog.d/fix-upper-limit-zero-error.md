Fixed
- **A zero flux error is no longer flagged as an upper limit.** `detect_upper_limits` set the signal-to-noise of a zero-error point to 0, so it was flagged, and `sigma_upper_limit_from_flux` then turned it into a zero-flux limit. Such points now give an undefined (infinite) signal-to-noise and are never flagged; integer inputs no longer fail.
