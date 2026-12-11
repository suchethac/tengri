Changed
- **Fitter construction dispatches fewer XLA programs.** The nebular shape-drift probe that
  `approx="auto"` runs on a Cue model with a free history now runs as one jitted program
  instead of about a thousand eager operations; the results are bit-identical (1066 compile
  events in `Fitter(...)` before, 115 after, on the quickstart model).
