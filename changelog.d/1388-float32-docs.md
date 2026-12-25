Changed
- **The installation page states the measured float32 accuracy (Refs #1388, #1415).** Reverse-mode gradients of the photometry likelihood agree with float64 to 0.7% on five recipes. Raw unweighted flux gradients in mass are still exactly zero, and a chain with shock emission or a user component without `supports_sed_unit` can still have biased gradients. Float64 remains the advice.
