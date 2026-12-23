Fixed
- **`init_from` accepts a latent-mode `declining_exp` fit's own result (#4388).** A fit started from its result, from `dict(result.params)` or from the physical `tau_gyr` and `age_frac` alone was refused as naming unknown parameters. The physical pair is now mapped to the latents, a value outside the prior is refused, and the inverse map is finite on the whole prior box.
