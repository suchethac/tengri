Fixed
- **The SKIRTOR tie's fine integration grid keeps the library template's exact first and last wavelengths on every jax version (#3829).** `jnp.geomspace` returned a first node one ulp below the template range on jax 0.12.1, so the zero-fill resample dropped that node and the tied disc moved by about 3e-6 against jax 0.11.1. The two end nodes are now set explicitly.
