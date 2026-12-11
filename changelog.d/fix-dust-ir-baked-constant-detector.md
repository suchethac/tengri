Fixed
- **The baked-constant detector sees closed-over templates on jax 0.12.1.** It read the lowered text, which jax 0.12.1 no longer prints the 66.6 MB draine_li2014 template in, so the xfail had flipped to XPASS. It now reads the traced jaxpr, with positive and negative controls.
