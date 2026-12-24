Fixed

- Composable AGN with the SKIRTOR torus and `ir_frac`: the accretion disc now stays unobscured up to the torus edge (inclination 90° minus the opening angle) and drops there. Interpolating across the edge dimmed it over the last grid step before the edge: at an opening angle of 40° and 5000 Å the disc at 47.5° was 0.18 of its value at 40° instead of 0.82. Values at the library's own inclinations and opening angles are unchanged. The step itself gives no gradient with respect to inclination or opening angle. (#4093)
