Added
- **New Bernhard+2021 AGN IR torus blocks `bernhard21_a` and `bernhard21_b`.** Two composable
  torus blocks wrapping `tengri.components.agn.bernhard21.bernhard21_agn_lnu` (Bernhard et al.
  2021, MNRAS 503, 2598). Each is energy-conserving: the integral of L_lambda over all
  wavelengths equals `agn_torus_frac * 10**agn_log_lbol * L_SUN`. The template is cut below
  1 micron to avoid double-counting the accretion disc, and the silicate term is switched off.
  Reachable only via the opt-in registry names `bernhard21_a` / `bernhard21_b`
  (e.g. `agn={'torus': {'type': 'bernhard21_a'}}`).
