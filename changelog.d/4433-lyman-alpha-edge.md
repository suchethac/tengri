Fixed
- Band fluxes across the Lyman-alpha step of the IGM now follow the step inside its wavelength cell. Before, the product of node values turned the step into a ramp: on a grid with 10 Angstrom cells, the worst band holding Lyman-alpha was 1.4 % too faint at z = 3.5 and 11 % at z = 7. `spectrum()` and `obs_sed()` are unchanged (#4433).
