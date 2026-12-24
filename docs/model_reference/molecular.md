# Molecular Gas

Molecular gas emission in the mid-infrared is dominated by the pure rotational transitions of H₂. These lines trace warm (100–2000 K) molecular gas that is not directly associated with photoionized nebulae, but is heated by UV photons in photodissociation regions (PDRs), shocks, or turbulent dissipation. The H₂ lines are a powerful probe of the molecular gas mass, temperature distribution, and excitation conditions.

tengri implements a single H₂ component (`molecular={'h2': {'type': 'powerlaw'}}`) that computes the intrinsic line luminosities for the pure rotational transitions S(0) through S(7) under a power-law temperature distribution, and applies its own silicate dust extinction screen. It runs on the exact path, on the `WavePrecomp` photometry path (whose band tables integrate the rendered lines through each filter), and on the `SpectrumPrecomp` spectrum path (whose per-pixel table carries the rendered lines as rest-frame Lν on the spectrum lattice); `FeaturePrecomp` is supported when it tabulates emission lines (the H₂ lines join the grid-served nebular lines at the call), and a `Fitter` with `approx='auto'` takes the exact path for it.

**Status: new, partly validated.** Checked so far: the line luminosities match an LTE reference table to 1e-3; 12 quadrature nodes per temperature segment agree with 48 to 1e-3 dex; gradients are finite and match finite differences in float32 and float64; the lines reach the line list, line ratios and the spectrum; the stellar dust screen leaves them untouched. Three further checks compare the model with outside results or known inputs:

- **Level populations.** Against the non-LTE grid of Neufeld (2026), run with the same H₂-H₂ collision rates and without helium, the departure coefficients above 0.1 agree to 0.07 % in the median and 11.8 % at worst, and the S(0)–S(7) luminosities for a power law of slope 4.5 agree within 0.06 dex. Both sides use the Flower & Roueff rates, so this does not test the rates themselves.
- **Published line fluxes.** A fit to the S(0)–S(3) fluxes of one galaxy, NGC 5033 (Togi & Smith 2016), gives a slope of 4.93 ± 0.10 (published: 4.65) and a log₁₀ warm mass of 7.34 ± 0.04 (published: 7.21). Both differences are within the scatter quoted in that paper, though larger than this fit's own errors.
- **Mock recovery.** From S(0)–S(7) at a signal-to-noise ratio of 10 per line, all six parameters are recovered at log₁₀ n(H₂) = 3. At 4 they are recovered in seven of eight mocks; the eighth has two solutions that trade density against the H/H₂ ratio. At 5 and 6 the levels approach LTE and the density has only a lower limit; at 6 the H/H₂ ratio also stays close to its prior.

Not yet checked: a sample of galaxies, or spatially resolved line fluxes such as those of M82. Treat fitted H₂ masses and temperature slopes as provisional until then.

## H₂ Power-Law Model

The model assumes a power-law distribution of gas mass with temperature:

$$\frac{dM}{dT} \propto T^{-n}, \quad T_{\rm low} < T < T_{\rm high},$$

with a break in the ortho-to-para ratio (OPR) at the temperature $T_{\rm eq}$. Below $T_{\rm eq}$, the OPR is a free fraction `opr_frac` of the thermal equilibrium value; above $T_{\rm eq}$, it is the equilibrium value.

The intrinsic line luminosity for transition $J \to J-2$ (S(J-2)) is:

$$L_{J\to J-2} = \frac{M_{\rm H_2}}{m_{\rm H_2}} \,
\frac{A_{J\to J-2} h c}{\lambda} \,
\frac{N_J}{N_{\rm tot}},$$

where $m_{\rm H_2} = 2(m_p + m_e)$, so $M_{\rm H_2}/m_{\rm H_2}$ is the number of molecules, and $N_J/N_{\rm tot}$ is the population fraction of the upper level obtained by integrating the steady-state level populations over the power-law temperature distribution. The level populations are the steady state of the J ≤ 15 levels of the v = 0 ladder, with H₂-H₂ collision rates from Wan et al. (2018, default) or Flower & Roueff (1998, 1999), H₂-He rates from Flower et al. (1998) and H₂-H rates from Lique (2015). Helium is 0.1 per hydrogen nucleus.

### Free Parameters

Every parameter is free by default when the group is on, with the prior below. The default is the value `all_params: Fixed(DEFAULT)` pins.

| Parameter | Prior | Default | Unit | Description |
|-----------|-------|---------|------|-------------|
| `mol_h2_log_mass` | Uniform(5, 10) | 8 | log₁₀ M⊙ | H₂ mass between the temperature limits (no He) |
| `mol_h2_slope` | Uniform(3, 7) | 4 | none | Power-law index $n$ of $dN/dT \propto T^{-n}$ |
| `mol_h2_log_density` | Uniform(2, 8) | 5 | log₁₀ cm⁻³ | H₂ volume density |
| `mol_h2_log_h_ratio` | Uniform(-4, 1) | -1 | log₁₀ n(H)/n(H₂) | Atomic to molecular hydrogen density ratio |
| `mol_h2_opr_frac` | Uniform(0.1, 1) | 0.5 | none | OPR over its equilibrium value, below $T_{\rm eq}$ |
| `mol_h2_tau_si` | Uniform(0, 5) | 0 | none | Silicate optical depth at 9.7 μm |

### Structural Keys

The following keys of the `h2` sub-block set the temperature range and the screen. They change the model and are not fitted. The number of quadrature nodes per temperature segment is fixed at 12.

| Key | Default | Description |
|-----|---------|-------------|
| `t_low` | 100 K | Lower temperature limit |
| `t_eq` | 1000 K | OPR break temperature |
| `t_high` | 2000 K | Upper temperature limit |
| `geometry` | `screen` | Silicate geometry: `screen` or `mixed` |
| `rates` | `wan2018` | Collision rate set: `wan2018` or `flower_roueff1998` |

### Silicate Extinction

The H₂ lines are attenuated by a silicate dust screen with optical depth $\tau_{\rm Si}$ at 9.7 μm. The extinction at each line wavelength is scaled by the Gordon et al. (2023) Milky Way extinction curve:

$$\tau_\lambda = \tau_{\rm Si} \, \frac{k(\lambda)}{k(9.7\,\mu{\rm m})},$$

where the ratio $k(\lambda)/k(9.7\,\mu{\rm m})$ is tabulated for the H₂ S(0)–S(7) lines in `H2_K_RATIO`. Two geometries are available:

- **Screen**: Dust in front of the emitter. Transmission $T = e^{-\tau_\lambda}$.
- **Mixed**: Emitters and dust uniformly mixed. Transmission $T = (1 - e^{-\tau_\lambda})/\tau_\lambda$.

The mixed form uses a series expansion for $\tau_\lambda < 10^{-3}$ to avoid numerical issues at zero optical depth.

### Published Derived Quantities

| Key | Unit | Description |
|-----|------|-------------|
| `sed_molecular` | erg/s/Hz | Line SED on model grid (after extinction) |
| `log_line_lums_molecular` | log₁₀ erg/s | Intrinsic line luminosities S(0)–S(7) |
| `log_line_lums_molecular_attenuated` | log₁₀ erg/s | Line luminosities after silicate extinction |
| `log_warm_h2_mass` | log₁₀ M⊙ | H₂ mass between temperature limits |
| `h2_opr` | none | Ortho-to-para ratio averaged over the warm gas ($T < T_{\rm eq}$) |
| `L_H2` | log₁₀ erg/s | Total S(0)–S(7) luminosity after extinction |
| `sed_line_contrib` | erg/s/Hz | The same line SED under the key shared by every line-contributing component |

The ortho-to-para ratio is

$$\mathrm{OPR} = \xi \,
\frac{\sum_{T_i < T_{\rm eq}} w_i \, Z_{\rm o}(T_i) / Z_{\rm p}(T_i)}{\sum_{T_i < T_{\rm eq}} w_i},
\qquad w_i \propto q_i \, T_i^{1-n},$$

where $\xi$ is `opr_frac`, $q_i$ the quadrature weight in $\ln T$, and $Z_{\rm o}$, $Z_{\rm p}$ the partition sums of the ortho (odd J) and para (even J) ladders.

### Model Position in Pipeline

The molecular component is appended after dust emission and before the IGM. It declares `log_L_ir` as an optional input, which orders it after the dust component (ADR-0006). Its lines are added to `sed_intrinsic` **after** the stellar dust screen has been applied, so the stellar screen never touches the molecular lines—only the component's own silicate screen does. Its lines enter the joined line list, so `predict_line_fluxes`, line ratios and `pred.lines` return them next to the nebular lines.

This is the same additive pattern used by the radio and X-ray components.

### Grammar

```python
molecular = {
    'h2': {
        'type': 'powerlaw',           # 'powerlaw' or 'none'
        'all_params': FREE,           # or Fixed(DEFAULT)
        'log_mass': Uniform(5, 10),   # per-parameter overrides
        'log_density': Uniform(2, 8),
        'other_params': Fixed(DEFAULT),
    }
}
```

A flat `molecular={'type': ...}` raises an error showing the required sub-block form. `molecular={'h2': {'type': 'none'}}` or omitting the group entirely disables the component.

### Line Wavelengths and Widths

The line wavelengths are those of the H₂ level file. At build they are checked against the shared line list entries `H2_S0` through `H2_S7`; a relative difference above 1e-5 raises a `ConfigError`. The two sources differ by up to 2e-6.

Each line has the width and offset of the observation's kinematic groups, the same source the nebular and shock lines use, and is rendered as an exact Gaussian. Light from the component is instrument-only in the spectrum: it takes the instrument line-spread function and not the stellar velocity dispersion.

### Energy Budget

The H₂ line emission is **not** subtracted from the dust IR budget. Warm H₂ can be heated by shocks and turbulent dissipation as well as UV photons, so its power is not taken from $L_{\rm absorbed}$. In nuclei without an AGN, the S(0)–S(2) lines together carry 2.5e-4 to 7.5e-4 of the total infrared power (Roussel et al. 2007). The energy balance reported by `log_L_ir` is therefore correct for the dust-reprocessed starlight; the H₂ lines are an additional free output.

### References

- Togi, A. and Smith, J. D. T. 2016. "Lighting the dark molecular gas: H₂ as a direct tracer." ApJ 830: 18. <https://doi.org/10.3847/0004-637X/830/1/18>.
- Neufeld, D. A., et al. 2009. "Spitzer spectral line mapping of protostellar outflows. I. Basic data and outflow energetics." ApJ 706: 170. <https://doi.org/10.1088/0004-637x/706/1/170>.
- Wan, Y., et al. 2018. "Collisional quenching of highly excited H₂ due to H₂ collisions." ApJ 862: 132. <https://doi.org/10.3847/1538-4357/aaccf8>.
- Roussel, H., et al. 2007. arXiv:0707.0395.
- Gordon, K. D., et al. 2023. "One relation for all wavelengths: the far-ultraviolet to mid-infrared Milky Way spectroscopic R(V)-dependent dust extinction relationship." ApJ 950: 86. <https://doi.org/10.3847/1538-4357/accb59>.
