# ADR-0025: Molecular and PDR gas is its own component group

**Status**: Accepted (owner, 2026-12-18: "as recommended all")
**Date**: 2026-12-18
**Related**: #3996 (this ADR), #3994 (tracking), #3995, #3997, #4000, #4001, ADR-0006 (component ordering), ADR-0018 §8a (radio sub-blocks), ADR-0024 (nebular backends)

## Context

H2, CO, [C I], and most of [C II] 158 um and [O I] 63 um come from neutral and molecular gas. Their
luminosity is not proportional to the ionizing photon rate Q_H. The nebular group assumes that it is:
its tables store luminosity per Q_H, and its lines pass through the birth-cloud dust screen.

Dust emission already re-emits the absorbed starlight, so a molecular or PDR model that brought its own
dust continuum would count that energy twice.

## Decision

1. **Own group.** A top-level group `molecular`, with parameter prefix `mol_`. Names accepted by the
   owner, 2026-12-17.

2. **Sub-blocks from the first release** (owner, 2026-12-18). Each tracer is a sub-block with its own `type`:

   ```python
   molecular={'h2': {'type': 'powerlaw', 'all_params': FREE}}

   molecular={'h2': {'type': 'powerlaw',
                     'log_mass': Uniform(5, 10), 'log_density': Uniform(2, 8),
                     'other_params': Fixed(DEFAULT)}}

   molecular={'h2': {'type': 'none'}}      # same as leaving the group out
   ```

   H2 parameters start with `mol_h2_`. A later `co` block uses `mol_co_` and can be active together with
   `h2`. A flat `molecular={'type': ...}` raises an error that shows the sub-block form.

3. **Position: after dust attenuation, before the IGM.** The component declares `log_L_ir` as an optional
   input. The declaration is required: component order comes from declared keys (ADR-0006), and without
   one a component can be sorted ahead of dust and be reddened by the stellar screen.
   `component_factory` appends it after dust emission and before the IGM. It adds to `sed_intrinsic` after
   the screen has been applied, as radio and X-ray do. `ShockNebular` is the model for the grammar wiring
   only, because shock light is added before dust.

4. **Own extinction.** The lines pass through the component's own screen (#4001). The stellar dust
   screen never touches them. The silicate optical depth at 9.7 um is a free parameter by default, with
   an optional tie to the dust component through A(9.7) = 0.0841 A(V) (owner, 2026-12-18).

5. **Lines only.** No molecular or PDR model adds a dust continuum.

6. **Published keys.**

   | Key | Unit | Content |
   |---|---|---|
   | `sed_molecular` | erg/s/Hz | Line emission on the model grid, after the component's extinction |
   | `mol_phot_lnu_precomp` | erg/s/Hz | The same, per band, for the `WavePrecomp` path |
   | `log_line_lums_molecular` | log10 erg/s | Line luminosities before extinction |
   | `log_line_lums_molecular_attenuated` | log10 erg/s | Line luminosities after extinction |
   | `log_warm_h2_mass` | log10 Msun | H2 mass between the two temperature limits, without helium |
   | `h2_opr` | none | Ortho-to-para ratio, averaged over the warm gas |

   It does not publish `line_waves`, which has one publisher. Its lines reach users through the joined
   line list (#3997).

7. **PDR lines replace, never add.** A PDR backend predicts the whole neutral-gas line. For each line it
   predicts, its value takes the place of the H II-only value from the nebular backend. Until that backend
   exists, #3995 warns that the H II-only value is a lower limit.

## Energy accounting

With `eta` = `dust_eta_balance` (1 by default) and no `dust_log_L_ir` override:

```
L_ir        = eta * L_absorbed          unchanged by this group
L_PDR_lines <= L_FUV                    FUV power absorbed in the PDR; checked by the PDR backend
f_H2        = L_H2 / L_ir               reported, not constrained
```

`L_ir` is the published `log_L_ir`, the re-emitted budget. `f_H2` is not defined for a model without dust.

**H2 is a free output.** Shocks can heat warm H2 as well as starlight, so its power is not taken from
`L_absorbed`. It is small: in nuclei without an AGN, S(0) to S(2) together carry 2.5e-4 to 7.5e-4 of the
total infrared power (Roussel et al. 2007, arXiv:0707.0395).

**Size of the double count.** FUV power that leaves the gas as PDR lines does not heat dust, but `L_ir` is
not lowered by it. The infrared output is then too high by the fraction `L_PDR_lines / L_ir`. Measured
line ratios give its size:

| Source | Lines | Fraction of total infrared |
|---|---|---|
| Smith et al. 2017 (arXiv:1611.01521), about 15,000 regions in 54 galaxies | [C II] 158 | 0.48 ± 0.21%, from above 1% to below 0.1% |
| Croxall et al. 2012 (arXiv:1201.1016), NGC 1097 and NGC 4559, cool dust | [C II] 158 + [O I] 63 | 0.50% + 0.13% |
| the same, warm dust | [C II] 158 + [O I] 63 | 0.22% + 0.07% |

So the error is typically 0.3 to 0.6%, and about 1% at the high end. Part of the [C II] comes from ionized
gas, so for that line these are upper limits. The error is accepted and documented (owner, 2026-12-18). `L_ir` is not
corrected, because the correction would tie the dust luminosity to an uncertain line model.

## Alternatives considered

- **A nebular backend.** Rejected: its tables and screen assume emission proportional to Q_H.
- **A flat `molecular={'type': 'h2_powerlaw'}`.** Shorter for one tracer, but H2 and CO could not be active
  together without changing the grammar later. Radio made that change: `radio={'type': ...}` was retired
  for `radio={'sf': ..., 'agn': ...}` in #1980, and existing calls now raise.
- **One top-level group per tracer.** Rejected: H2 and CO will share a gas mass.
- **Position before dust.** Rejected: the birth-cloud screen has the wrong geometry for molecular gas.
- **Subtracting line power from `L_ir`.** Rejected for the reason given above.

## Consequences

- A model without the group stays bit-identical.
- A new tracer adds a sub-block and changes no existing call.
- Every reader of lines must use the joined line list, so #3997 comes before #4000.
- The infrared energy balance is off by up to about 1% when PDR lines are on. The PDR backend must report
  `L_PDR_lines / L_ir`, so that users can see it.
- One more level of nesting than most groups, even for a single tracer.
