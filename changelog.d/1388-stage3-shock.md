Changed
- **The shock component carries the float32 SED unit.** In float32 the MAPPINGS V shock emission is formed directly in the unit the rest of the SED uses, L_nu / 2**100, so adding `shock={...}` to a model no longer makes the whole chain fall back to the unconverted arithmetic. Published shock line luminosities stay in physical units.
