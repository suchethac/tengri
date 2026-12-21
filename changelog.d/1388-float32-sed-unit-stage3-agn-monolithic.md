Changed
- the monolithic AGN models can now produce their SED in the float32 unit (`reference_evaluation(..., unit=)`, `needs_rescale`); inert until the AGN component declares `supports_sed_unit` (#1388 stage 3, step 1). No output changes.
