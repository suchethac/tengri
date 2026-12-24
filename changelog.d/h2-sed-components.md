Fixed
- **The SED decomposition includes molecular H2.** `model.predict(params).sed.components` and `Posterior.sed_components()` now return `sed_molecular`. The H2 lines were already in `sed_total` but in no listed component, so the parts did not add up to the total.
