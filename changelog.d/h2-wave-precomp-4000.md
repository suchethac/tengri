Added
- **H2 molecular lines now reach the WavePrecomp photometry path (#4000).** The
  `molecular` component publishes `line_contrib_phot_lnu_precomp` (and the rest-band
  sibling) by integrating its rendered H2 line SED through each filter, so a model built
  with `approx=WavePrecomp()` matches the exact-path photometry instead of refusing the
  build. `SpectrumPrecomp` and `FeaturePrecomp` still refuse a molecular model; a
  Fitter's `approx='auto'` policy still resolves to the exact path.