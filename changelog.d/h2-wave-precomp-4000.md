Added
- **H2 molecular lines now reach the WavePrecomp, SpectrumPrecomp and FeaturePrecomp paths (#4000).** The
  `molecular` component publishes `line_contrib_phot_lnu_precomp` (and the rest-band
  sibling) by integrating its rendered H2 line SED through each filter, so a model built
  with `approx=WavePrecomp()` matches the exact-path photometry instead of refusing the
  build. `SpectrumPrecomp` carries the lines too, as rest-frame Lnu per spectrum-lattice
  cell (#4168), and `FeaturePrecomp` serves them at the call when it tabulates lines
  (#4176; one with no line targets still refuses). A Fitter's `approx='auto'` policy
  still resolves to the exact path.