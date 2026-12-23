Fixed
- A break or equivalent-width index (Dn4000, HdA, ...) is NaN when the spectrum does not cover all of its windows, instead of a plausible-looking number; building a model whose SSP grid misses a window raises an error that names the index.
