Fixed
- A catalog fit started with `CatalogFitter(...).run` now warns once, like `Catalog.fit`, when galaxies miss the usual quality bar (R-hat below 1.01, ESS above 400). (#4749)
- `fit_interim` gives one such warning for the whole population instead of one per galaxy. (#4749)
- The convergence check of a single fit judges every element of a vector parameter. A badly mixed element was not reported before. (#4749)
