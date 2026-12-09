Changed
- Removed the duplicate filter-file loader in `observation/filters/__init__.py`; the kept loader in `custom.py` now sanitizes its curve, so the public `load_custom_filter` and the SVO cache path accept comma-separated files with a header (#3613)
- The collapsed-lookup `kernel=` argument, `KERNELS` and its stale docstring text were already gone from `main` with `_collapsed_lookup.py`, so nothing remained to change (#3613)
- Removed the duplicate `_vectorized_interp` in `components/stellar/sps/precompute.py`; the bit-identical copy in `utils/grid_interp.py` is now the only one (#3613)
