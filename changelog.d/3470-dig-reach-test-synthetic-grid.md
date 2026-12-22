Fixed
- **The DIG-reach test builds its own CLOUDY grid (#3470).** `tests/regression/nebular/test_issue_3470_dig_logu_reach.py` needed `data/cloudy_grid_*.h5`, which CI does not have, so four tests failed in `regression-d`. It now writes a synthetic grid with the shipped grids' log U hull (-4 to -1) and points `TENGRI_DATA_DIR` at it, so the refusal and warning logic runs in CI. Test only.
