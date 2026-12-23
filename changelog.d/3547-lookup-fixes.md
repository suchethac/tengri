Fixed
- `tengri.search("lya escape")` finds entries that contain every word of the query, in any order; it used to look for the exact phrase only. (#3547)
- `tengri.load_filter()` and `Photometry.from_names()` accept a filter's name in any case and with `/`, `.` or `_` between its parts (`"HST/ACS_WFC.F814W"`, `"hst_acs_wfc_f814w"`). A spelling that fits several filters raises an error that lists them. (#3547)
- `recipe` is in `tengri.recipes.__all__`, and registering a recipe name twice raises `ValueError` instead of replacing the first one. (#3547)
