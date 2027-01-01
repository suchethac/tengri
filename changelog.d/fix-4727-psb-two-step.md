Fixed
- `met={'type': 'psb_two_step'}` raises `ParameterError` when the star formation history has no burst age; before, the metallicity stepped at 0.5 Gyr without a message. It works with `sfh={'type': 'psb'}`; with any other history use `met={'type': 'two_step'}` and its `step_age_gyr`. (#4727)
