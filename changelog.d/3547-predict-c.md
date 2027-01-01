Removed
- `predict_sfh_quantities` and `predict_sfh_quantities_components`: use `model.predict_properties(params, names=("stellar_mass", "sfr_100myr"))` (#3547).
- `predict_sed_quantities` and `predict_sed_quantities_components`: use `model.predict_properties(params, names=("l_bol", "m_uv"))` (#3547).
- `predict_radio_quantities`: use `model.predict(params).radio` (#3547).
- `predict_xray_quantities`: use `model.predict(params).xray` (#3547).
- `predict_ionizing_quantities`: use `model.predict(params).ionizing` (#3547).
