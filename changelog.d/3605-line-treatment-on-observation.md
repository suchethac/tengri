Breaking
- **Emission-line settings moved from `Spectroscopy` to `Observation.line_treatment` (#3505).** One frozen `LineTreatment` holds the line mode, catalog, amplitude priors, doublet constraint and kinematic groups; `Spectroscopy` keeps `nebular_lines`. No alias and no deprecation shim: the old keywords raise `TypeError`.

  | Before (`Spectroscopy`) | After |
  | --- | --- |
  | `eline_mode=` | `Observation(line_treatment=LineTreatment(mode=))` |
  | `eline_catalog=` | `LineTreatment(catalog=)` |
  | `eline_prior_sigma=` | `LineTreatment(prior_sigma=)` |
  | `eline_prior_type=` | `LineTreatment(prior_type=)` |
  | `eline_prior_width_dex=` | `LineTreatment(prior_width_dex=)` |
  | `eline_fix_doublets=` | `LineTreatment(fix_doublets=)` |
  | `eline_kinematics=` | `LineTreatment(kinematics=)` |
  | `eline_broad=` (retired) | deleted; write a kinematic group with `'add': True` |
  | `eline_broad_fwhm_min_kms=` (unused) | deleted |
  | `spec.effective_catalog`, `spec.has_eline_fitting` | `line_treatment.effective_catalog`, `line_treatment.has_fitting` |
  | `Spectroscopy.desi_like(wave)` | still returns the resolution and calibration; pass `line_treatment=LineTreatment.desi_like()` to `Observation` for the DESI line fit |

  Fits built with the same settings are bit-identical (one marginalized fit with two kinematic groups: log-likelihood and all gradient entries `np.array_equal`). The `Parameters` and `NebularConfig` `eline_*` keywords are not changed by this entry.
