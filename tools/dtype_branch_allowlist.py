# SPDX-License-Identifier: BSD-3-Clause
# ruff: noqa: E501  (one reason per entry, kept on its line so a diff shows one change per site)
"""Allowlist for tools/check_dtype_branches.py.

Key "path::function" -> (class, allowed match count, one-line reason).
CONFIG: legitimate dtype configuration (reason required). MATH: a branch with a different
formula per dtype, the baseline still to be unified. It only shrinks: delete or lower an entry
when its site is unified; the guard fails as stale otherwise. A MATH entry is never added.
"""

ALLOWLIST: dict[str, tuple[str, int, str]] = {
    "src/tengri/__init__.py::<module>": (
        "CONFIG",
        2,
        "enables jax_enable_x64 when JAX_ENABLE_X64 is unset or truthy",
    ),
    "src/tengri/__init__.py::_install_x64_guard": (
        "CONFIG",
        1,
        "x64 import guard install idempotence check",
    ),
    "src/tengri/__init__.py::_install_x64_guard._guarded_update": (
        "CONFIG",
        1,
        "jax.config.update wrapper blocks enabling jax_enable_x64 during import",
    ),
    "src/tengri/__init__.py::_reassert_x64_preference": (
        "CONFIG",
        2,
        "reasserts x64 preference only when the live flag is on",
    ),
    "src/tengri/__init__.py::_remove_x64_guard": (
        "CONFIG",
        1,
        "x64 guard removal idempotence check",
    ),
    "src/tengri/_x64_hold.py::hold_x64_preference": (
        "CONFIG",
        3,
        "snapshots jax_enable_x64 before a lazy import",
    ),
    "src/tengri/bench/__init__.py::_backend_section": (
        "CONFIG",
        1,
        "x64 configuration or its message",
    ),
    "src/tengri/components/_term_shape_table.py::build_term_shape_table": (
        "CONFIG",
        1,
        "each node's shape is evaluated in the process dtype (result_type(float)) before the float64 filter integral",
    ),
    "src/tengri/components/agn/_lbol_reference.py::reference_evaluation": (
        "MATH",
        1,
        "float32 evaluates blocks at reference log_lbol and rescales in log space; float64 uses true log_lbol directly",
    ),
    "src/tengri/components/agn/_template_grid.py::float32_safe_template": (
        "MATH",
        1,
        "float32-only peak rescale of the host table (divided out downstream); peak-normalize in both dtypes",
    ),
    "src/tengri/components/agn/_template_grid.py::scale_by_torus_power": (
        "MATH",
        1,
        "float32 routes through _float32_torus_power (linear vs log10 offset split at -12); float64 linear product",
    ),
    "src/tengri/components/agn/_template_grid.py::scale_to_lbol_native": (
        "MATH",
        1,
        "float32 peak-normalizes integrand with floor=1e-30 and regroups factors; float64 direct l_scale*sed/integral (",
    ),
    "src/tengri/components/agn/_template_grid.py::scale_to_torus_power_native": (
        "MATH",
        1,
        "float32 peak-normalizes and applies power as log10 offset above -12; float64 linear 10**agn_log_lbol*L_sun*f p",
    ),
    "src/tengri/components/agn/_torus_inclination.py::anisotropy_values": (
        "MATH",
        1,
        "float64 uses anisotropy_grid in JAX, float32 uses host NumPy float64 trapezoid (precision guard against subnor",
    ),
    "src/tengri/components/agn/_torus_inclination.py::node_power_scale": (
        "MATH",
        1,
        "float64 takes record powers in-graph, float32 takes them from host float64 (_host_record_powers)",
    ),
    "src/tengri/components/agn/adaf.py::_adaf_mdot_from_lbol": (
        "MATH",
        1,
        "float32 adds _LOG_LSUN_ERG to ln_l (luminosity in L_sun vs erg/s)",
    ),
    "src/tengri/components/agn/adaf.py::_adaf_mdot_of_log_lbol": (
        "MATH",
        1,
        "float32 passes 10**agn_log_lbol in L_sun with float32=True; float64 passes *_LSUN_ERG in erg/s",
    ),
    "src/tengri/components/agn/adaf.py::_adaf_solver_tol": (
        "CONFIG",
        1,
        "tolerance from finfo(dtype).eps: 1000*eps in float64, 500*eps in float32",
    ),
    "src/tengri/components/agn/adaf.py::_bracketed_secant": (
        "CONFIG",
        1,
        "polish passes n_polish = 1 in float64, 2 in float32 (from eps)",
    ),
    "src/tengri/components/agn/adaf.py::adaf_accretion_diagnostics": (
        "MATH",
        2,
        "dtype configuration, not a different formula",
    ),
    "src/tengri/components/agn/adaf.py::adaf_scalar_state": (
        "MATH",
        2,
        "_f32 selects the L_sun (log) mdot solve route",
    ),
    "src/tengri/components/agn/blocks/_ledger.py::_closes_on": (
        "CONFIG",
        1,
        "closure tolerance LEDGER_CLOSURE_RTOL_FLOAT32 (float32) vs LEDGER_CLOSURE_RTOL (float64)",
    ),
    "src/tengri/components/agn/blocks/torus_library_transmission.py::_log_table": (
        "CONFIG",
        1,
        "table cast to result_type(float) (promoted to float64 under x64) before log; else native dtype",
    ),
    "src/tengri/components/agn/disc.py::_apply_euv_tail": (
        "MATH",
        1,
        "float32 peak-factors the amplitude via stop-gradient peak; float64 direct amplitude (algebraically equal regro",
    ),
    "src/tengri/components/agn/disc.py::_compute_bh_params": (
        "MATH",
        1,
        "float32 mdot = _LSUN_OVER_C2*10**log_lbol/diss; float64 10**log_lbol*L_sun/(diss*c^2)",
    ),
    "src/tengri/components/agn/disc.py::_compute_zone_luminosities": (
        "MATH",
        4,
        "log10_bol_shape in L_sun (float32) vs erg/s (float64, adds _LOG10_LSUN_ERG)",
    ),
    "src/tengri/components/agn/disc.py::_compute_zone_radii": (
        "MATH",
        1,
        "float32 calls _r_hot_bisect(..., float32=True) (L_sun/log path); float64 default erg/s",
    ),
    "src/tengri/components/agn/disc.py::_hot_flow_luminosity": (
        "MATH",
        1,
        "float32 L_hot in L_sun (_L_EDD_1MSUN_LSUN); float64 in erg/s (_pow10(log10_l_edd))",
    ),
    "src/tengri/components/agn/disc.py::_l_seed_geometric": (
        "MATH",
        1,
        "float32 folds 1/L_sun into surface flux (L_sun units); float64 erg/s",
    ),
    "src/tengri/components/agn/disc.py::_nt_l0": (
        "MATH",
        1,
        "float32 computes L_0 from log10 sums in L_sun; float64 direct 4 pi r^2 sigma T^4 in erg/s",
    ),
    "src/tengri/components/agn/disc.py::kubota_done_disc": (
        "MATH",
        3,
        "_f32 switch selecting all float32 (log-space/L_sun) sub-paths vs float64 linear",
    ),
    "src/tengri/components/agn/disc.py::multicolor_disc": (
        "MATH",
        2,
        "float32 forms lambda_Edd, mdot, t_in in log10 space; float64 linear",
    ),
    "src/tengri/components/agn/disc.py::multicolor_disc._disc_bol_lsun": (
        "MATH",
        1,
        "float32 measures T in units of _T_BOL_NORM with regrouped constants; float64 direct T**4 expression",
    ),
    "src/tengri/components/agn/grahsp/component.py::GRAHSPSEDComponent._at_evaluation_scale": (
        "MATH",
        1,
        "float32 evaluates at fixed L5100_REFERENCE_ERG_S and rescales in log space; float64 forms 10**log_l5100 linear",
    ),
    "src/tengri/components/agn/grahsp/templates.py::_StaticAxis.__init__": (
        "CONFIG",
        1,
        "dtype configuration, not a different formula",
    ),
    "src/tengri/components/agn/skirtor_model.py::_native_publication_wave": (
        "CONFIG",
        1,
        "size or tolerance chosen from the dtype width",
    ),
    "src/tengri/components/dust/astrodust_hd23.py::_f64": (
        "CONFIG",
        1,
        "HDF5 dataset always read as float64 under enable_x64(True), ignoring session precision",
    ),
    "src/tengri/components/dust/dust_analytic_precompute.py::<module>": (
        "CONFIG",
        1,
        "_FLOAT64_TINY = np.finfo(np.float64).tiny — fixed f64 floor for log(maximum(x, tiny))",
    ),
    "src/tengri/components/dust/emission/templates/astrodust.py::AstrodustIRSEDComponent.load": (
        "CONFIG",
        2,
        "out_dtype = jnp.result_type(float): f64 intermediate results cast back to the session dtype",
    ),
    "src/tengri/components/igm/_subband_cache.py::band_factor_key": (
        "CONFIG",
        1,
        "same: the x64 flag is part of the band-factor cache key",
    ),
    "src/tengri/components/igm/_subband_cache.py::cache_key": (
        "CONFIG",
        1,
        "session jax_enable_x64 is a key field: f32 and f64 sessions never share a cache entry",
    ),
    "src/tengri/components/igm/_subband_cache.py::exact_fold_key": (
        "CONFIG",
        1,
        "same: the x64 flag is part of the exact-fold cache key",
    ),
    "src/tengri/components/nebular/_default_nitrogen.py::default_nitrogen_offset": (
        "CONFIG",
        1,
        "same widest-enabled-float canonicalisation inside the jitted relation",
    ),
    "src/tengri/components/nebular/_default_nitrogen.py::relation_offset": (
        "CONFIG",
        1,
        "the relation is evaluated in result_type(float) so its rounding does not depend on caller vectorisation",
    ),
    "src/tengri/components/nebular/_shared.py::sanitize_qh_table": (
        "CONFIG",
        2,
        "ceiling from finfo(result_type(qh_raw)).max: a float32 build raises QHTableOverflowError, in float64 the condi",
    ),
    "src/tengri/components/nebular/cue.py::CueBackend._warn_if_shape_outside_trained_box": (
        "CONFIG",
        1,
        "nothing by dtype: fixed float64 diagnostics, finfo(float64).tiny only guards a divide by zero",
    ),
    "src/tengri/components/nebular/cue.py::_load_cue_weights_eager": (
        "CONFIG",
        1,
        "float32 emulator arrays widened to float64 once at load; process dtype applied at the device boundary",
    ),
    "src/tengri/components/nebular/ionizing_fit.py::_segment_stats": (
        "CONFIG",
        2,
        'nothing 32-vs-64: the test is "is the input floating at all"; a floating input keeps its own dtype',
    ),
    "src/tengri/components/nebular/ionizing_spectrum.py::_computation_dtype": (
        "CONFIG",
        1,
        "casts to the working float dtype",
    ),
    "src/tengri/components/nebular/ionizing_spectrum.py::fit_ionizing_spectrum": (
        "CONFIG",
        2,
        "forces jax.enable_x64(True) for the fit regardless of session precision",
    ),
    "src/tengri/components/nebular/nebular_grid_dust_build.py::_check_conservation": (
        "CONFIG",
        1,
        "tolerance max(1e-8, 8*eps*sqrt(n)) with eps from whole.dtype: 1e-8 floor in f64, ~1e-4 in f32",
    ),
    "src/tengri/components/nebular/nebular_grid_per_age_read.py::_composite_fields": (
        "CONFIG",
        1,
        "the whole window is built in the process dtype instead of a hard-coded float32",
    ),
    "src/tengri/components/nebular/shock_model.py::ShockNebular._band_table_bands": (
        "MATH",
        1,
        "f32 adds _SHOCK_LHA_LOG_REF to the bands; f64 leaves them absolute",
    ),
    "src/tengri/components/nebular/shock_model.py::ShockNebular._halpha_anchor": (
        "MATH",
        3,
        "the _f32 gate is set from sed_in.dtype == jnp.float32: dtype configuration consumed by the branches below",
    ),
    "src/tengri/components/nebular/shock_model.py::ShockNebular._log_line_lums": (
        "MATH",
        1,
        "f32 shifts every log line luminosity by SHOCK_LHA_LOG_REF; f64 absolute",
    ),
    "src/tengri/components/nebular/shock_model.py::ShockNebular.predict": (
        "MATH",
        1,
        "f32 applies apply_log10_scale(shock_sed, ref); f64 adds the SED unscaled",
    ),
    "src/tengri/components/radio/radio_dpl_model.py::RadioDPL.predict": (
        "MATH",
        1,
        "f32: kernels are handed the log companions log_L_ir/log_L_agn_bol (the linear ~1e44 is inf); f64: logs withhel",
    ),
    "src/tengri/components/stellar/age_boundary.py::_safe_fraction": (
        "CONFIG",
        1,
        "floor finfo(total.dtype).eps ** 2 * max(total) — eps differs by dtype",
    ),
    "src/tengri/components/stellar/age_boundary.py::survival_cell_mean": (
        "CONFIG",
        1,
        "floor jnp.maximum(lo, finfo(lo.dtype).tiny) — f32 vs f64 tiny",
    ),
    "src/tengri/components/stellar/component.py::StellarSEDComponent._composite_population": (
        "CONFIG",
        2,
        "total_mass cast to result_type(float) before log10 (avoids f32 overflow of ~1e42)",
    ),
    "src/tengri/components/stellar/component.py::StellarSEDComponent._precompute_spectrum": (
        "CONFIG",
        1,
        "size or tolerance chosen from the dtype width",
    ),
    "src/tengri/components/stellar/component.py::StellarSEDComponent.compute_log_L_lyc_age": (
        "CONFIG",
        1,
        "same result_type(float) cast for log10_scale",
    ),
    "src/tengri/components/stellar/component.py::StellarSEDComponent.compute_log_nion": (
        "CONFIG",
        1,
        "same result_type(float) cast for log10_scale",
    ),
    "src/tengri/components/stellar/component.py::_power_of_two_scale": (
        "CONFIG",
        1,
        "bitmask width: uint64/0x7FF… vs uint32/0x7F800000 per dtype for the power-of-two scale",
    ),
    "src/tengri/components/stellar/sps/dsps_wrapper.py::_load_float": (
        "CONFIG",
        1,
        "HDF5 dataset cast to dtype or result_type(float) — working-precision boundary cast",
    ),
    "src/tengri/components/stellar/sps/dsps_wrapper.py::_resolve_ssp_resolution": (
        "CONFIG",
        2,
        "sigma cast to result_type(float)",
    ),
    "src/tengri/components/stellar/sps/dsps_wrapper.py::canonical_dsps_kwargs": (
        "CONFIG",
        1,
        "checks that an argument is a float array",
    ),
    "src/tengri/components/stellar/sps/dsps_wrapper.py::load_ssp_data": (
        "CONFIG",
        2,
        "ssp_flux cast to dtype or result_type(float) — working-precision boundary cast",
    ),
    "src/tengri/components/stellar/sps/nebular_pairing.py::_axis_rtol": (
        "CONFIG",
        1,
        "tolerance eps = max(finfo(dtype).eps) across arrays — f32 vs f64 rtol",
    ),
    "src/tengri/components/stellar/sps/precompute.py::_ztable_cache_key": (
        "CONFIG",
        1,
        "cache key records jax_enable_x64 so float32/float64 entries are not shared",
    ),
    "src/tengri/components/stellar/sps/precompute.py::precompute_spectrum_lattice": (
        "CONFIG",
        1,
        "cell means built under enable_x64(True), cast back to the session dtype at the end",
    ),
    "src/tengri/components/xray/xray.py::xray_hotgas": (
        "MATH",
        1,
        "f32 divides the 8.3e38 constant by the band integral in log space; f64 keeps the literal expression",
    ),
    "src/tengri/components/xray/xray.py::xray_xrb_terms": (
        "MATH",
        1,
        "f32 folds the band integral into the exponent (pow10(log L - log10 band)); f64 divides by the literal band int",
    ),
    "src/tengri/facade.py::doctor": (
        "CONFIG",
        3,
        "doctor() reads jax_enable_x64 (on = OK, off = DISABLED)",
    ),
    "src/tengri/forward/sed_model.py::<module>": (
        "CONFIG",
        1,
        "module-level node-coincidence slack fixed at eps(float32) used for every precision",
    ),
    "src/tengri/forward/sed_model.py::SEDModel.__init__": (
        "CONFIG",
        2,
        "forward_dtype accepted only as float64 or float32",
    ),
    "src/tengri/forward/sed_model.py::SEDModel._in_forward_dtype": (
        "CONFIG",
        1,
        "_in_forward_dtype passes float64 tree through, casts float32 output tree",
    ),
    "src/tengri/forward/sed_model.py::SEDModel._init_multiwavelength": (
        "CONFIG",
        1,
        "casts to the working float dtype",
    ),
    "src/tengri/forward/sed_model.py::SEDModel.compile_signature": (
        "CONFIG",
        1,
        "compile signature keys the x64 session flag",
    ),
    "src/tengri/forward/sed_model.py::_agn_lbol_probe_passed": (
        "CONFIG",
        1,
        "float32 AGN log-Lbol probe verdict also inherits a cached float64 pass, not vice versa",
    ),
    "src/tengri/forward/sed_model.py::_cast_floats": (
        "CONFIG",
        1,
        "_cast_floats casts only floating leaves to the boundary dtype",
    ),
    "src/tengri/forward/sed_model.py::_snap_to_nebular_catalog": (
        "CONFIG",
        1,
        "casts to the working float dtype",
    ),
    "src/tengri/inference/_hierarchical_flat.py::build_flat_problem.prior_transform": (
        "CONFIG",
        2,
        "ndtri lower clip at tiny(cube dtype): 1.18e-38 float32 vs 2.2e-308 float64",
    ),
    "src/tengri/inference/backends/laplace.py::_expansion_in_float64": (
        "CONFIG",
        1,
        "float32 curvature decline re-runs Laplace inside jax.enable_x64(True)",
    ),
    "src/tengri/inference/backends/laplace.py::_expansion_in_float64.as_float64.cast": (
        "CONFIG",
        1,
        "float32-dtype leaves promoted to float64 before the curvature re-expansion",
    ),
    "src/tengri/inference/backends/laplace.py::run_laplace": (
        "CONFIG",
        2,
        "float32 Hessian triggers eps*cond check and possible float64 re-expansion",
    ),
    "src/tengri/inference/backends/map_dispatch.py::_bar_reachable": (
        "CONFIG",
        1,
        "decrement-bar reachability test uses eps(dtype); unreachable in float32",
    ),
    "src/tengri/inference/backends/map_dispatch.py::_round_off_bar": (
        "CONFIG",
        1,
        "round-off bar uses eps(dtype), ~9 decades larger in float32",
    ),
    "src/tengri/inference/backends/mcmc/raytrace.py::UpdateV": (
        "CONFIG",
        1,
        "zero scalar literal typed float64 vs float32 to match momentum dtype (value identical)",
    ),
    "src/tengri/inference/backends/vi/native.py::_cg_eps": (
        "CONFIG",
        1,
        "CG relative-tolerance floor 6*eps of working dtype (float32 vs float64)",
    ),
    "src/tengri/inference/backends/vi/native.py::_cg_tiny": (
        "CONFIG",
        1,
        "CG absolute-residual floor 6*tiny of working dtype (float32 vs float64)",
    ),
    "src/tengri/inference/fitter.py::_corner_estimate": (
        "CONFIG",
        1,
        "host float64 finfo tiny used as flux denominator floor (no dtype branch)",
    ),
    "src/tengri/inference/fitter.py::_lut_forward_bias": (
        "CONFIG",
        1,
        "host float64 finfo tiny used as relative-bias denominator floor",
    ),
    "src/tengri/inference/fitter.py::_warn_if_lut_bias_amplified": (
        "CONFIG",
        1,
        "host float64 finfo tiny used as SNR noise floor",
    ),
    "src/tengri/inference/jit_engine.py::build_jit_engine": (
        "CONFIG",
        2,
        "CG tolerance pinned to 6*eps(float64); effectively 0 residual floor in float32",
    ),
    "src/tengri/inference/mass_profile.py::_classify_nonproportional": (
        "CONFIG",
        1,
        "affine-vs-nonlinear tolerance floor 1e4*eps(pred dtype)",
    ),
    "src/tengri/inference/mass_profile.py::_linearity_max_deviation": (
        "CONFIG",
        1,
        "linearity tolerance floor 1e4*eps(pred dtype), 1e-13 in float64 vs ~1e-3 in float32",
    ),
    "src/tengri/inference/mass_profile.py::_quad_nodes": (
        "CONFIG",
        1,
        "quadrature window ulp floor 4*eps(center dtype)*|center| (~1e9x larger in float32)",
    ),
    "src/tengri/inference/newton.py::newton_polish": (
        "CONFIG",
        1,
        "Stopping resolution eps(position dtype)*|loss| (float32 loss change ignored at ~1e-7)",
    ),
    "src/tengri/inference/newton.py::newton_trial_steps": (
        "CONFIG",
        1,
        "Eigenvalue damping floor eps(abs_eigenvalues dtype)*max eigenvalue",
    ),
    "src/tengri/observation/spectrum.py::_lattice_nodes": (
        "CONFIG",
        1,
        "casts to the working float dtype",
    ),
    "src/tengri/observation/spectrum.py::lattice_box_split_kms": (
        "CONFIG",
        1,
        "casts to the working float dtype",
    ),
    "src/tengri/observation/spectrum.py::lattice_centers": (
        "CONFIG",
        1,
        "casts to the working float dtype",
    ),
    "src/tengri/utils/blackbody.py::planck_bnu_nu": (
        "CONFIG",
        1,
        "casts to the working float dtype",
    ),
    "src/tengri/utils/blackbody.py::planck_bnu_wave": (
        "CONFIG",
        1,
        "casts to the working float dtype",
    ),
    "src/tengri/utils/devices.py::check_resources": (
        "CONFIG",
        3,
        "check_resources warns only when x64 is disabled",
    ),
    "src/tengri/utils/devices.py::print_device_info": (
        "CONFIG",
        1,
        "print_device_info prints 64-bit Yes vs No",
    ),
    "src/tengri/utils/devices.py::setup_jax": ("CONFIG", 3, "x64 configuration or its message"),
    "src/tengri/utils/grid_interp.py::_window_eval_axis0": (
        "CONFIG",
        1,
        "exponent clamp limit = maxexp(ys dtype)-3 (127 vs 1023 bounds)",
    ),
    "src/tengri/utils/interpolation.py::_check_axis_contract": (
        "CONFIG",
        1,
        "checks that an argument is a float array",
    ),
    "src/tengri/utils/interpolation.py::_check_uniform": (
        "CONFIG",
        1,
        "checks that an argument is a float array",
    ),
    "src/tengri/utils/interpolation.py::_uniform_rtol": (
        "CONFIG",
        1,
        "uniform-grid rtol floored at 8*eps(grid dtype)*scale/d0 (1e-9 floor in float64)",
    ),
    "src/tengri/utils/interpolation.py::compute_grid_weights": (
        "CONFIG",
        2,
        "non-uniformity tolerance 64*eps(grid dtype)*grid scale (float32 ~1e7x looser)",
    ),
    "src/tengri/utils/interpolation.py::concrete_canonical_numpy": (
        "CONFIG",
        2,
        "dtype configuration, not a different formula",
    ),
    "src/tengri/utils/masked_pchip.py::_masked_pchip_core": (
        "CONFIG",
        1,
        "casts to the working float dtype",
    ),
    "src/tengri/utils/scale.py::force_sed_unit_log10": (
        "CONFIG",
        1,
        "definition of the static SED-unit predicate",
    ),
    "src/tengri/utils/scale.py::is_float32_arithmetic": (
        "CONFIG",
        2,
        "definition of the static SED-unit predicate",
    ),
    "src/tengri/utils/scale.py::representable_denominator": (
        "CONFIG",
        1,
        "representable_denominator floor sqrt(tiny(working dtype)): inert for >=1e-30 in float64",
    ),
    "src/tengri/utils/scale.py::representable_exponent": (
        "CONFIG",
        2,
        "working float dtype resolved to build the finfo ceiling",
    ),
    "src/tengri/utils/scale.py::representable_floor": (
        "CONFIG",
        1,
        "representable_floor clips literal up to tiny(working dtype): inert in float64, raises to 1.18e-38 in float32",
    ),
    "src/tengri/utils/scale.py::sed_unit_log10": (
        "CONFIG",
        2,
        "definition of the static SED-unit predicate",
    ),
}
