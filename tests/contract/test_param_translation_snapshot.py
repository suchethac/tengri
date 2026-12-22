# SPDX-License-Identifier: BSD-3-Clause
"""Snapshot of the public-to-internal translation table (#3296).

``_build_param_map`` is the translation table. These tests pin its output for four
specs built through the grammar alone: every public name maps to the same internal
name, unit scale and offset, and the seeded prior draw keeps its name order and
count. A changed scale, a changed offset or a reordered draw fails here first.
Float values of the draw are not pinned, so platform last-bit differences do not
move the snapshot.

The non-SFH and evolving-alpha translation tables are views of the registry (#3296).
Their values and key sets are pinned here against literal copies. The iteration order
of the derived views is not a contract: it follows registry order, and the forward
outputs and compile signatures do not depend on it.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

from tengri import FREE, Fixed
from tengri.components.stellar.sfh.met_registry import MET_REGISTRY
from tengri.parameters import translate
from tengri.parameters.groups import parse_groups
from tengri.parameters.registry import registry
from tengri.parameters.translate import _build_param_map
from tengri.utils.physics_constants import LOG10_ZSUN
from tests._cpu import CUE_REFERENCE_CPU, cpu_model

pytestmark = pytest.mark.contract

DUST = {"type": "two_component", "law": "calzetti", "all_params": FREE}


def _spec(case):
    return parse_groups(**_SPEC_GROUPS[case])


_SPEC_GROUPS = {
    "a_dpl_calzetti": {
        "sfh": {"type": "dpl", "all_params": FREE},
        "dust_attenuation": DUST,
        "redshift": Fixed(0.1),
    },
    "b_dpl_cue": {
        "sfh": {"type": "dpl", "all_params": FREE},
        "dust_attenuation": DUST,
        "neb": {"type": "cue", "all_params": FREE},
        "redshift": Fixed(0.1),
    },
    "c_continuity": {
        "sfh": {"type": "continuity", "all_params": FREE},
        "dust_attenuation": DUST,
        "redshift": Fixed(0.1),
    },
    "d_dpl_agn": {
        "sfh": {"type": "dpl", "all_params": FREE},
        "dust_attenuation": DUST,
        "agn": {"type": "composable", "disc": {"type": "powerlaw"}, "all_params": FREE},
        "redshift": Fixed(0.1),
    },
}


_DPL_TWO_COMPONENT_MAP = {
    "sfh_dpl_alpha": ("alpha", 1.0, 0.0),
    "sfh_dpl_beta": ("beta", 1.0, 0.0),
    "sfh_dpl_tau_gyr": ("tau", 1000000000.0, 0.0),
    "sfh_dpl_age_gyr": ("age", 1000000000.0, 0.0),
    "sfh_dpl_age_frac": ("sfh_dpl_age_frac", 1.0, 0.0),
    "sfh_dpl_log_total_mass": ("log_total_mass", 1.0, 0.0),
    "met_logzsol": ("log_z_abs", 1.0, -1.8477116556169435),
    "met_alpha_fe": ("alpha_fe", 1.0, 0.0),
    "dust_tau_bc": ("tau_bc", 1.0, 0.0),
    "dust_tau_diff": ("tau_diff", 1.0, 0.0),
    "dust_slope": ("dust_slope", 1.0, 0.0),
    "redshift": ("redshift", 1.0, 0.0),
    "noise_frac_cal": ("noise_frac_cal", 1.0, 0.0),
    "dust_f_obscuration": ("f_obscuration", 1.0, 0.0),
    "dust_bump_strength": ("dust_bump_strength", 1.0, 0.0),
    "dust_delta": ("dust_delta", 1.0, 0.0),
    "dust_Rv": ("dust_Rv", 1.0, 0.0),
    "noise_dof": ("noise_dof", 1.0, 0.0),
    "sigma_v_kms": ("sigma_v_kms", 1.0, 0.0),
    "lsf_scale": ("lsf_scale", 1.0, 0.0),
    "neb_logZ_gas": ("neb_logZ_gas", 1.0, -1.8477116556169435),
    "met_logzsol_0": ("log_z_abs_initial", 1.0, -1.8477116556169435),
    "met_logzsol_final": ("log_z_abs_final", 1.0, -1.8477116556169435),
    "met_alpha_fe_old": ("alpha_fe_old", 1.0, 0.0),
    "met_alpha_fe_young": ("alpha_fe_young", 1.0, 0.0),
    "agn_lum_ratio": ("agn_lum_ratio", 1.0, 0.0),
    "agn_log_lbol": ("agn_log_lbol", 1.0, 0.0),
    "agn_alpha": ("agn_alpha", 1.0, 0.0),
    "agn_T_torus": ("agn_T_torus", 1.0, 0.0),
    "agn_tau_torus": ("agn_tau_torus", 1.0, 0.0),
    "agn_tau": ("agn_tau", 1.0, 0.0),
    "agn_torus_frac": ("agn_torus_frac", 1.0, 0.0),
    "agn_log_mbh": ("agn_log_mbh", 1.0, 0.0),
    "agn_log_ledd": ("agn_log_ledd", 1.0, 0.0),
    "agn_ebv_disc": ("agn_ebv_disc", 1.0, 0.0),
    "agn_log_mdot": ("agn_log_mdot", 1.0, 0.0),
    "agn_adaf_alpha": ("agn_adaf_alpha", 1.0, 0.0),
    "agn_adaf_beta": ("agn_adaf_beta", 1.0, 0.0),
    "agn_adaf_delta": ("agn_adaf_delta", 1.0, 0.0),
    "agn_astar": ("agn_astar", 1.0, 0.0),
    "agn_tau_skirtor": ("agn_tau_skirtor", 1.0, 0.0),
    "agn_p_skirtor": ("agn_p_skirtor", 1.0, 0.0),
    "agn_q_skirtor": ("agn_q_skirtor", 1.0, 0.0),
    "agn_oa_skirtor": ("agn_oa_skirtor", 1.0, 0.0),
    "agn_radius_ratio": ("agn_radius_ratio", 1.0, 0.0),
    "agn_inc_deg": ("agn_cos_inc", 1.0, 0.0),
    "agn_a_cat3d": ("agn_a_cat3d", 1.0, 0.0),
    "agn_fwd_cat3d": ("agn_fwd_cat3d", 1.0, 0.0),
    "agn_log_nh_silva": ("agn_log_nh_silva", 1.0, 0.0),
    "agn_tv_skirtor": ("agn_tv_skirtor", 1.0, 0.0),
    "agn_oa_nenkova": ("agn_oa_nenkova", 1.0, 0.0),
    "agn_tv_nenkova": ("agn_tv_nenkova", 1.0, 0.0),
    "agn_a_cat3d_lowfwd": ("agn_a_cat3d_lowfwd", 1.0, 0.0),
    "agn_fwd_cat3d_lowfwd": ("agn_fwd_cat3d_lowfwd", 1.0, 0.0),
    "agn_theta_torus": ("agn_theta_torus", 1.0, 0.0),
    "agn_fritz_r_ratio": ("agn_fritz_r_ratio", 1.0, 0.0),
    "agn_fritz_tau": ("agn_fritz_tau", 1.0, 0.0),
    "agn_fritz_beta": ("agn_fritz_beta", 1.0, 0.0),
    "agn_fritz_gamma": ("agn_fritz_gamma", 1.0, 0.0),
    "agn_fritz_oa": ("agn_fritz_oa", 1.0, 0.0),
    "agn_a_spin": ("agn_a_spin", 1.0, 0.0),
    "agn_T_hot": ("agn_T_hot", 1.0, 0.0),
    "agn_T_warm": ("agn_T_warm", 1.0, 0.0),
    "agn_frac_hot": ("agn_frac_hot", 1.0, 0.0),
    "agn_f_hard": ("agn_f_hard", 1.0, 0.0),
    "agn_gamma_warm": ("agn_gamma_warm", 1.0, 0.0),
    "agn_kt_warm": ("agn_kt_warm", 1.0, 0.0),
    "agn_gamma_hard": ("agn_gamma_hard", 1.0, 0.0),
    "agn_kt_hot": ("agn_kt_hot", 1.0, 0.0),
    "agn_r_warm_ratio": ("agn_r_warm_ratio", 1.0, 0.0),
    "agn_polar_ebv": ("agn_polar_ebv", 1.0, 0.0),
    "agn_polar_T": ("agn_polar_T", 1.0, 0.0),
    "agn_polar_beta": ("agn_polar_beta", 1.0, 0.0),
    "agn_polar_oa": ("agn_polar_oa", 1.0, 0.0),
    "agn_blr_cf": ("agn_blr_cf", 1.0, 0.0),
    "agn_nlr_cf": ("agn_nlr_cf", 1.0, 0.0),
    "agn_nlr_line_efficiency": ("agn_nlr_line_efficiency", 1.0, 0.0),
    "agn_nlr_fwhm_kms": ("agn_nlr_fwhm_kms", 1.0, 0.0),
    "agn_nlr_alpha_pl": ("agn_nlr_alpha_pl", 1.0, 0.0),
    "agn_nlr_logU": ("agn_nlr_logU", 1.0, 0.0),
    "agn_nlr_logn": ("agn_nlr_logn", 1.0, 0.0),
    "agn_nlr_logZ": ("agn_nlr_logZ", 1.0, 0.0),
    "agn_nlr_xi_d": ("agn_nlr_xi_d", 1.0, 0.0),
    "agn_blr_line_efficiency": ("agn_blr_line_efficiency", 1.0, 0.0),
    "agn_blr_logU": ("agn_blr_logU", 1.0, 0.0),
    "agn_blr_logn": ("agn_blr_logn", 1.0, 0.0),
    "agn_blr_logZ": ("agn_blr_logZ", 1.0, 0.0),
    "agn_fe2_strength": ("agn_fe2_strength", 1.0, 0.0),
    "agn_grahsp_log_l5100": ("agn_grahsp_log_l5100", 1.0, 0.0),
    "agn_grahsp_uvslope": ("agn_grahsp_uvslope", 1.0, 0.0),
    "agn_grahsp_plslope": ("agn_grahsp_plslope", 1.0, 0.0),
    "agn_grahsp_plbendloc_nm": ("agn_grahsp_plbendloc_nm", 1.0, 0.0),
    "agn_grahsp_plbendwidth": ("agn_grahsp_plbendwidth", 1.0, 0.0),
    "agn_grahsp_cutoff_nm": ("agn_grahsp_cutoff_nm", 1.0, 0.0),
    "agn_grahsp_a_lines": ("agn_grahsp_a_lines", 1.0, 0.0),
    "agn_grahsp_a_feii": ("agn_grahsp_a_feii", 1.0, 0.0),
    "agn_grahsp_linewidth_kms": ("agn_grahsp_linewidth_kms", 1.0, 0.0),
    "agn_grahsp_fcov": ("agn_grahsp_fcov", 1.0, 0.0),
    "agn_grahsp_si": ("agn_grahsp_si", 1.0, 0.0),
    "agn_grahsp_cool_lam_um": ("agn_grahsp_cool_lam_um", 1.0, 0.0),
    "agn_grahsp_cool_width": ("agn_grahsp_cool_width", 1.0, 0.0),
    "agn_grahsp_hot_lam_um": ("agn_grahsp_hot_lam_um", 1.0, 0.0),
    "agn_grahsp_hot_width": ("agn_grahsp_hot_width", 1.0, 0.0),
    "agn_grahsp_hot_fcov": ("agn_grahsp_hot_fcov", 1.0, 0.0),
    "agn_grahsp_ebv": ("agn_grahsp_ebv", 1.0, 0.0),
    "agn_grahsp_ebv_agn": ("agn_grahsp_ebv_agn", 1.0, 0.0),
    "agn_grahsp_a_bc": ("agn_grahsp_a_bc", 1.0, 0.0),
    "agn_grahsp_tor_temp": ("agn_grahsp_tor_temp", 1.0, 0.0),
    "agn_grahsp_tor_cutoff_um": ("agn_grahsp_tor_cutoff_um", 1.0, 0.0),
    "agn_cigale_disk_delta": ("agn_cigale_disk_delta", 1.0, 0.0),
    "agn_cigale_adaf_delta": ("agn_cigale_adaf_delta", 1.0, 0.0),
    "agn_ir_frac": ("agn_ir_frac", 1.0, 0.0),
    "agn_T_max": ("agn_T_max", 1.0, 0.0),
    "agn_delta": ("agn_delta", 1.0, 0.0),
    "agn_bcnorm": ("agn_bcnorm", 1.0, 0.0),
    "agn_ebv": ("agn_ebv", 1.0, 0.0),
    "agn_grahsp_netzer_log_mbh": ("agn_grahsp_netzer_log_mbh", 1.0, 0.0),
    "agn_grahsp_netzer_spin": ("agn_grahsp_netzer_spin", 1.0, 0.0),
    "agn_grahsp_netzer_log_mdot": ("agn_grahsp_netzer_log_mdot", 1.0, 0.0),
    "dust_tau_neb": ("dust_tau_neb", 1.0, 0.0),
    "dust_slope_bc": ("dust_slope_bc", 1.0, 0.0),
    "dust_slope_diff": ("dust_slope_diff", 1.0, 0.0),
    "dust_slope_neb": ("dust_slope_neb", 1.0, 0.0),
    "dust_bump_strength_bc": ("dust_bump_strength_bc", 1.0, 0.0),
    "dust_bump_strength_diff": ("dust_bump_strength_diff", 1.0, 0.0),
    "dust_bump_strength_neb": ("dust_bump_strength_neb", 1.0, 0.0),
    "dust_delta_bc": ("dust_delta_bc", 1.0, 0.0),
    "dust_delta_diff": ("dust_delta_diff", 1.0, 0.0),
    "dust_delta_neb": ("dust_delta_neb", 1.0, 0.0),
    "dust_Rv_bc": ("dust_Rv_bc", 1.0, 0.0),
    "dust_Rv_diff": ("dust_Rv_diff", 1.0, 0.0),
    "dust_Rv_neb": ("dust_Rv_neb", 1.0, 0.0),
    "dust_c1": ("dust_c1", 1.0, 0.0),
    "dust_c2": ("dust_c2", 1.0, 0.0),
    "dust_c3": ("dust_c3", 1.0, 0.0),
    "dust_c4": ("dust_c4", 1.0, 0.0),
    "dust_bump_x0": ("dust_bump_x0", 1.0, 0.0),
    "dust_bump_gamma": ("dust_bump_gamma", 1.0, 0.0),
    "dust_tea_slope": ("dust_tea_slope", 1.0, 0.0),
    "dust_tea_bump": ("dust_tea_bump", 1.0, 0.0),
    "dust_T": ("dust_T", 1.0, 0.0),
    "dust_beta_ir": ("dust_beta_ir", 1.0, 0.0),
    "dust_lambda_0_um": ("dust_lambda_0_um", 1.0, 0.0),
    "dust_alpha_mir": ("dust_alpha_mir", 1.0, 0.0),
    "dust_alpha_dale": ("dust_alpha_dale", 1.0, 0.0),
    "dust_umin": ("dust_umin", 1.0, 0.0),
    "dust_gamma_dl": ("dust_gamma_dl", 1.0, 0.0),
    "dust_qpah": ("dust_qpah", 1.0, 0.0),
    "dust_alpha_dl14": ("dust_alpha_dl14", 1.0, 0.0),
    "dust_eta_balance": ("dust_eta_balance", 1.0, 0.0),
    "dust_T_warm": ("dust_T_warm", 1.0, 0.0),
    "dust_T_cold": ("dust_T_cold", 1.0, 0.0),
    "dust_f_cold": ("dust_f_cold", 1.0, 0.0),
    "dust_L_agn_ir": ("dust_L_agn_ir", 1.0, 0.0),
    "dust_beta_warm": ("dust_beta_warm", 1.0, 0.0),
    "dust_beta_cold": ("dust_beta_cold", 1.0, 0.0),
    "dust_qhac": ("dust_qhac", 1.0, 0.0),
    "dust_log_ssfr": ("dust_log_ssfr", 1.0, 0.0),
    "dust_lgU": ("dust_lgU", 1.0, 0.0),
    "dust_alpha": ("dust_alpha", 1.0, 0.0),
    "dust_frac_agn": ("dust_frac_agn", 1.0, 0.0),
    "dust_f_pah": ("dust_f_pah", 1.0, 0.0),
    "dust_epsilon_mbb": ("dust_epsilon_mbb", 1.0, 0.0),
    "dust_log_L_ir": ("dust_log_L_ir", 1.0, 0.0),
    "dust_tau_v": ("dust_tau_v", 1.0, 0.0),
    "dust_mu": ("dust_mu", 1.0, 0.0),
    "dla_log_n_hi": ("dla_log_n_hi", 1.0, 0.0),
    "dla_z": ("dla_z", 1.0, 0.0),
    "dla_temp": ("dla_temp", 1.0, 0.0),
    "dla_b_turb": ("dla_b_turb", 1.0, 0.0),
    "igm_z_mid": ("igm_z_mid", 1.0, 0.0),
    "igm_dz": ("igm_dz", 1.0, 0.0),
    "igm_log_nhi": ("igm_log_nhi", 1.0, 0.0),
    "igm_x_HI": ("igm_x_HI", 1.0, 0.0),
    "igm_bubble_mpc": ("igm_bubble_mpc", 1.0, 0.0),
    "neb_log_nH": ("neb_log_nH", 1.0, 0.0),
    "neb_co": ("neb_co", 1.0, 0.0),
    "neb_dno": ("neb_dno", 1.0, 0.0),
    "neb_hbfrac": ("neb_hbfrac", 1.0, 0.0),
    "gas_logn": ("gas_logn", 1.0, 0.0),
    "gas_logno": ("gas_logno", 1.0, 0.0),
    "gas_logco": ("gas_logco", 1.0, 0.0),
    "ionspec_index1": ("ionspec_index1", 1.0, 0.0),
    "ionspec_index2": ("ionspec_index2", 1.0, 0.0),
    "ionspec_index3": ("ionspec_index3", 1.0, 0.0),
    "ionspec_index4": ("ionspec_index4", 1.0, 0.0),
    "ionspec_logLratio1": ("ionspec_logLratio1", 1.0, 0.0),
    "ionspec_logLratio2": ("ionspec_logLratio2", 1.0, 0.0),
    "ionspec_logLratio3": ("ionspec_logLratio3", 1.0, 0.0),
    "eline_sigma_kms": ("eline_sigma_kms", 1.0, 0.0),
    "eline_delta_v_kms": ("eline_delta_v_kms", 1.0, 0.0),
    "eline_aperture_frac": ("eline_aperture_frac", 1.0, 0.0),
    "neb_xi_d": ("neb_xi_d", 1.0, 0.0),
    "neb_co_ratio": ("neb_co_ratio", 1.0, 0.0),
    "neb_logU": ("neb_logU", 1.0, 0.0),
    "neb_fesc": ("neb_fesc", 1.0, 0.0),
    "neb_fesc_lya": ("neb_fesc_lya", 1.0, 0.0),
    "neb_fdust_frac": ("neb_fdust_frac", 1.0, 0.0),
    "neb_dig_frac": ("neb_dig_frac", 1.0, 0.0),
    "neb_dig_delta_logU": ("neb_dig_delta_logU", 1.0, 0.0),
    "shock_frac": ("shock_frac", 1.0, 0.0),
    "shock_log_lhalpha": ("shock_log_lhalpha", 1.0, 0.0),
    "shock_velocity": ("shock_velocity", 1.0, 0.0),
    "shock_log_density": ("shock_log_density", 1.0, 0.0),
    "shock_b_over_sqrt_n": ("shock_b_over_sqrt_n", 1.0, 0.0),
    "shock_logZ_gas": ("shock_logZ_gas", 1.0, 0.0),
    "radio_q_ir": ("radio_q_ir", 1.0, 0.0),
    "radio_alpha_sf": ("radio_alpha_sf", 1.0, 0.0),
    "radio_loudness": ("radio_loudness", 1.0, 0.0),
    "radio_alpha_agn": ("radio_alpha_agn", 1.0, 0.0),
    "radio_T_e": ("radio_T_e", 1.0, 0.0),
    "radio_alpha_ff": ("radio_alpha_ff", 1.0, 0.0),
    "radio_alpha_thin": ("radio_alpha_thin", 1.0, 0.0),
    "radio_alpha_thick": ("radio_alpha_thick", 1.0, 0.0),
    "radio_log_nu_t": ("radio_log_nu_t", 1.0, 0.0),
    "radio_log_nu_cut": ("radio_log_nu_cut", 1.0, 0.0),
    "radio_delv_q0": ("radio_delv_q0", 1.0, 0.0),
    "radio_delv_mass_slope": ("radio_delv_mass_slope", 1.0, 0.0),
    "radio_delv_z_slope": ("radio_delv_z_slope", 1.0, 0.0),
    "radio_mcch_q0": ("radio_mcch_q0", 1.0, 0.0),
    "radio_mcch_mass_slope": ("radio_mcch_mass_slope", 1.0, 0.0),
    "radio_mcch_z_slope": ("radio_mcch_z_slope", 1.0, 0.0),
    "xray_gamma_agn": ("xray_gamma_agn", 1.0, 0.0),
    "xray_delta_alpha_ox": ("xray_delta_alpha_ox", 1.0, 0.0),
    "xray_alpha_ox": ("xray_alpha_ox", 1.0, 0.0),
    "xray_a1": ("xray_a1", 1.0, 0.0),
    "xray_a2": ("xray_a2", 1.0, 0.0),
    "xray_gamma_hmxb": ("xray_gamma_hmxb", 1.0, 0.0),
    "xray_gamma_lmxb": ("xray_gamma_lmxb", 1.0, 0.0),
    "xray_E_cut": ("xray_E_cut", 1.0, 0.0),
    "xray_log_nh": ("xray_log_nh", 1.0, 0.0),
    "xray_alpha_irx": ("xray_alpha_irx", 1.0, 0.0),
    "xray_det_hmxb": ("xray_det_hmxb", 1.0, 0.0),
    "xray_det_lmxb": ("xray_det_lmxb", 1.0, 0.0),
    "agn_xray_gamma": ("agn_xray_gamma", 1.0, 0.0),
    "agn_xray_delta_alpha_ox": ("agn_xray_delta_alpha_ox", 1.0, 0.0),
    "agn_xray_e_cut": ("agn_xray_e_cut", 1.0, 0.0),
    "line_flux_scaling": ("line_flux_scaling", 1.0, 0.0),
    "mol_h2_log_mass": ("mol_h2_log_mass", 1.0, 0.0),
    "mol_h2_slope": ("mol_h2_slope", 1.0, 0.0),
    "mol_h2_log_density": ("mol_h2_log_density", 1.0, 0.0),
    "mol_h2_log_h_ratio": ("mol_h2_log_h_ratio", 1.0, 0.0),
    "mol_h2_opr_frac": ("mol_h2_opr_frac", 1.0, 0.0),
    "mol_h2_tau_si": ("mol_h2_tau_si", 1.0, 0.0),
}

_CONTINUITY_TWO_COMPONENT_MAP = {
    "sfh_cont_log_total_mass": ("log_total_mass", 1.0, 0.0),
    "sfh_cont_ratio_0": ("ratio_0", 1.0, 0.0),
    "sfh_cont_ratio_1": ("ratio_1", 1.0, 0.0),
    "sfh_cont_ratio_2": ("ratio_2", 1.0, 0.0),
    "sfh_cont_ratio_3": ("ratio_3", 1.0, 0.0),
    "sfh_cont_ratio_4": ("ratio_4", 1.0, 0.0),
    "sfh_cont_ratio_5": ("ratio_5", 1.0, 0.0),
    "met_logzsol": ("log_z_abs", 1.0, -1.8477116556169435),
    "met_alpha_fe": ("alpha_fe", 1.0, 0.0),
    "dust_tau_bc": ("tau_bc", 1.0, 0.0),
    "dust_tau_diff": ("tau_diff", 1.0, 0.0),
    "dust_slope": ("dust_slope", 1.0, 0.0),
    "redshift": ("redshift", 1.0, 0.0),
    "noise_frac_cal": ("noise_frac_cal", 1.0, 0.0),
    "dust_f_obscuration": ("f_obscuration", 1.0, 0.0),
    "dust_bump_strength": ("dust_bump_strength", 1.0, 0.0),
    "dust_delta": ("dust_delta", 1.0, 0.0),
    "dust_Rv": ("dust_Rv", 1.0, 0.0),
    "noise_dof": ("noise_dof", 1.0, 0.0),
    "sigma_v_kms": ("sigma_v_kms", 1.0, 0.0),
    "lsf_scale": ("lsf_scale", 1.0, 0.0),
    "neb_logZ_gas": ("neb_logZ_gas", 1.0, -1.8477116556169435),
    "met_logzsol_0": ("log_z_abs_initial", 1.0, -1.8477116556169435),
    "met_logzsol_final": ("log_z_abs_final", 1.0, -1.8477116556169435),
    "met_alpha_fe_old": ("alpha_fe_old", 1.0, 0.0),
    "met_alpha_fe_young": ("alpha_fe_young", 1.0, 0.0),
    "agn_lum_ratio": ("agn_lum_ratio", 1.0, 0.0),
    "agn_log_lbol": ("agn_log_lbol", 1.0, 0.0),
    "agn_alpha": ("agn_alpha", 1.0, 0.0),
    "agn_T_torus": ("agn_T_torus", 1.0, 0.0),
    "agn_tau_torus": ("agn_tau_torus", 1.0, 0.0),
    "agn_tau": ("agn_tau", 1.0, 0.0),
    "agn_torus_frac": ("agn_torus_frac", 1.0, 0.0),
    "agn_log_mbh": ("agn_log_mbh", 1.0, 0.0),
    "agn_log_ledd": ("agn_log_ledd", 1.0, 0.0),
    "agn_ebv_disc": ("agn_ebv_disc", 1.0, 0.0),
    "agn_log_mdot": ("agn_log_mdot", 1.0, 0.0),
    "agn_adaf_alpha": ("agn_adaf_alpha", 1.0, 0.0),
    "agn_adaf_beta": ("agn_adaf_beta", 1.0, 0.0),
    "agn_adaf_delta": ("agn_adaf_delta", 1.0, 0.0),
    "agn_astar": ("agn_astar", 1.0, 0.0),
    "agn_tau_skirtor": ("agn_tau_skirtor", 1.0, 0.0),
    "agn_p_skirtor": ("agn_p_skirtor", 1.0, 0.0),
    "agn_q_skirtor": ("agn_q_skirtor", 1.0, 0.0),
    "agn_oa_skirtor": ("agn_oa_skirtor", 1.0, 0.0),
    "agn_radius_ratio": ("agn_radius_ratio", 1.0, 0.0),
    "agn_inc_deg": ("agn_cos_inc", 1.0, 0.0),
    "agn_a_cat3d": ("agn_a_cat3d", 1.0, 0.0),
    "agn_fwd_cat3d": ("agn_fwd_cat3d", 1.0, 0.0),
    "agn_log_nh_silva": ("agn_log_nh_silva", 1.0, 0.0),
    "agn_tv_skirtor": ("agn_tv_skirtor", 1.0, 0.0),
    "agn_oa_nenkova": ("agn_oa_nenkova", 1.0, 0.0),
    "agn_tv_nenkova": ("agn_tv_nenkova", 1.0, 0.0),
    "agn_a_cat3d_lowfwd": ("agn_a_cat3d_lowfwd", 1.0, 0.0),
    "agn_fwd_cat3d_lowfwd": ("agn_fwd_cat3d_lowfwd", 1.0, 0.0),
    "agn_theta_torus": ("agn_theta_torus", 1.0, 0.0),
    "agn_fritz_r_ratio": ("agn_fritz_r_ratio", 1.0, 0.0),
    "agn_fritz_tau": ("agn_fritz_tau", 1.0, 0.0),
    "agn_fritz_beta": ("agn_fritz_beta", 1.0, 0.0),
    "agn_fritz_gamma": ("agn_fritz_gamma", 1.0, 0.0),
    "agn_fritz_oa": ("agn_fritz_oa", 1.0, 0.0),
    "agn_a_spin": ("agn_a_spin", 1.0, 0.0),
    "agn_T_hot": ("agn_T_hot", 1.0, 0.0),
    "agn_T_warm": ("agn_T_warm", 1.0, 0.0),
    "agn_frac_hot": ("agn_frac_hot", 1.0, 0.0),
    "agn_f_hard": ("agn_f_hard", 1.0, 0.0),
    "agn_gamma_warm": ("agn_gamma_warm", 1.0, 0.0),
    "agn_kt_warm": ("agn_kt_warm", 1.0, 0.0),
    "agn_gamma_hard": ("agn_gamma_hard", 1.0, 0.0),
    "agn_kt_hot": ("agn_kt_hot", 1.0, 0.0),
    "agn_r_warm_ratio": ("agn_r_warm_ratio", 1.0, 0.0),
    "agn_polar_ebv": ("agn_polar_ebv", 1.0, 0.0),
    "agn_polar_T": ("agn_polar_T", 1.0, 0.0),
    "agn_polar_beta": ("agn_polar_beta", 1.0, 0.0),
    "agn_polar_oa": ("agn_polar_oa", 1.0, 0.0),
    "agn_blr_cf": ("agn_blr_cf", 1.0, 0.0),
    "agn_nlr_cf": ("agn_nlr_cf", 1.0, 0.0),
    "agn_nlr_line_efficiency": ("agn_nlr_line_efficiency", 1.0, 0.0),
    "agn_nlr_fwhm_kms": ("agn_nlr_fwhm_kms", 1.0, 0.0),
    "agn_nlr_alpha_pl": ("agn_nlr_alpha_pl", 1.0, 0.0),
    "agn_nlr_logU": ("agn_nlr_logU", 1.0, 0.0),
    "agn_nlr_logn": ("agn_nlr_logn", 1.0, 0.0),
    "agn_nlr_logZ": ("agn_nlr_logZ", 1.0, 0.0),
    "agn_nlr_xi_d": ("agn_nlr_xi_d", 1.0, 0.0),
    "agn_blr_line_efficiency": ("agn_blr_line_efficiency", 1.0, 0.0),
    "agn_blr_logU": ("agn_blr_logU", 1.0, 0.0),
    "agn_blr_logn": ("agn_blr_logn", 1.0, 0.0),
    "agn_blr_logZ": ("agn_blr_logZ", 1.0, 0.0),
    "agn_fe2_strength": ("agn_fe2_strength", 1.0, 0.0),
    "agn_grahsp_log_l5100": ("agn_grahsp_log_l5100", 1.0, 0.0),
    "agn_grahsp_uvslope": ("agn_grahsp_uvslope", 1.0, 0.0),
    "agn_grahsp_plslope": ("agn_grahsp_plslope", 1.0, 0.0),
    "agn_grahsp_plbendloc_nm": ("agn_grahsp_plbendloc_nm", 1.0, 0.0),
    "agn_grahsp_plbendwidth": ("agn_grahsp_plbendwidth", 1.0, 0.0),
    "agn_grahsp_cutoff_nm": ("agn_grahsp_cutoff_nm", 1.0, 0.0),
    "agn_grahsp_a_lines": ("agn_grahsp_a_lines", 1.0, 0.0),
    "agn_grahsp_a_feii": ("agn_grahsp_a_feii", 1.0, 0.0),
    "agn_grahsp_linewidth_kms": ("agn_grahsp_linewidth_kms", 1.0, 0.0),
    "agn_grahsp_fcov": ("agn_grahsp_fcov", 1.0, 0.0),
    "agn_grahsp_si": ("agn_grahsp_si", 1.0, 0.0),
    "agn_grahsp_cool_lam_um": ("agn_grahsp_cool_lam_um", 1.0, 0.0),
    "agn_grahsp_cool_width": ("agn_grahsp_cool_width", 1.0, 0.0),
    "agn_grahsp_hot_lam_um": ("agn_grahsp_hot_lam_um", 1.0, 0.0),
    "agn_grahsp_hot_width": ("agn_grahsp_hot_width", 1.0, 0.0),
    "agn_grahsp_hot_fcov": ("agn_grahsp_hot_fcov", 1.0, 0.0),
    "agn_grahsp_ebv": ("agn_grahsp_ebv", 1.0, 0.0),
    "agn_grahsp_ebv_agn": ("agn_grahsp_ebv_agn", 1.0, 0.0),
    "agn_grahsp_a_bc": ("agn_grahsp_a_bc", 1.0, 0.0),
    "agn_grahsp_tor_temp": ("agn_grahsp_tor_temp", 1.0, 0.0),
    "agn_grahsp_tor_cutoff_um": ("agn_grahsp_tor_cutoff_um", 1.0, 0.0),
    "agn_cigale_disk_delta": ("agn_cigale_disk_delta", 1.0, 0.0),
    "agn_cigale_adaf_delta": ("agn_cigale_adaf_delta", 1.0, 0.0),
    "agn_ir_frac": ("agn_ir_frac", 1.0, 0.0),
    "agn_T_max": ("agn_T_max", 1.0, 0.0),
    "agn_delta": ("agn_delta", 1.0, 0.0),
    "agn_bcnorm": ("agn_bcnorm", 1.0, 0.0),
    "agn_ebv": ("agn_ebv", 1.0, 0.0),
    "agn_grahsp_netzer_log_mbh": ("agn_grahsp_netzer_log_mbh", 1.0, 0.0),
    "agn_grahsp_netzer_spin": ("agn_grahsp_netzer_spin", 1.0, 0.0),
    "agn_grahsp_netzer_log_mdot": ("agn_grahsp_netzer_log_mdot", 1.0, 0.0),
    "dust_tau_neb": ("dust_tau_neb", 1.0, 0.0),
    "dust_slope_bc": ("dust_slope_bc", 1.0, 0.0),
    "dust_slope_diff": ("dust_slope_diff", 1.0, 0.0),
    "dust_slope_neb": ("dust_slope_neb", 1.0, 0.0),
    "dust_bump_strength_bc": ("dust_bump_strength_bc", 1.0, 0.0),
    "dust_bump_strength_diff": ("dust_bump_strength_diff", 1.0, 0.0),
    "dust_bump_strength_neb": ("dust_bump_strength_neb", 1.0, 0.0),
    "dust_delta_bc": ("dust_delta_bc", 1.0, 0.0),
    "dust_delta_diff": ("dust_delta_diff", 1.0, 0.0),
    "dust_delta_neb": ("dust_delta_neb", 1.0, 0.0),
    "dust_Rv_bc": ("dust_Rv_bc", 1.0, 0.0),
    "dust_Rv_diff": ("dust_Rv_diff", 1.0, 0.0),
    "dust_Rv_neb": ("dust_Rv_neb", 1.0, 0.0),
    "dust_c1": ("dust_c1", 1.0, 0.0),
    "dust_c2": ("dust_c2", 1.0, 0.0),
    "dust_c3": ("dust_c3", 1.0, 0.0),
    "dust_c4": ("dust_c4", 1.0, 0.0),
    "dust_bump_x0": ("dust_bump_x0", 1.0, 0.0),
    "dust_bump_gamma": ("dust_bump_gamma", 1.0, 0.0),
    "dust_tea_slope": ("dust_tea_slope", 1.0, 0.0),
    "dust_tea_bump": ("dust_tea_bump", 1.0, 0.0),
    "dust_T": ("dust_T", 1.0, 0.0),
    "dust_beta_ir": ("dust_beta_ir", 1.0, 0.0),
    "dust_lambda_0_um": ("dust_lambda_0_um", 1.0, 0.0),
    "dust_alpha_mir": ("dust_alpha_mir", 1.0, 0.0),
    "dust_alpha_dale": ("dust_alpha_dale", 1.0, 0.0),
    "dust_umin": ("dust_umin", 1.0, 0.0),
    "dust_gamma_dl": ("dust_gamma_dl", 1.0, 0.0),
    "dust_qpah": ("dust_qpah", 1.0, 0.0),
    "dust_alpha_dl14": ("dust_alpha_dl14", 1.0, 0.0),
    "dust_eta_balance": ("dust_eta_balance", 1.0, 0.0),
    "dust_T_warm": ("dust_T_warm", 1.0, 0.0),
    "dust_T_cold": ("dust_T_cold", 1.0, 0.0),
    "dust_f_cold": ("dust_f_cold", 1.0, 0.0),
    "dust_L_agn_ir": ("dust_L_agn_ir", 1.0, 0.0),
    "dust_beta_warm": ("dust_beta_warm", 1.0, 0.0),
    "dust_beta_cold": ("dust_beta_cold", 1.0, 0.0),
    "dust_qhac": ("dust_qhac", 1.0, 0.0),
    "dust_log_ssfr": ("dust_log_ssfr", 1.0, 0.0),
    "dust_lgU": ("dust_lgU", 1.0, 0.0),
    "dust_alpha": ("dust_alpha", 1.0, 0.0),
    "dust_frac_agn": ("dust_frac_agn", 1.0, 0.0),
    "dust_f_pah": ("dust_f_pah", 1.0, 0.0),
    "dust_epsilon_mbb": ("dust_epsilon_mbb", 1.0, 0.0),
    "dust_log_L_ir": ("dust_log_L_ir", 1.0, 0.0),
    "dust_tau_v": ("dust_tau_v", 1.0, 0.0),
    "dust_mu": ("dust_mu", 1.0, 0.0),
    "dla_log_n_hi": ("dla_log_n_hi", 1.0, 0.0),
    "dla_z": ("dla_z", 1.0, 0.0),
    "dla_temp": ("dla_temp", 1.0, 0.0),
    "dla_b_turb": ("dla_b_turb", 1.0, 0.0),
    "igm_z_mid": ("igm_z_mid", 1.0, 0.0),
    "igm_dz": ("igm_dz", 1.0, 0.0),
    "igm_log_nhi": ("igm_log_nhi", 1.0, 0.0),
    "igm_x_HI": ("igm_x_HI", 1.0, 0.0),
    "igm_bubble_mpc": ("igm_bubble_mpc", 1.0, 0.0),
    "neb_log_nH": ("neb_log_nH", 1.0, 0.0),
    "neb_co": ("neb_co", 1.0, 0.0),
    "neb_dno": ("neb_dno", 1.0, 0.0),
    "neb_hbfrac": ("neb_hbfrac", 1.0, 0.0),
    "gas_logn": ("gas_logn", 1.0, 0.0),
    "gas_logno": ("gas_logno", 1.0, 0.0),
    "gas_logco": ("gas_logco", 1.0, 0.0),
    "ionspec_index1": ("ionspec_index1", 1.0, 0.0),
    "ionspec_index2": ("ionspec_index2", 1.0, 0.0),
    "ionspec_index3": ("ionspec_index3", 1.0, 0.0),
    "ionspec_index4": ("ionspec_index4", 1.0, 0.0),
    "ionspec_logLratio1": ("ionspec_logLratio1", 1.0, 0.0),
    "ionspec_logLratio2": ("ionspec_logLratio2", 1.0, 0.0),
    "ionspec_logLratio3": ("ionspec_logLratio3", 1.0, 0.0),
    "eline_sigma_kms": ("eline_sigma_kms", 1.0, 0.0),
    "eline_delta_v_kms": ("eline_delta_v_kms", 1.0, 0.0),
    "eline_aperture_frac": ("eline_aperture_frac", 1.0, 0.0),
    "neb_xi_d": ("neb_xi_d", 1.0, 0.0),
    "neb_co_ratio": ("neb_co_ratio", 1.0, 0.0),
    "neb_logU": ("neb_logU", 1.0, 0.0),
    "neb_fesc": ("neb_fesc", 1.0, 0.0),
    "neb_fesc_lya": ("neb_fesc_lya", 1.0, 0.0),
    "neb_fdust_frac": ("neb_fdust_frac", 1.0, 0.0),
    "neb_dig_frac": ("neb_dig_frac", 1.0, 0.0),
    "neb_dig_delta_logU": ("neb_dig_delta_logU", 1.0, 0.0),
    "shock_frac": ("shock_frac", 1.0, 0.0),
    "shock_log_lhalpha": ("shock_log_lhalpha", 1.0, 0.0),
    "shock_velocity": ("shock_velocity", 1.0, 0.0),
    "shock_log_density": ("shock_log_density", 1.0, 0.0),
    "shock_b_over_sqrt_n": ("shock_b_over_sqrt_n", 1.0, 0.0),
    "shock_logZ_gas": ("shock_logZ_gas", 1.0, 0.0),
    "radio_q_ir": ("radio_q_ir", 1.0, 0.0),
    "radio_alpha_sf": ("radio_alpha_sf", 1.0, 0.0),
    "radio_loudness": ("radio_loudness", 1.0, 0.0),
    "radio_alpha_agn": ("radio_alpha_agn", 1.0, 0.0),
    "radio_T_e": ("radio_T_e", 1.0, 0.0),
    "radio_alpha_ff": ("radio_alpha_ff", 1.0, 0.0),
    "radio_alpha_thin": ("radio_alpha_thin", 1.0, 0.0),
    "radio_alpha_thick": ("radio_alpha_thick", 1.0, 0.0),
    "radio_log_nu_t": ("radio_log_nu_t", 1.0, 0.0),
    "radio_log_nu_cut": ("radio_log_nu_cut", 1.0, 0.0),
    "radio_delv_q0": ("radio_delv_q0", 1.0, 0.0),
    "radio_delv_mass_slope": ("radio_delv_mass_slope", 1.0, 0.0),
    "radio_delv_z_slope": ("radio_delv_z_slope", 1.0, 0.0),
    "radio_mcch_q0": ("radio_mcch_q0", 1.0, 0.0),
    "radio_mcch_mass_slope": ("radio_mcch_mass_slope", 1.0, 0.0),
    "radio_mcch_z_slope": ("radio_mcch_z_slope", 1.0, 0.0),
    "xray_gamma_agn": ("xray_gamma_agn", 1.0, 0.0),
    "xray_delta_alpha_ox": ("xray_delta_alpha_ox", 1.0, 0.0),
    "xray_alpha_ox": ("xray_alpha_ox", 1.0, 0.0),
    "xray_a1": ("xray_a1", 1.0, 0.0),
    "xray_a2": ("xray_a2", 1.0, 0.0),
    "xray_gamma_hmxb": ("xray_gamma_hmxb", 1.0, 0.0),
    "xray_gamma_lmxb": ("xray_gamma_lmxb", 1.0, 0.0),
    "xray_E_cut": ("xray_E_cut", 1.0, 0.0),
    "xray_log_nh": ("xray_log_nh", 1.0, 0.0),
    "xray_alpha_irx": ("xray_alpha_irx", 1.0, 0.0),
    "xray_det_hmxb": ("xray_det_hmxb", 1.0, 0.0),
    "xray_det_lmxb": ("xray_det_lmxb", 1.0, 0.0),
    "agn_xray_gamma": ("agn_xray_gamma", 1.0, 0.0),
    "agn_xray_delta_alpha_ox": ("agn_xray_delta_alpha_ox", 1.0, 0.0),
    "agn_xray_e_cut": ("agn_xray_e_cut", 1.0, 0.0),
    "line_flux_scaling": ("line_flux_scaling", 1.0, 0.0),
    "mol_h2_log_mass": ("mol_h2_log_mass", 1.0, 0.0),
    "mol_h2_slope": ("mol_h2_slope", 1.0, 0.0),
    "mol_h2_log_density": ("mol_h2_log_density", 1.0, 0.0),
    "mol_h2_log_h_ratio": ("mol_h2_log_h_ratio", 1.0, 0.0),
    "mol_h2_opr_frac": ("mol_h2_opr_frac", 1.0, 0.0),
    "mol_h2_tau_si": ("mol_h2_tau_si", 1.0, 0.0),
}

_SEEDED_DRAW_NAMES = {
    "a_dpl_calzetti": [
        "dust_tau_bc",
        "dust_tau_diff",
        "sfh_dpl_age_frac",
        "sfh_dpl_alpha",
        "sfh_dpl_beta",
        "sfh_dpl_log_total_mass",
        "sfh_dpl_tau_gyr",
    ],
    "b_dpl_cue": [
        "dust_tau_bc",
        "dust_tau_diff",
        "neb_dig_delta_logU",
        "neb_dig_frac",
        "neb_fdust_frac",
        "neb_fesc",
        "neb_fesc_lya",
        "neb_logU",
        "neb_logZ_gas",
        "sfh_dpl_age_frac",
        "sfh_dpl_alpha",
        "sfh_dpl_beta",
        "sfh_dpl_log_total_mass",
        "sfh_dpl_tau_gyr",
    ],
    "c_continuity": [
        "dust_tau_bc",
        "dust_tau_diff",
        "sfh_cont_log_total_mass",
        "sfh_cont_ratio_0",
        "sfh_cont_ratio_1",
        "sfh_cont_ratio_2",
        "sfh_cont_ratio_3",
        "sfh_cont_ratio_4",
        "sfh_cont_ratio_5",
    ],
    "d_dpl_agn": [
        "agn_T_max",
        "agn_alpha",
        "agn_ebv_disc",
        "agn_log_lbol",
        "agn_lum_ratio",
        "dust_tau_bc",
        "dust_tau_diff",
        "sfh_dpl_age_frac",
        "sfh_dpl_alpha",
        "sfh_dpl_beta",
        "sfh_dpl_log_total_mass",
        "sfh_dpl_tau_gyr",
    ],
}

# Values of the seeded draws above (#3296), captured on CUE_REFERENCE_CPU (fractal). The
# refactor that derived the translation table from the declarations (#3393, #3395) left all 43
# draws bit-identical (measured at 268eb8c2c^ against d70803e28). Two later, deliberate changes
# moved them: #3604 removed neb_eline_sigma_kms, and #3897 raised the DPL log_total_mass prior
# cap to 13.0. A change here is a change of the prior; say which one in the PR.
_SEEDED_DRAW_VALUES = {
    "a_dpl_calzetti": {
        "dust_tau_bc": 2.0500806464881807,
        "dust_tau_diff": 0.7917842074231438,
        "sfh_dpl_age_frac": 0.042609623182758585,
        "sfh_dpl_alpha": 2.256957698893471,
        "sfh_dpl_beta": 2.747430670176521,
        "sfh_dpl_log_total_mass": 12.70778904627442,
        "sfh_dpl_tau_gyr": 7.85481454795904,
    },
    "b_dpl_cue": {
        "dust_tau_bc": 2.0500806464881807,
        "dust_tau_diff": 0.7917842074231438,
        "neb_dig_delta_logU": -3.003175711561279,
        "neb_dig_frac": 0.8252202192538882,
        "neb_fdust_frac": 0.5597029136372245,
        "neb_fesc": 0.3128653259625467,
        "neb_fesc_lya": 0.6984555773852228,
        "neb_logU": -1.1752388719606564,
        "neb_logZ_gas": -0.4112553907165304,
        "sfh_dpl_age_frac": 0.042609623182758585,
        "sfh_dpl_alpha": 2.256957698893471,
        "sfh_dpl_beta": 2.747430670176521,
        "sfh_dpl_log_total_mass": 12.70778904627442,
        "sfh_dpl_tau_gyr": 7.85481454795904,
    },
    "c_continuity": {
        "dust_tau_bc": 2.0500806464881807,
        "dust_tau_diff": 0.7917842074231438,
        "sfh_cont_log_total_mass": 10.445655242667812,
        "sfh_cont_ratio_0": 0.37075112489639156,
        "sfh_cont_ratio_1": 0.5887968334863193,
        "sfh_cont_ratio_2": -0.19403114110211145,
        "sfh_cont_ratio_3": -1.2090339430693813,
        "sfh_cont_ratio_4": 0.638078484714477,
        "sfh_cont_ratio_5": -0.15420012931839902,
    },
    "d_dpl_agn": {
        "agn_T_max": 742414.7152928626,
        "agn_alpha": -1.6250432536218242,
        "agn_ebv_disc": 0.13237582538065573,
        "agn_log_lbol": 8.998575598404692,
        "agn_lum_ratio": 2.5006321041622472,
        "dust_tau_bc": 2.0500806464881807,
        "dust_tau_diff": 0.7917842074231438,
        "sfh_dpl_age_frac": 0.042609623182758585,
        "sfh_dpl_alpha": 2.256957698893471,
        "sfh_dpl_beta": 2.747430670176521,
        "sfh_dpl_log_total_mass": 12.70778904627442,
        "sfh_dpl_tau_gyr": 7.85481454795904,
    },
}


@pytest.mark.parametrize(
    ("case", "sfh_type", "expected"),
    [
        pytest.param("a_dpl_calzetti", ["dpl"], _DPL_TWO_COMPONENT_MAP, id="a_dpl_calzetti"),
        pytest.param("b_dpl_cue", ["dpl"], _DPL_TWO_COMPONENT_MAP, id="b_dpl_cue"),
        pytest.param(
            "c_continuity", ["continuity"], _CONTINUITY_TWO_COMPONENT_MAP, id="c_continuity"
        ),
        pytest.param("d_dpl_agn", ["dpl"], _DPL_TWO_COMPONENT_MAP, id="d_dpl_agn"),
    ],
)
def test_translation_table_is_pinned(case, sfh_type, expected):
    assert _build_param_map(sfh_type, dust_model="two_component") == expected


@pytest.mark.parametrize("case", list(_SEEDED_DRAW_NAMES))
def test_seeded_draw_names_and_order_are_pinned(case):
    assert list(_spec(case).sample(jax.random.PRNGKey(0))) == _SEEDED_DRAW_NAMES[case]


@pytest.mark.parametrize("case", list(_SEEDED_DRAW_VALUES))
def test_seeded_draw_values_are_pinned(case):
    """Byte-equal on the CPU that captured the values; 1e-12 on any other (#3989)."""
    draws = {k: float(v) for k, v in _spec(case).sample(jax.random.PRNGKey(0)).items()}
    expected = _SEEDED_DRAW_VALUES[case]
    assert set(draws) == set(expected)
    if cpu_model() == CUE_REFERENCE_CPU:
        assert draws == expected
    else:
        for name, value in expected.items():
            np.testing.assert_allclose(draws[name], value, rtol=1e-12, atol=0, err_msg=name)


_NON_SFH_LITERAL = {
    "met_logzsol": ("log_z_abs", 1.0, LOG10_ZSUN),
    "met_alpha_fe": ("alpha_fe", 1.0, 0.0),
    "dust_tau_bc": ("tau_bc", 1.0, 0.0),
    "dust_tau_diff": ("tau_diff", 1.0, 0.0),
    "dust_slope": ("dust_slope", 1.0, 0.0),
    "redshift": ("redshift", 1.0, 0.0),
    "noise_frac_cal": ("noise_frac_cal", 1.0, 0.0),
    "dust_f_obscuration": ("f_obscuration", 1.0, 0.0),
    "dust_bump_strength": ("dust_bump_strength", 1.0, 0.0),
    "dust_delta": ("dust_delta", 1.0, 0.0),
    "dust_Rv": ("dust_Rv", 1.0, 0.0),
    "noise_dof": ("noise_dof", 1.0, 0.0),
    "sigma_v_kms": ("sigma_v_kms", 1.0, 0.0),
    "lsf_scale": ("lsf_scale", 1.0, 0.0),
    "neb_logZ_gas": ("neb_logZ_gas", 1.0, LOG10_ZSUN),
    # The viewing angle declares its internal cosine; the triple is a placeholder, the
    # conversion is the callable in translate._PUBLIC_TO_INTERNAL_FN (D16-a).
    "agn_inc_deg": ("agn_cos_inc", 1.0, 0.0),
}

_EVOLVING_ALPHA_LITERAL = {
    "met_alpha_fe_old": ("alpha_fe_old", 1.0, 0.0),
    "met_alpha_fe_young": ("alpha_fe_young", 1.0, 0.0),
}


def _declares_translation(record) -> bool:
    """Return whether a registry record carries a non-identity or explicit triple."""
    return record.internal_name is not None or record.scale != 1.0 or record.offset != 0.0


def test_derived_non_sfh_table_equals_today_literal():
    assert translate._non_sfh_param_map() == _NON_SFH_LITERAL


def test_derived_evolving_alpha_table_equals_today_literal():
    assert translate._evolving_alpha_param_map() == _EVOLVING_ALPHA_LITERAL


def test_module_names_serve_the_derived_views():
    assert translate._NON_SFH_PARAM_MAP == _NON_SFH_LITERAL
    assert translate._EVOLVING_ALPHA_PARAM_MAP == _EVOLVING_ALPHA_LITERAL


def test_every_declared_translation_is_in_exactly_one_view_with_its_triple():
    non_sfh = translate._non_sfh_param_map()
    alpha = translate._evolving_alpha_param_map()
    for name, record in registry().items():
        if not _declares_translation(record):
            continue
        triple = (record.internal_name or name, record.scale, record.offset)
        homes = [table for table in (non_sfh, alpha) if name in table]
        assert len(homes) == 1, name
        assert homes[0][name] == triple, name


def test_every_view_entry_has_a_registry_record_with_the_same_triple():
    reg = registry()
    for table in (translate._non_sfh_param_map(), translate._evolving_alpha_param_map()):
        for name, triple in table.items():
            record = reg[name]
            assert _declares_translation(record), name
            assert (record.internal_name or name, record.scale, record.offset) == triple, name


@pytest.mark.parametrize("key", ["met_logzsol_0", "met_logzsol_final"])
def test_evolving_met_literal_matches_every_met_registry_entry(key):
    """Pin the literal ``_EVOLVING_MET_PARAM_MAP`` against every MET_REGISTRY carrier.

    The dict stays literal because ``met_registry`` imports LOG10_ZSUN from
    translate, so deriving it from the registry would be a cycle. Every
    MET_REGISTRY entry that carries the key must state the same triple.
    """
    carriers = [
        spec.internal_param_map[key]
        for spec in MET_REGISTRY.values()
        if key in (getattr(spec, "internal_param_map", None) or {})
    ]
    assert carriers, key
    assert all(triple == translate._EVOLVING_MET_PARAM_MAP[key] for triple in carriers)
