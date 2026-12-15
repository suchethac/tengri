# AGNFITTER-RX ↔ tengri

A component-by-component reproduction of **AGNFITTER-RX** (Martínez-Ramírez et al. 2024,
A&A 688, A46; arXiv:2405.12111) with tengri. The focus is the AGN model: the four
accretion-disk libraries, the four torus libraries, the α_ox–L₂₅₀₀ X-ray corona, and the
radio AGN and star-formation components. AGNFITTER-RX covers radio to X-ray, `8 < log ν/Hz < 20`.

AGNFITTER-RX is the AGN counterpart to the CIGALE, BAGPIPES and Prospector reproductions:
those are galaxy-centric, and this one is built to characterize active nuclei.

## What this notebook compares

The notebook prints the installed registry's menus (`tengri.list_agn_models()` and
`tengri.list_agn_blocks(category=...)`), which are authoritative. The table below is for orientation.

| Block | AGNFITTER-RX libraries | tengri |
|-------|------------------------|--------|
| Stellar population | GALAXY: BC03 and BC03_metal (Chabrier) | `bc03_pdva_stelib_chabrier` SSP through `SEDModel.build`; GA amplitude mapped to present stellar mass |
| Accretion disk | R06, SN12, KD18, THB21 | `richards2006`, `slone_netzer`, `kd18_agnfitter` (+ `kd18_agnfitter_warmindex`), `qsogen` (+ `blr`/`feii`) |
| Disk reddening | Prevot SMC `EBVbbb` | `agn_ebv_disc` (top level); `agn.atten={'type': 'qsogen'}` for qsogen's own curve |
| Galaxy attenuation | Calzetti | `dust_attenuation={'law': 'calzetti', ...}` |
| Torus | S04, NK08, SKIRTOR, CAT3D-Wind, and their variants | `silva04`, `nenkova_agnfitter` (+`_2p`/`_3p`), `skirtor` + `skirtor_agnfitter` (+`_1p`/`_2p`), `cat3d_wind` (+`_lowfwd`) |
| Cold dust | DH02_CE01, S17, S17_radio (Schreiber et al. 2018) | `schreiber2018` (also `schreiber2016`, `dale2014`, `dh02_ce01`) |
| X-ray corona | α_ox–L₂₅₀₀ (Just et al. 2007) | `xray_agn_corona_from_disc`, `alpha_ox_from_l2500` |
| Radio | SPL / DPL (Eq. 2), Bell 2003 SF (90/10 split) | `radio_agn`, `radio_agn_dpl`, `radio_sfr_bell2003_split` |
| Priors | Eight informative priors (`PRIORS_AGNfitter.py`) | `tengri.agn.priors.agnfitter_priors`; `Fitter(..., extra_log_prior=...)` |
| Full SED | `ymodel`: GA + SB + BB + TO + RAD | one `SEDModel.build` with the host and the paper's winning AGN combination |

Beyond the single-node comparisons, the notebook sweeps the node grids of each library
along its own axes: disc `(log M_BH, log λ_Edd)` nodes, S04 log N_H and NK08 inclination,
SKIRTOR `(oa, incl, τ)` triples, CAT3D-Wind `(incl, a, f_wd)` triples, the S17 cold-dust
`(T_dust, f_PAH)` nodes, the DH02_CE01 log L_IR nodes, an X-ray grid over Δα_ox and Γ, and
a radio grid over the SPL and DPL parameters.

The tengri AGN blocks evaluate the template libraries published with AGNFITTER-RX. Their
values are checked against reference arrays committed in `data/`, both in the test suite
and visually in the notebook. Every tengri model in the notebook is built through the
public `SEDModel.build` grammar.

## Prerequisites

None beyond the repository. The four AGNFITTER-RX reference templates the notebook overlays
are committed in `data/` (`agnfitter_bbb_reference.h5`, `agnfitter_torus_reference.h5`,
`agnfitter_cold_dust_reference.h5`, `agnfitter_galaxy_reference.h5`). The notebook runs on a
clean checkout with no AGNfitter clone. The BC03 + Chabrier SSP grid is downloaded on the
first run by `tengri.download_ssp("bc03_pdva_stelib_chabrier")`.

## Running

```bash
jupytext --to ipynb 01_agnfitter.py
PYTHONHASHSEED=0 jupyter nbconvert --to notebook --execute --inplace 01_agnfitter.ipynb
```

The figures are written to `_figs/agnfitter_*.png`.

## The capstone

The capstone sums every component of AGNFITTER-RX's `ymodel`, each read from upstream's
own template or equation. The amplitudes are free parameters of upstream's fit, so each is
set from a matched tengri input: stellar mass for GA, infrared luminosity for SB, L_ν(2500 Å)
for BB, torus power for TO, and the 5 GHz jet level for RAD. The notebook states which rows
test absolute scale and which test shape.

## References

- Martínez-Ramírez, L. N., et al. 2024, A&A 688, A46 (AGNFITTER-RX).
- Calistro Rivera, G., et al. 2016, ApJ 833, 98 (original AGNfitter).
- Richards, G. T., et al. 2006, ApJS 166, 470 (R06 disk).
- Slone, O. & Netzer, H. 2012, MNRAS 426, 656 (SN12 disk).
- Kubota, A. & Done, C. 2018, MNRAS 480, 1247 (KD18 disk).
- Temple, M. J., Hewett, P. C. & Banerji, M. 2021, MNRAS 508, 737 (THB21 disk).
- Prevot, M. L., et al. 1984, A&A 132, 389 (SMC reddening).
- Silva, L., et al. 2004, MNRAS 355, 973 (S04 torus).
- Nenkova, M., et al. 2008, ApJ 685, 160 (NK08 / CLUMPY torus).
- Stalevski, M., et al. 2016, MNRAS 458, 2288 (SKIRTOR torus).
- Hönig, S. F. & Kishimoto, M. 2017, ApJL 838, L20 (CAT3D-Wind torus).
- Schreiber, C., et al. 2018, A&A 609, A30 (S17 cold dust).
- Dale, D. A. & Helou, G. 2002, ApJ 576, 159; Chary, R. & Elbaz, D. 2001, ApJ 556, 562 (DH02_CE01 cold dust).
- Just, D. W., et al. 2007, ApJ 665, 1004; Lusso, E. & Risaliti, G. 2016, ApJ 819, 154; 2017, A&A 602, A79 (α_ox–L₂₅₀₀).
- Azadi, M., et al. 2020 (arXiv:2011.03130) (radio SPL/DPL); Bell, E. F. 2003, ApJ 586, 794 (IR–radio correlation).
- Stern, D. 2015, ApJ 807, 129 (6 µm ↔ 2–10 keV; AGNFITTER-RX X-ray prior).
- Yang, G., et al. 2022, ApJ 927, 192 (CIGALE X-ray/radio extensions; viewing-angle X-ray anisotropy).
