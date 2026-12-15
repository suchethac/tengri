# Data files shipped with tengri

This directory holds the reference grids, lookup tables and reference outputs
that tengri components load at runtime. Each table gives, for a file, the
scientific source it comes from and the terms under which it is distributed.
Most files are paper-published data and should be cited with the paper.
Some carry formal licenses. For the source-code licensing assessment, see
[`docs/dev/audits/upstream-code-licensing.md`](../docs/dev/audits/upstream-code-licensing.md).

## Dust SED templates

| File | Scientific source | Usage |
| --- | --- | --- |
| `dl07_templates.h5`, `dl07_templates_v2.h5` | Draine & Li 2007 (DL07) | Paper-published data; cite Draine & Li 2007 |
| `dl14_templates.h5` | Draine & Li 2014 update to DL07 | Paper-published data; cite Draine & Li 2014 |
| `astrodust_templates.h5` | Hensley & Draine 2023 (Astrodust + PAH) | Paper-published data; cite Hensley & Draine 2023 |
| `themis_templates.h5` | THEMIS, Jones et al. 2017 | Paper-published data via DustEM; cite Jones+ 2017 |
| `dale2014_templates.h5` | Dale et al. 2014 IR templates | Paper-published data; cite Dale+ 2014 |
| `bosa_templates.h5` | BOSA, Boquien & Salim 2021 | Paper-published data; cite Boquien & Salim 2021 |

Dust IR templates are scientific data distributed with their publications.
Upstream sources lack SPDX licenses; the convention is free use with
citation. `tengri.cite_all()` and `CITATION.cff` list the references.

## Dust attenuation curves in `data/attenuation/`

| File | Scientific source | Usage |
| --- | --- | --- |
| `narayanan2018_median_curves.dat` | Narayanan et al. 2018 (ApJ 869, 70) median attenuation curves at z = 0 to 6, from the 25 Mpc MUFASA radiative-transfer run | Repackaged with attribution from the paper's data release (https://bitbucket.org/desika/narayanan_attenuation_laws/), every 5th row unchanged. Paper-published data; cite Narayanan+ 2018 |
| `narayanan2018_kc13_fits.json` | Kriek & Conroy (2013) shape parameters fitted to the curves above | Derived here; the table `narayanan_z` interpolates |

The `.dat` file's header gives the column meanings and the 3000 Å
normalization that the paper states in its Section 5.1. The columns carry
that normalization.

## AGN templates

| File | Scientific source | Usage |
| --- | --- | --- |
| `skirtor_templates_v3.h5`, `skirtor_templates_v2.h5` | Stalevski et al. 2012, 2016 (SKIRTOR) | Paper-published radiative-transfer grid; cite Stalevski+ 2012, 2016. CIGALE's pipeline is CeCILL v2, but the SKIRTOR tables are paper-published data |
| `nthcomp_templates.h5` | XSpec `donthcomp.f` lineage via RELAGN (Hagen & Done 2023) | XSpec original is NASA public domain; RELAGN harness is MIT |
| `silva04_torus_grid.h5` | Silva et al. 2004 IR torus templates, via AGNfitter | AGNfitter is MIT; Silva+ 2004 templates published with the paper |

## Stellar / SSP grids

| File | Scientific source | Usage |
| --- | --- | --- |
| `cb19_templates.h5` | Charlot & Bruzual 2019 (CB19) | Not redistributed upstream; request it from the authors. Cite Charlot & Bruzual 2003, 2019. tengri does not ship this file |
| `fsps_prsc_miles_chabrier.h5` | FSPS with PARSEC isochrones and the MILES library, Chabrier IMF; the default grid (`DEFAULT_SSP`) | FSPS and python-fsps are MIT; the SSP grid is derived under those terms |
| `ssp_prsc_miles_chabrier_wNE_logGasU-3.0_logGasZ0.0.h5` | The same PARSEC / MILES / Chabrier grid with FSPS nebular emission on (log U = -3.0, log Z_gas = 0.0) | As above |
| `bpss_stars_c3k_a_chabrier.h5` | BPASS v2.2.1 binary populations, `imf_chab300` (Chabrier, 0.1-300 Msun), 13 Z, 51 ages. BPASS supplies its own stellar atmospheres, so the `c3k_a` token in the file name does not name a BPASS library | Repackaged from ProSpect's `BPASS_St_Ch300.fits` (Robotham et al. 2020). Paper-published data; cite Eldridge et al. 2017 (PASA 34, e058), Stanway & Eldridge 2018 (MNRAS 479, 75) and Robotham et al. 2020 (MNRAS 495, 905) |

SSP filenames follow `<code>_<isochrone>_<library>_<imf>`. In particular
`prsc` is **PARSEC** and `pdva` is **Padova**: different isochrone sets, two
characters apart. `stars` (as in `bpss_stars_…`) is not a stellar library. It
records that BPASS supplies its own isochrones internally.

## Nebular / emission-line grids

| File | Scientific source | Usage |
| --- | --- | --- |
| `cue_weights.npz` | Cue nebular emulator, Li et al. 2025 (ApJ 986, 9; arXiv:2405.04598). Also carries the per-line emulator error (`line_emul_sigma_frac`) | Upstream Cue is MIT; redistributed here with attribution. Cite Li+ 2025 |
| `neogal/AGN_NLR_nebular_feltre16` (+ `.tar.gz`) | Feltre et al. 2016 NLR grid | Paper-published grid; cite Feltre+ 2016. NEOGAL distributes it for scientific use (www.iap.fr/neogal) |
| `neogal/nebular_emission_gutkin16.tar.gz`, `neogal/nebular_emission_Z*.txt` | Gutkin et al. 2016 nebular grid | Paper-published grid; cite Gutkin+ 2016. Distributed by NEOGAL |
| `gutkin16_grid.h5` | Gutkin et al. 2016 star-forming nebular grid, as line-to-ionizing-photon ratios (14 Z × 7 log U × 3 ξ_d × 2 n_H × 9 C/O × 2 m_up), vacuum wavelengths, Case B anchor | Repackaged from the NEOGAL distribution; cite Gutkin+ 2016 (MNRAS 462, 1757). The Case B anchor follows Osterbrock & Ferland 2006 |
| `cloudy_raw/emlines_info.dat` | Cloudy default emission-line database | Cloudy is open source (GPL-compatible). The line list is reference data; cite Ferland+ 2017 |

## GRAHSP AGN reference inputs

| File | Scientific source | License |
| --- | --- | --- |
| `grahsp/feii_bruhweiler2008_d11_m20_20p5.txt` | Bruhweiler & Verner 2008 Fe II template | Published with the paper |
| `grahsp/mor_netzer_2012_emission_lines.txt`, `grahsp/mor_netzer_2012_readme.txt` | Mor & Netzer 2012 emission-line table | Published with the paper |
| `grahsp/netzer_notes.txt` | Commentary on the Netzer line set | BSD-3-Clause (this repository) |

## Filter curves in `data/filters/`

Filter transmission curves are pulled from the **Spanish Virtual
Observatory (SVO) Filter Profile Service**
(https://svo2.cab.inta-csic.es/theory/fps/). Each `.dat` file uses the SVO
naming convention `<Facility>_<Instrument>_<Band>.dat`.

SVO filter profiles are made available for scientific use. Redistribution in
a derivative work like tengri is permitted on the condition that the SVO
service is cited. Cite Rodrigo et al. 2024 (SVO) when publishing tengri-based
work that uses any of these curves.

The radio top-hats `VLA_L_1p4GHz.dat`, `VLA_S_3GHz.dat`,
`MeerKAT_L_1p28GHz.dat` and `LOFAR_HBA_144MHz.dat` are not SVO profiles. They
are rectangular transmission curves built from the published band edges
(transmission 1 inside the band, 0 outside), sampled in frequency and
converted to Angstrom.

## Photometric catalogs

| File | Scientific source | Usage |
| --- | --- | --- |
| `beagle_workshop_catalog.h5` | Pacifici et al. 2023 (ApJ 944, 141; doi:10.3847/1538-4357/acacff). CANDELS GOODS-S SED-fitting workshop photometry (z = 1 and z = 3 catalogs) and the filter curves they use | Repackaged with attribution from the MIT-licensed camipacifici/art_sedfitting repository. No SED-fitting output is included. Paper-published data; cite Pacifici+ 2023 |
