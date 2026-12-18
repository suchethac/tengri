# SPDX-License-Identifier: BSD-3-Clause
"""Exact vacuum wavelengths of the Flury+2025 infrared shock lines.

DO NOT EDIT BY HAND: regenerate with scripts/flury_infrared_wavelengths.py
 (run with the pyneb environment, .flury_csv/pn/bin/python, PYTHONPATH=src).

The ``um`` labels of data/flury2025_shock_grids.h5 give the wavelength only
to hundredths of a micron (the stored value is the label in Angstrom), so
every infrared line sat up to ~100 A off. This module maps each resolved
label to its exact vacuum wavelength [Angstrom].

Generated: 2026-12-19
Generator: scripts/flury_infrared_wavelengths.py
pyneb version: 1.1.32 (default atomic data, its AtomData/RecAtom files)
Rydberg formula (H1r_*, He2r_*): 1/lambda = R Z^2 (1/n_lo^2 - 1/n_up^2),
  R_H = R_inf / (1 + m_e/m_p), R_He = R_inf / (1 + m_e/m_He-4),
  R_inf = 10973731.57 m^-1, m_e/m_p = 0.0005446170215,
  m_e/m_He-4 = 0.0001370933555  (scipy.constants / CODATA; vacuum wavelengths)
  n_lo <= 8, n_up <= 30; several matches: the lowest upper level (case B strongest).
He1r_*: pyneb RecAtom('He', 1) recombination labels (air), converted below.
Metal labels: pyneb Atom(elem, ion).lineList gives AIR wavelengths above
  2000 A (far-infrared fine-structure lines included), converted to vacuum
  with tengri.utils.air_vacuum.air_to_vac (Morton 2000 IAU standard,
  fixed-point solution of lambda_vac = n(lambda_vac) lambda_air,
  tenuous-air extrapolation beyond 2.5 micron).
Label tolerance: a transition is a candidate when
  |lambda_vac - label * 100 A| < 100 A (the label quantum), at every
  wavelength. Not widened in the far infrared: the 4-digit labels there are
  NIST vacuum values, better than pyneb's ~1e-3 level energies (C2_15774um
  would be -116 km/s, O4_2589um +271 km/s), so those keep their label.
  Several metal candidates: largest pyneb emissivity at Te = 10000 K,
  ne = 100 cm^-3.
Offset km/s = (lambda_vac - label*100 A) / (label*100 A) * c, c = 299792.46 km/s.

Unresolved labels (no pyneb atom, no candidate within the tolerance, or a
never typed from memory):
#   - Si4_0196um
#   - Si7_0248um
#   - Mg7_0303um
#   - Fe8_0545um
#   - O4_2589um
#   - Fe1_3420um
#   - O1_6310um
#   - O1_14560um
#   - C2_15774um
#   - H1r_0373um
The shock loader replaces each resolved label's wavelength with this value;
unresolved labels keep the rounded label value from the file.
"""

__all__ = ["FLURY_INFRARED_VACUUM_AA", "FLURY_INFRARED_UNRESOLVED"]

FLURY_INFRARED_VACUUM_AA: dict[str, float] = {
    "He2r_0101um": 10126.577547114803,
    "He1r_0108um": 10832.966765453626,
    "Fe2_0126um": 12570.197238135146,
    "Fe2_0129um": 12946.193078500788,
    "Fe2_0137um": 13721.860694444735,
    "Fe2_0164um": 16440.003539320656,
    "Fe2_0181um": 18098.93731971173,
    "Fe2_0534um": 53401.64597911563,
    "Mg7_0550um": 55035.72456587933,
    "Mg5_0561um": 56082.054573520465,
    "Ar2_0698um": 69852.67657018497,
    "Ne6_0765um": 76522.15026995416,
    "Fe7_0781um": 78124.93060889354,
    "Ar5_0790um": 79018.58137140739,
    "Ar3_0899um": 89914.23172098711,
    "Mg7_0903um": 90334.15636013071,
    "S4_1051um": 105104.85376941372,
    "Ne2_1281um": 128135.3609808907,
    "Ar5_1310um": 131020.95675838689,
    "Ne5_1432um": 143217.10433663588,
    "Fe6_1477um": 147710.35587256914,
    "Ne3_1555um": 155550.8541554521,
    "Fe2_1794um": 179360.10158606686,
    "S3_1871um": 187129.08341953065,
    "Ar3_2183um": 218311.81695031858,
    "Fe3_2293um": 229257.6878609196,
    "Ne5_2432um": 243174.4775112099,
    "Fe2_2599um": 259883.67299892817,
    "Si2_3481um": 348140.61706191796,
    "Fe2_3535um": 353486.8534386781,
    "O3_8836um": 883563.155647427,
    "O1_14554um": 1455348.5683450291,
    "H1r_0109um": 10941.160105554085,
    "H1r_0128um": 12821.671998696194,
    "H1r_0187um": 18756.27446666415,
    "H1r_0216um": 21661.286673622224,
    "H1r_0262um": 26258.784253329803,
    "H1r_0405um": 40522.81520575587,
    "H1r_0465um": 46537.920587860244,
    "H1r_0745um": 74598.8189015051,
    "H1r_0590um": 59082.264569992054,
    "H1r_0750um": 75025.0978666566,
    "H1r_1237um": 123719.27196280388,
    }

FLURY_INFRARED_UNRESOLVED: tuple[str, ...] = (
    'Si4_0196um',
    'Si7_0248um',
    'Mg7_0303um',
    'Fe8_0545um',
    'O4_2589um',
    'Fe1_3420um',
    'O1_6310um',
    'O1_14560um',
    'C2_15774um',
    'H1r_0373um',
)
