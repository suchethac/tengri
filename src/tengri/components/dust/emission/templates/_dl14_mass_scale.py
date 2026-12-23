# SPDX-License-Identifier: BSD-3-Clause
r"""Dust mass-power scale for Draine & Li (2014) templates.

The mass scale P0 is the emitted power per unit dust mass for a galaxy
with a radiation field intensity U = 1. It is computed as the frequency
integral of the tabulated total emission spectrum (j_nu) at U = 1,
rescaled by the dust mass per H nucleon.

Formula
--------
.. math::
    P_0 = \frac{4 \pi \int j_\nu \, d\nu}{m_H \cdot (M_{\text{dust}}/M_H)} \cdot M_\odot

Units
-----
.. math::
    \text{erg s}^{-1} M_\odot^{-1}

Sources
-------
The source tables are the Draine & Li 2014 emissivity templates as
repackaged in the CIGALE repository:
https://gitlab.lam.fr/api/v4/projects/cigale%2Fcigale/repository/files/database_builder%2Fdl2014/data/U1.000_1.000_MW3.1_<jm>%2Fspec_1.0.dat/raw?ref=master
(where <jm> in {000, 010, ..., 100} denotes the q_PAH node).

Wavelength range: 1.0 to 10000.0 um.
Date: 2025-01-24.

File SHA-256s
-------------
- 000: 7f856e7c54ae9ce95b0ebc8fc5bd5417025d52c9e3d04fd047a9d0aee1a778ea
- 010: b8fee210cc5710d55d838551394ff38c571bb1cbe7e19d177ff7dca43035a5b2
- 020: d2385a479017b4798cdda46a12cf2f05a3b826b33e175d8a2198acca9c59a64f
- 030: 4a77d19cc5f1fdd56f43745c47f741f847d9c65300812b5f90850c035d8ccca1
- 040: fff7743259d5b56e8f22390722aa2c02cf5c8f2f1a853b28779ce7433e774051
- 050: 6cb01d5300215869637fd404cf2008105a689a68f5b0f6ca82363cef7839bc4e
- 060: 2c140b6f225d14b761aeff74668f877c57c7a1ed4c260f17e4bd634495cfdf3e
- 070: d7fa21e4b16a659d47a1b159b119092be992478e05febd314f2cf104f997a646
- 080: 309f74f161490a63652fa22dec879ecdfc4057ca4ef97d4bec1c5ed990b69c8d
- 090: cb403967462ba3aec68f15d3ce770440ce5dc3c53dd31800e35a59c0206fdc89
- 100: 725d108d474f3200fd181c7668d6eb06fe26cdcd4d2ef7a9271d060fe34c26d7

Dust mass per H nucleon (M_dust/M_H)
------------------------------------
Values taken from ``scripts/convert_dl14_templates.py``:
- 000: 0.0100, 010: 0.0100, 020: 0.0101, 030: 0.0102, 040: 0.0102,
  050: 0.0103, 060: 0.0104, 070: 0.0105, 080: 0.0106, 090: 0.0107,
  100: 0.0108.

Sources: models 000 to 060 are Draine & Li (2007, ApJ 657, 810) Table 3,
"Physical Dust Models" (MW3.1_00 to MW3.1_60). The same eleven values, 070 to
100 included, are CIGALE's ``MdMH`` in ``database_builder/dl2014/__init__.py``
(lines 98-109, master, checked 2026-12-19), which converts these tables to a
dust mass the same way; no paper table lists 070 to 100.
"""

from typing import Final

DL14_QPAH: Final = (
    0.47,
    1.12,
    1.77,
    2.5,
    3.19,
    3.9,
    4.58,
    5.26,
    5.95,
    6.63,
    7.32,
)

DL14_LOG10_P0: Final = (
    35.7588628805,
    35.7544130249,
    35.7517406218,
    35.7474724026,
    35.7498717314,
    35.7461263817,
    35.7465448122,
    35.7617893458,
    35.7762607418,
    35.7899991946,
    35.8030646280,
)
