# SPDX-License-Identifier: BSD-3-Clause
r"""Dust-mass scale P0 for the Draine & Li (2007) templates, at U = 1.

P0 converts an absorbed (IR) luminosity into a dust mass for the DL07
templates: one solar mass of dust heated at :math:`U = 1` (delta-function,
:math:`\gamma = 0` single-U component) radiates

.. math::

    P_0 = \frac{4\pi \int j_\nu \, d\nu}{m_H \, (M_\mathrm{dust}/M_H)}

where :math:`j_\nu` is the DL07 emissivity per H nucleon in
``Jy cm^-2 sr^-1 H^-1`` (1 Jy = 1e-23 erg s^-1 cm^-2 Hz^-1, so
:math:`4\pi j_\nu \times 10^{-23}` is ``erg s^-1 Hz^-1`` per H nucleon),
:math:`m_H = 1.6726\times10^{-24}` g (``M_PROTON``, the per-H-nucleon mass
the repo's Astrodust scale uses the same way), and
:math:`M_\mathrm{dust}/M_H` is the model dust abundance.
:data:`DL07_LOG10_P0` is :math:`\log_{10}(P_0)` with P0 in
``erg s^-1`` per solar mass of dust.

Computed 2026-12-18 by ``scripts/compute_dl07_mass_scale.py`` from the
ORIGINAL Draine & Li (2007) source tables, before any template
normalization: the integral runs over frequency :math:`\nu = c/\lambda`
(trapezoid, the same convention tengri uses for the L_IR template
integral) over 1 to 1e4 micron (1e4 to 1e8 Angstrom) -- the source
spectra's own full range, identical to the shipped template grid's range
and the range tengri integrates the emitted SED over for L_IR
(``emission_templates.py`` ``dl07_tabulated``, ``dust_emission_precompute.py``
``_node_bolometric``).

Source tables (single-U, U = 1, MW3.1 grain models; the seven q_PAH nodes
of the shipped grid):

    https://www.astro.princeton.edu/~draine/dust/irem4/U1.00/U1.00_1.00_MW3.1_<jm>.txt

with ``<jm>`` in {00, 10, 20, 30, 40, 50, 60}; the same files are shipped
in the tarball https://www.astro.princeton.edu/~draine/dust/irem4/DL07spec.tgz
(SHA-256
``78d394d0d14a61da5d1f3fc18e93895baee1e256d6ced747947f3ddb4f7ce3f1``).
SHA-256 of each individual file:

    00  9c3ad49c8286666c570e71d5fc0be0f25cfdb3cb2e136a68c077a00b8e90f565
    10  eed5821fde5a0333d13acce8f247a99f877d55953ad4a40dfefe05b612aee1b6
    20  6464db9ab9d6bb8337f4690e28fff3d79012cc006ec50526fccb96fef73fa830
    30  b807cdcd003eed3f3fffd6ab0c699f55420927d7607190e3d4d57c611c49767c
    40  bf0e84d72755dc61739631e0f57b083cbf2d82c4e0e2d9f4d74caffc3f66e859
    50  415f703fcb088d36c04182619d129ffcf83483a5afbc50e44ea6d00722c07149
    60  00c41c0c217fc267554a3fdbcdae9bba50d3cce40d4c70faa27b853bf7b38363

:math:`M_\mathrm{dust}/M_H` from Draine & Li 2007, ApJ 657, 810, Table 3
("Physical Dust Models"; arXiv:astro-ph/0608003), one row per model, e.g.::

    1    MW3.1 00        0.47         0.0100         1.2        1.8  ...

(values 0.0100, 0.0100, 0.0101, 0.0102, 0.0102, 0.0103, 0.0104 for the
seven q_PAH nodes; the table footnote reads ``Mdust /Mgas = (1/1.36)(Mdust
/MH )``). The same values appear in ``scripts/convert_dl14_templates.py``
(``MDMH``) for the shared first seven models.

Each file's header quotes its own total power per H nucleon, e.g.
``4.469E-24 = power/H (erg s-1)``; the integral above reproduces it to
0.9993 (the ASCII release prints four significant digits).
"""

#: q_PAH nodes [percent] of the shipped DL07 template grid (MW3.1 models).
DL07_QPAH: tuple[float, ...] = (0.47, 1.12, 1.77, 2.50, 3.19, 3.90, 4.58)

#: log10(P0 [erg/s per Msun of dust]) at U = 1, one value per :data:`DL07_QPAH`
#: node.
DL07_LOG10_P0: tuple[float, ...] = (
    35.72513511,
    35.72112483,
    35.71852868,
    35.71470945,
    35.71824336,
    35.71506055,
    35.71666240,
)
