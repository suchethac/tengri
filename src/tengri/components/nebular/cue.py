# SPDX-License-Identifier: BSD-3-Clause
"""Cue neural network emulator for nebular emission (pure JAX).

A JAX re-implementation of the Cue emulator (Li et al. 2025) that predicts
nebular emission lines and continuum from 12 nebular parameters using
pre-trained Speculator neural networks with PCA output basis.

The weights are loaded from a single npz file (produced by
``scripts/convert_cue_weights.py``) so there is NO dependency on
TensorFlow, dill, or sklearn at runtime.

Architecture per sub-network
----------------------------
1. Normalize inputs: ``x = (params - shift) / scale``
2. Hidden layers with learned Swish: ``x * (beta + (1 - beta) * sigmoid(alpha * x))``
3. Linear output layer -> PCA coefficients
4. Rescale PCA: ``coeffs * pca_scale + pca_shift``
5. PCA inverse: ``coeffs @ components + mean`` (sklearn convention)
6. Rescale spectrum: ``result * log_spec_scale + log_spec_shift``
7. Output: log10 luminosity (lines in Lsun/Q_H, continuum in Lsun/Hz/Q_H)

The 12 input parameters (user-facing)
--------------------------------------
ionspec_index1..4, ionspec_logLratio1..3 (7 ionizing spectrum shape params),
gas_logu, gas_logn, gas_logz, gas_logno, gas_logco (5 gas properties).

IMPORTANT: The network internally takes gas_logq (not gas_logu), and
gas_logn is converted to linear density (10**logn). The conversion is
handled transparently.

Ionizing spectrum parameterization
-----------------------------------
Cue parameterizes the ionizing SED as a broken power law in wavelength space
across four segments (approximately 50–100 Å, 100–228 Å, 228–300 Å, 300–912 Å).
Each segment has a slope parameter (``ionspec_index1..4``, where
``F_ν ∝ λ^index`` in that segment) and the three log-luminosity ratios between
adjacent segment boundaries (``ionspec_logLratio1..3``) fix the relative
normalization.

This 7-parameter description generalizes the single-slope power law used in
Feltre+2016 (``alpha``) and the two-segment model common in older CLOUDY runs.

Comparison with BEAGLE nebular models
---------------------------------------
BEAGLE (Chevallard & Charlot 2016) uses fixed-ionizing-SED CLOUDY grids (BC03
stellar populations for HII regions; Feltre+2016 broken power law for AGN NLR).
Cue differs in the following ways:

- **Arbitrary ionizing SED**: the 7-parameter ionizing spectrum can represent any
  stellar population shape (hot stars, stripped-star envelopes, WR-enriched
  bursts, AGN power-laws) without being pre-committed to a specific SSP library.
  The conversion to Cue parameters for AGN inputs is in ``agn_nebular.py``.

- **~138 emission lines** vs 18 lines in the Gutkin+2016 HII grid used by BEAGLE.
  This enables cross-matching with JWST NIRSpec line maps and rest-UV diagnostics
  (e.g. CIII]1909, CIV1548, HeII1640) that are absent in the BEAGLE grids.

- **C/O and N/O as free parameters**: BEAGLE/Gutkin+2016 has C/O as a discrete
  grid axis (9 values) but fixes N/O to scaled-solar.  Cue accepts continuous
  ``gas_logco`` and ``gas_logno`` offset parameters, enabling smooth gradient-
  based inference over abundance ratios. ``gas_logno`` is Cue's absolute
  [N/O] by default; ``nitrogen='nicholls17'`` (``_default_nitrogen``) makes it
  the offset from that N/O--O/H relation at ``gas_logz``, the convention of
  ``neb_dno`` in the grid backends.

- **Differentiable by design**: as a neural network, Cue is smooth and
  differentiable through JAX, enabling VI (ELBO gradients) and HMC
  (Hamiltonian gradients) over nebular parameters jointly with SFH and dust.
  CLOUDY grid interpolation in BEAGLE is non-differentiable.

- **No age axis**: Cue was trained for time-averaged ionizing spectra (similar to
  BEAGLE's 10^8-yr constant-SFR assumption for HII regions).  For explicit age-
  dependent nebular evolution, use ``CB19Backend`` (``cloudy_cb19.py``).

Relation to Synthesizer grids
------------------------------
The Synthesizer (Lovell et al. 2025; Roper et al. 2026) AGN grids (CLOUDY c23.01, 215 lines,
6 axes: BH mass, Eddington ratio, cos(inclination), metallicity, log U, n_H)
are structurally the closest published counterpart to the grids on which Cue
was trained.  Key similarities: Cloudy 22.00 physics (Li et al. 2025), broad
line coverage, and physical BH-mass + Eddington-ratio parameterization.  Key
difference: Cue
replaces the physical-BH axes with the 7 ionizing-spectrum shape parameters
(``ionspec_index1..4``, ``ionspec_logLratio1..3``), which makes it agnostic
to the specific accretion-disc model.

The Cue emulator does NOT require grid files at inference time: the neural
network weights are loaded from ``data/cue_weights.npz``.  The Synthesizer
test grids at ``data/synthesizer_grids/test_grid_agn-nlr.hdf5`` and
``data/synthesizer_grids/test_grid_agn-blr.hdf5`` are available for
cross-validation only (2-point per axis; 19 MB each).  Production grids
require Synthesizer Box credentials (``synthesizer-download --agn-grids``).

References
----------

- Li et al. 2025, ApJ, 986, 9 (Cue; arXiv:2405.04598)
- Gutkin, Charlot & Bruzual 2016, MNRAS, 462, 1757 (BEAGLE HII grids)
- Chevallard & Charlot 2016, MNRAS, 462, 1415 (BEAGLE)
- Alsing et al. 2020, ApJS (Speculator architecture)

Notes
-----
All functions are JIT-compatible and differentiable through JAX.

"""

import math
import os
import warnings
from typing import Any, ClassVar, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from tengri._cache_keys import KeyPolicy, content, derive_key, exclude
from tengri.components.lyc import lyc_shares
from tengri.components.nebular._component_params import NEBULAR_STANDARD_PARAMS
from tengri.components.nebular._constants import _LOG10_ZSUN
from tengri.components.nebular._default_nitrogen import NITROGEN_MODES, relation_offset
from tengri.components.nebular._line_ingest import (
    cloudy_labels_to_vacuum,
    cue_lab_wavelength_correction,
)
from tengri.components.nebular._params import (
    CUE_GAS_EXTRA_PARAMS,
    CUE_IONSPEC_PARAMS,
    DEFAULT_GAS_LOGCO,
    DEFAULT_GAS_LOGN,
    DEFAULT_GAS_LOGNO,
    DEFAULT_NEB_DIG_DELTA_LOGU,
    DEFAULT_NEB_DIG_FRAC,
    DEFAULT_NEB_FDUST_FRAC,
    DEFAULT_NEB_FESC,
    DEFAULT_NEB_FESC_LYA,
    DEFAULT_NEB_LOGU,
)
from tengri.components.nebular._recombination_coeffs import lyc_dust_escape_factor
from tengri.components.nebular._shared import (
    NebularBackendDefaults,
    apply_lya_escape,
    interp_continuum_with_freefree_tail,
    render_nebular_lines,
)
from tengri.components.nebular.dig import (
    dig_clamped_frac,
    held_logU_flag,
)
from tengri.config.exceptions import CueIonizingShapeWarning
from tengri.config.settings import CUE_FULL_CATALOG_DEFAULT
from tengri.utils.host_array import device_table, host_array

# ── Physical constants ────────────────────────────────────────────
from tengri.utils.physics_constants import (
    C_CGS as _C_CGS,
    L_SUN_CUE as _LSUN_ERG,  # 3.839e33: Cue training convention, NOT IAU 2015
)
from tengri.utils.scale import LN10, representable_exponent

# 0-d host tables, not Python floats: the pre-#2271 constants were 0-d jnp arrays,
# strongly typed, and a float32 intermediate meeting one was promoted to the
# process dtype. A weak Python float would leave that intermediate float32 and
# move the float64 answer (measured: 3e-6 dex on log_line_lums). device_table()
# at the use restores the strongly typed device scalar.
_LOG_LSUN = host_array(math.log10(_LSUN_ERG))
_LOG_4PI = host_array(math.log10(4.0 * math.pi))
_LOG_C = host_array(math.log10(_C_CGS))

# 100 Myr, the cutoff ``lyc_max_age_yr=1e8`` selects. Kept importable from here; the
# precompute lives in ionizing_spectrum, and the age mask below reads the same cutoff
# from the backend, so the table and the forward filter cannot disagree.
from tengri.components.nebular._balmer_series import (
    BALMER_SERIES_N_FIRST,
    BALMER_SERIES_N_MAX_DEFAULT,
    HBETA_VACUUM_AA,
    balmer_series_arrays,
    balmer_series_sigma_frac,
    validate_balmer_series_n_max,
)
from tengri.components.nebular.ionizing_spectrum import (
    _CLIP_RANGES,
    IONIZING_COMBINE_DEFAULT,
    IONSPEC_NAMES,
    LYC_ALL_AGES,
    MAX_NEB_LOG_AGE as _MAX_NEB_LOG_AGE,  # noqa: F401  (re-exported for importers)
    YOUNG_OLD_AGE_YR,
    clamp_ionspec_straight_through,
    lyc_max_log_age,
    straight_through_clip,
    validate_ionizing_combine,
    validate_lyc_max_age_yr,
)

# SSP fingerprints whose young-composite shape has been checked against Cue's range.
_SHAPE_CHECKED: dict[int, dict] = {}

#: Raised when the shape must be derived but no per-age ionizing spectrum was given.
_NEEDS_LNU_AGE_ION = (
    "Cue's Q_H and ionizing shape come from the population's per-age ionizing spectrum, "
    "which the stellar component publishes as 'lnu_age_ion'; pass it as ssp_lnu_ion "
    "(shape (n_age, n_ion)). Without a population, give gas_logqion instead."
)

#: Raised when the cube is given without the stellar total log_nion it is normalized to.
_NEEDS_LOG_NION = (
    "Cue's per-group Q_H is the stellar component's published total 'log_nion' split by the "
    "cube; pass it as ssp_log_nion alongside ssp_lnu_ion."
)

#: Share of a constant-star-formation population's Q_H, at one metallicity, above
#: which an SSP row whose shape was clamped to Cue's trained range is reported.
_BOX_CHECK_MIN_QH_SHARE: float = 0.01

# Flag to track whether the ionspec defaults warning has been issued (once per process)
_IONSPEC_DEFAULT_WARNED: bool = False


# ── Trained parameter ranges (#2569) ────────────────────────────────
#
# Cue is a neural network, not a grid: nothing clips a value outside these
# ranges, and the network keeps producing a smooth (not flat) prediction, so
# the #1586 zero-gradient mechanism `components/grid_support.py` was built
# for does not apply here -- see `grid_support.EXTRAPOLATING_SUPPORT`. They
# are registered anyway (`GRID_SUPPORT[("neb", "cue")]`) because a value
# outside them is extrapolating past where the emulator was ever validated
# against CLOUDY, which is worth narrowing a free prior to and warning
# about, the same way an unvalidated grid extrapolation would be.
#
# Source: Li et al. 2025 (ApJ 986, 9, arXiv:2405.04598), Table 1, the bottom
# five rows ("the ionizing gas properties"), read directly off the published
# table (not a paraphrase). The top seven rows (ionizing-spectrum shape:
# ionspec_index1..4, ionspec_logLratio1..3) are set from the SSP at the
# high-level path and are not user-facing free priors on the shared
# declaration the way the five below are, so they are not registered here.
#
# Table 1 columns are dimensioned exactly as named; converting each to the
# units tengri's OWN declaration uses (`_params.py` / `CUE_GAS_EXTRA_PARAMS`)
# is noted per constant.

#: log U (dimensionless): Table 1 gives ``[-4, -1]`` directly -- the same
#: quantity and units as the declared ``neb_logU``/``gas_logu``.
CUE_TRAINED_LOG_U: tuple[float, float] = (-4.0, -1.0)

#: log n_H [cm^-3]: Table 1 gives ``[1, 4]`` directly -- the same quantity
#: and units as the declared ``gas_logn`` (``CUE_GAS_EXTRA_PARAMS``).
CUE_TRAINED_LOG_NH: tuple[float, float] = (1.0, 4.0)

#: Gas-phase metallicity, ``log(O/H)/(O/H)_sun``: Table 1 gives
#: ``[-2.2, 0.5]`` directly. This is the same relative-to-solar quantity
#: `_resolve_cue_params` already treats ``gas_logz`` as (see its docstring:
#: ``gas_logz = neb_logZ_gas - LOG10_ZSUN``, #2437) -- i.e. the declared
#: ``neb_logZ_gas`` (log10(Z/Zsun) at the declaration) reaches this same
#: trained axis, so no further conversion is applied here.
CUE_TRAINED_LOG_Z_GAS: tuple[float, float] = (-2.2, 0.5)

#: C/O and N/O: Table 1 gives ``(C/O)/(C/O)_sun`` and ``(N/O)/(N/O)_sun``
#: as LINEAR ratios, ``[0.1, 5.4]`` each -- confirmed from the table
#: image directly: these two rows' headers carry no "log", unlike the
#: log U / log n_H / log(O/H)/(O/H)_sun rows above them. The declared
#: ``gas_logco``/``gas_logno`` (``CUE_GAS_EXTRA_PARAMS``) are ``log10`` of
#: that same ratio ("[C/O]"/"[N/O]" abundance ratio, dex), so the range is
#: converted: log10(0.1) = -1.0, log10(5.4) ~= 0.7324.
#:
#: These bounds are ABSOLUTE [C/O] and [N/O]. Under ``nitrogen=<relation>``
#: (#2693) ``gas_logno`` is an OFFSET from that N/O--O/H relation, so the
#: range it is checked against is ``gas_logno + relation(neb_logZ_gas)``
#: (``grid_support.SUPPORT_SHIFT``); ``gas_logco`` is always absolute.
CUE_TRAINED_LOG_CO: tuple[float, float] = (math.log10(0.1), math.log10(5.4))
CUE_TRAINED_LOG_NO: tuple[float, float] = (math.log10(0.1), math.log10(5.4))

#: Largest luminosity of each C IV 1548, 1551 line, in units of H-beta, that
#: :func:`predict_all_lines` returns [dimensionless]. For soft ionizing spectra the
#: C IV luminosity jumps by more than 40 dex over a small step in ``logU`` (about -2.0 to
#: -1.3, at ``logZ_gas`` below about -0.2), and the network overshoots there by up to
#: many dex. The value is a choice, not a physical limit: a C IV line cut to it is finite
#: and plausible, not accurate.
CUE_MAX_CIV_TO_HBETA: float = 20.0


# ── Data containers (immutable NamedTuples for JAX tracing) ───────


class SubNetWeights(NamedTuple):
    """Weights for a single Speculator sub-network.

    Immutable container holding all parameters and learned weights for one
    sub-network in the Cue ensemble.

    Parameters
    ----------
    W : tuple of ndarray
        Weight matrices per layer, shape (in, out) for each layer.
    b : tuple of ndarray
        Bias vectors per layer, shape (out,) for each layer.
    alphas : tuple of ndarray
        Learned Swish activation scale parameters (hidden layers only).
    betas : tuple of ndarray
        Learned Swish activation offset parameters (hidden layers only).
    param_shift : ndarray, shape (n_params,)
        Input normalization offset [dimensionless].
    param_scale : ndarray, shape (n_params,)
        Input normalization scale [dimensionless].
    pca_shift : ndarray, shape (n_pcas,)
        PCA centering offset [dimensionless].
    pca_scale : ndarray, shape (n_pcas,)
        PCA scaling factor [dimensionless].
    log_spec_shift : ndarray, shape (n_wavelengths,)
        Log-spectrum shift [dimensionless].
    log_spec_scale : ndarray, shape (n_wavelengths,)
        Log-spectrum scale [dimensionless].
    pca_components : ndarray, shape (n_pcas, n_wavelengths)
        PCA basis vectors (sklearn convention).
    pca_mean : ndarray, shape (n_wavelengths,)
        PCA mean spectrum [log10 Lsun/Hz/Q_H].
    n_layers : int
        Total number of layers (including output layer).

    Notes
    -----
    **JIT-compatible**: yes, all fields are JAX arrays or tuples thereof.

    """

    W: tuple  # tuple of (in, out) weight matrices per layer
    b: tuple  # tuple of (out,) bias vectors per layer
    alphas: tuple  # tuple of (out,) activation params (hidden layers only)
    betas: tuple  # tuple of (out,) activation params (hidden layers only)
    param_shift: jnp.ndarray  # (n_params,)
    param_scale: jnp.ndarray  # (n_params,)
    pca_shift: jnp.ndarray  # (n_pcas,)
    pca_scale: jnp.ndarray  # (n_pcas,)
    log_spec_shift: jnp.ndarray  # (n_wavelengths,)
    log_spec_scale: jnp.ndarray  # (n_wavelengths,)
    pca_components: jnp.ndarray  # (n_pcas, n_wavelengths), sklearn PCA basis
    pca_mean: jnp.ndarray  # (n_wavelengths,), sklearn PCA centering
    n_layers: int


class CueWeights(NamedTuple):
    """All Cue weights for lines + continuum.

    Immutable container holding all neural network weights, precomputed grids,
    and metadata for fast batch-mode inference. Includes precomputed batched
    weight arrays for fast line prediction. The ``batched_*`` fields are
    computed once at load time from individual ``line_nets`` and stored as
    dense JAX arrays.

    Parameters
    ----------
    line_nets : tuple of SubNetWeights
        16 sub-networks, one per emission line group.
    cont_net : SubNetWeights
        Single continuum sub-network.
    line_names : tuple of str
        Line group names corresponding to ``line_nets``.
    line_wav_selections : tuple of ndarray
        Wavelength selection masks per sub-network.
    sorted_line_wav : ndarray, shape (n_lines_total,)
        Sorted emission line wavelengths [Angstrom, vacuum]. The file stores
        Cloudy air labels; the loader converts them once.
    nn_line_wav : ndarray, shape (n_nn_lines,)
        Concatenated NN output wavelengths [Angstrom, vacuum], converted from
        the file's air labels at load.
    line_old_idx : ndarray
        Indices of CLOUDY/FSPS-matched (old) lines.
    cont_wav : ndarray, shape (n_wave_cont,)
        Continuum wavelength grid [Angstrom].
    batched_param_shifts : ndarray, shape (16, 12)
        Stacked input normalization offsets.
    batched_param_scales : ndarray, shape (16, 12)
        Stacked input normalization scales.
    batched_W_hidden : tuple of ndarray
        Stacked weight matrices for hidden layers.
    batched_b_hidden : tuple of ndarray
        Stacked bias vectors for hidden layers.
    batched_alpha_hidden : tuple of ndarray
        Stacked Swish activation scales (hidden layers).
    batched_beta_hidden : tuple of ndarray
        Stacked Swish activation offsets (hidden layers).
    batched_W_out : ndarray, shape (16, 256, max_pcas)
        Stacked output weights (zero-padded).
    batched_b_out : ndarray, shape (16, max_pcas)
        Stacked output biases.
    batched_pca_scale : ndarray, shape (16, max_pcas)
        Stacked PCA scaling factors.
    batched_pca_shift : ndarray, shape (16, max_pcas)
        Stacked PCA centering offsets.
    batched_pca_comp : ndarray, shape (16, max_pcas, max_lines)
        Stacked PCA basis vectors (zero-padded).
    batched_pca_mean : ndarray, shape (16, max_lines)
        Stacked PCA means (zero-padded).
    batched_spec_scale : ndarray, shape (16, max_lines)
        Stacked log-spectrum scaling factors (zero-padded).
    batched_spec_shift : ndarray, shape (16, max_lines)
        Stacked log-spectrum shifts (zero-padded).
    batched_n_lines : tuple of int
        Actual number of output lines per sub-network.
    batched_sort_idx : ndarray, shape (n_total_lines,)
        Wavelength sort indices for line ordering.
    line_emul_sigma_frac : ndarray, shape (n_lines_total,), float32, or None
        Fractional 1-sigma emulator error per line [dimensionless], in the
        catalog (sorted) order of ``sorted_line_wav``. Provenance: upstream
        Cue ``nn_stats_v0.pkl``, ``1 / SN_quantile[1]`` per line (the convention
        of upstream ``cue.utils.sigma_line_for_fsps``). ``None`` when the
        weights file predates this key.

    Notes
    -----
    **JIT-compatible**: yes, all fields are JAX arrays or tuples thereof.

    """

    line_nets: tuple  # tuple of SubNetWeights, one per line sub-network
    cont_net: SubNetWeights
    line_names: tuple  # tuple of str
    line_wav_selections: tuple  # tuple of int arrays per sub-network
    sorted_line_wav: jnp.ndarray  # (n_lines_total,) sorted line wavelengths
    nn_line_wav: jnp.ndarray  # (n_nn_lines,) concatenated NN output wavelengths
    line_old_idx: jnp.ndarray  # indices of "old" (cloudyfsps) lines
    cont_wav: jnp.ndarray  # (n_wave_cont,) continuum wavelength grid
    # Precomputed batched arrays for fast line prediction
    batched_param_shifts: jnp.ndarray = None  # (16, 12)
    batched_param_scales: jnp.ndarray = None  # (16, 12)
    batched_W_hidden: tuple = None  # tuple of (16, in, out) per hidden layer
    batched_b_hidden: tuple = None  # tuple of (16, out) per hidden layer
    batched_alpha_hidden: tuple = None  # tuple of (16, out) per hidden layer
    batched_beta_hidden: tuple = None  # tuple of (16, out) per hidden layer
    batched_W_out: jnp.ndarray = None  # (16, 256, max_pcas) zero-padded
    batched_b_out: jnp.ndarray = None  # (16, max_pcas)
    batched_pca_scale: jnp.ndarray = None  # (16, max_pcas)
    batched_pca_shift: jnp.ndarray = None  # (16, max_pcas)
    batched_pca_comp: jnp.ndarray = None  # (16, max_pcas, max_lines)
    batched_pca_mean: jnp.ndarray = None  # (16, max_lines)
    batched_spec_scale: jnp.ndarray = None  # (16, max_lines)
    batched_spec_shift: jnp.ndarray = None  # (16, max_lines)
    batched_n_lines: tuple = None  # tuple of int (actual n_lines per net)
    batched_sort_idx: jnp.ndarray = None  # (n_total_lines,) wavelength sort
    line_emul_sigma_frac: jnp.ndarray = None  # (n_lines_total,) float32 fractional 1-sigma
    cont_sort_idx: jnp.ndarray = None  # (n_wave_cont,) stable argsort of cont_wav


# ── Weight loading ────────────────────────────────────────────────

_LINE_NAMES = (
    "H1",
    "He1",
    "He2",
    "C1",
    "C2C3",
    "C4",
    "N",
    "O1",
    "O2",
    "O3",
    "ionE_1",
    "ionE_2",
    "S4",
    "Ar4",
    "Ne3",
    "Ne4",
)


def _load_subnet(npz: dict, prefix: str) -> SubNetWeights:
    """Extract a SubNetWeights from the flat npz dict.

    NumPy, not ``jnp`` (#1631). These are trained constants, and the arrays
    end up cached on a module-level backend; a NumPy array cannot be
    trace-scoped under any trace, so the cache is trace-independent by
    construction. See :func:`load_cue_weights`.
    """
    n_layers = int(npz[f"{prefix}_n_layers"])

    W = tuple(np.asarray(npz[f"{prefix}_W_{i}"]) for i in range(n_layers))
    b = tuple(np.asarray(npz[f"{prefix}_b_{i}"]) for i in range(n_layers))
    alphas = tuple(np.asarray(npz[f"{prefix}_alpha_{i}"]) for i in range(n_layers - 1))
    betas = tuple(np.asarray(npz[f"{prefix}_beta_{i}"]) for i in range(n_layers - 1))

    return SubNetWeights(
        W=W,
        b=b,
        alphas=alphas,
        betas=betas,
        param_shift=np.asarray(npz[f"{prefix}_parameters_shift"]),
        param_scale=np.asarray(npz[f"{prefix}_parameters_scale"]),
        pca_shift=np.asarray(npz[f"{prefix}_pca_shift"]),
        pca_scale=np.asarray(npz[f"{prefix}_pca_scale"]),
        log_spec_shift=np.asarray(npz[f"{prefix}_log_spectrum_shift"]),
        log_spec_scale=np.asarray(npz[f"{prefix}_log_spectrum_scale"]),
        pca_components=np.asarray(npz[f"{prefix}_pca_components"]),
        pca_mean=np.asarray(npz[f"{prefix}_pca_mean"]),
        n_layers=n_layers,
    )


def load_cue_weights(npz_path: str) -> CueWeights:
    """Load all Cue weights from the npz file.

    .. note::

       The returned arrays are always **concrete**, even when this is called
       from inside a ``jax.jit`` trace. See :func:`_load_cue_weights_eager`
       for why that has to be enforced rather than assumed.

    Parses the pre-trained Speculator neural network weights from a NumPy
    archive and constructs batched weight arrays for fast vectorized inference.

    Parameters
    ----------
    npz_path : str
        Path to ``cue_weights.npz`` produced by ``convert_cue_weights.py``.

    Returns
    -------
    CueWeights
        Immutable container with all weights on **NumPy** arrays, including
        precomputed batched arrays for 16 line sub-networks.

    Notes
    -----
    **JIT-compatible**: no, performs file I/O and array padding at load time.
    Call once per model initialization; results are re-used for all inference.

    **Why NumPy and not** ``jnp`` (#1631): these arrays are cached; the AGN
    NLR path memoizes a backend in ``nlr_cloudy._CUE_AGN_BACKEND``. Under
    omnistaging every ``jnp`` call inside a jit trace stages out to the jaxpr
    and returns a ``DynamicJaxprTracer``, *even on constant inputs*. So a
    first caller that reached this function from inside a trace cached
    trace-scoped arrays, and the next trace raised ``UnexpectedTracerError``
    on ``float32[16,12]``: 16 line sub-networks x 12 Cue parameters, i.e.
    ``batched_param_shifts``. A NumPy array cannot be trace-scoped under any
    trace, so the cache is trace-independent by construction rather than by
    discipline. Consumers wrap with ``jnp.asarray`` at use. Identical fix and
    reasoning to ``load_grahsp_templates`` (#1462).

    **Batching strategy**: Hidden layers are stacked as (16, in, out); output
    layers and PCA arrays are zero-padded to max dimensions (max_pcas, max_lines)
    to enable uniform batch matrix multiplication during inference.

    References
    ----------
    .. [1] Li et al. 2025, "Cue: A Fast and Flexible Photoionization Emulator
        for Modeling Nebular Emission Powered by Almost Any Ionizing Source",
        ApJ, 986, 9 (2025). arXiv:2405.04598.
        https://doi.org/10.3847/1538-4357/adcab4
    .. [2] Charlot & Fall 2000, "A simple model for the absorption of starlight
        by dust in galaxies", ApJ 539, 718

    """
    with jax.ensure_compile_time_eval():
        return _load_cue_weights_eager(npz_path)


def _load_cue_weights_eager(npz_path: str) -> CueWeights:
    """Body of :func:`load_cue_weights`, always evaluated outside any trace.

    Every ``jnp`` call below runs on values read straight off disk, so it looks
    like it cannot produce a tracer. It can. **Any** ``jnp`` operation executed
    while a trace is active returns a tracer bound to that trace, however
    concrete its inputs are: so whether this function yields real arrays or
    tracers is decided by its *caller's* context, not by anything here.

    That matters because the result is cached: ``CueBackend`` holds it, and
    ``nlr_cloudy._CUE_AGN_BACKEND`` holds the backend for the process. The first
    caller therefore decides what every later caller gets. If the first call
    happens inside a ``jax.jit`` trace, the cache is filled with tracers and the
    next reader (a different test, a different fit) dies with
    ``UnexpectedTracerError`` pointing here, far from whatever actually did it.

    That is not hypothetical: it is the CI failure in
    ``test_cue_nlr_grammar.py``, reported as ``float32[16,12]`` leaking from
    line ``batched_param_shifts=jnp.stack(...)``: 16 line sub-networks x 12
    parameters. It passed locally and failed on CI purely because the two run
    tests in a different order, so they disagreed about who warmed the cache.

    ``jax.ensure_compile_time_eval`` makes the answer independent of the
    caller. The docstring above already promised ``JIT-compatible: no``; this
    enforces it instead of trusting every call site to honor it.
    """
    npz = dict(np.load(npz_path, allow_pickle=False))
    # The file stores the emulator in float32. Widen those arrays once, here, to float64:
    # the widening is exact, and the process dtype is applied at the device boundary,
    # so a float64 trace runs the network in float64 and an x64-off process narrows back
    # to the same float32 values it always used. The per-line sigma is a host output,
    # cast by its own loader.
    npz = {
        k: (np.asarray(v, dtype=np.float64) if v.dtype == np.float32 else v)
        for k, v in npz.items()
    }

    # Line sub-networks
    line_nets = []
    line_wav_sels = []
    for name in _LINE_NAMES:
        prefix = f"line_{name}"
        if f"{prefix}_n_layers" not in npz:
            raise FileNotFoundError(
                f"Missing line sub-network '{name}' in {npz_path}. Re-run convert_cue_weights.py."
            )
        line_nets.append(_load_subnet(npz, prefix))
        line_wav_sels.append(np.asarray(npz[f"{prefix}_wav_selection"]))

    # Continuum sub-network
    cont_net = _load_subnet(npz, "cont")

    # Precompute batched weight arrays for fast line prediction
    nets = line_nets
    n_hidden = nets[0].n_layers - 1

    # Hidden layers: stack (16, in, out), all same architecture
    b_W_h = tuple(np.stack([n.W[i] for n in nets]) for i in range(n_hidden))
    b_b_h = tuple(np.stack([n.b[i] for n in nets]) for i in range(n_hidden))
    b_a_h = tuple(np.stack([n.alphas[i] for n in nets]) for i in range(n_hidden))
    b_beta_h = tuple(np.stack([n.betas[i] for n in nets]) for i in range(n_hidden))

    # Output layer + PCA: pad to max dims
    max_pcas = max(n.W[n_hidden].shape[1] for n in nets)
    max_lines = max(n.pca_components.shape[1] for n in nets)

    def _pad2d(arr, target_r, target_c, fill=0.0):
        """Pad a 2D array to target shape along both dimensions."""
        return np.pad(
            arr, ((0, target_r - arr.shape[0]), (0, target_c - arr.shape[1])), constant_values=fill
        )

    def _pad1d(arr, target, fill=0.0):
        """Pad a 1D array to target shape."""
        return np.pad(arr, (0, target - arr.shape[0]), constant_values=fill)

    # The file stores Cloudy's AIR labels (6562.80, 5006.84, ..., and the
    # infrared ones: Pa-alpha 18751.0, [Ne II] 12.8101 micron). Convert them
    # exactly once, here; everything downstream is vacuum. Its [O II] 7320/7330
    # blend labels go to the line list's vacuum blend centers (#3113). The
    # conversion is monotonic, so the sort order below is unchanged.
    nn_line_wav = cloudy_labels_to_vacuum(npz["nn_line_wavelength"])
    # Seven of Cue's far-infrared fine-structure lines are off from the laboratory
    # values after the Cloudy air-to-vacuum conversion. Correct them once, at
    # load, keyed by matching each Cue line to its laboratory line within
    # 1.5e-3 relative. Every other line stays bit-identical.
    nn_line_wav = cue_lab_wavelength_correction(nn_line_wav)

    return CueWeights(
        line_nets=tuple(line_nets),
        cont_net=cont_net,
        line_names=_LINE_NAMES,
        line_wav_selections=tuple(line_wav_sels),
        sorted_line_wav=cue_lab_wavelength_correction(
            cloudy_labels_to_vacuum(npz["sorted_line_wavelength"])
        ),
        nn_line_wav=nn_line_wav,
        line_old_idx=np.asarray(npz["line_old_idx"]),
        cont_wav=np.asarray(npz["cont_wavelength"]),
        cont_sort_idx=np.argsort(np.asarray(npz["cont_wavelength"]), kind="stable"),
        # Precomputed batched arrays
        batched_param_shifts=np.stack([n.param_shift for n in nets]),
        batched_param_scales=np.stack([n.param_scale for n in nets]),
        batched_W_hidden=b_W_h,
        batched_b_hidden=b_b_h,
        batched_alpha_hidden=b_a_h,
        batched_beta_hidden=b_beta_h,
        batched_W_out=np.stack([_pad2d(n.W[n_hidden], 256, max_pcas) for n in nets]),
        batched_b_out=np.stack([_pad1d(n.b[n_hidden], max_pcas) for n in nets]),
        batched_pca_scale=np.stack([_pad1d(n.pca_scale, max_pcas, fill=1.0) for n in nets]),
        batched_pca_shift=np.stack([_pad1d(n.pca_shift, max_pcas) for n in nets]),
        batched_pca_comp=np.stack([_pad2d(n.pca_components, max_pcas, max_lines) for n in nets]),
        batched_pca_mean=np.stack([_pad1d(n.pca_mean, max_lines) for n in nets]),
        batched_spec_scale=np.stack([_pad1d(n.log_spec_scale, max_lines, fill=1.0) for n in nets]),
        batched_spec_shift=np.stack([_pad1d(n.log_spec_shift, max_lines) for n in nets]),
        batched_n_lines=tuple(n.pca_components.shape[1] for n in nets),
        batched_sort_idx=np.argsort(nn_line_wav),
        line_emul_sigma_frac=_load_line_emul_sigma(npz),
    )


def _load_line_emul_sigma(npz: dict) -> np.ndarray | None:
    """Read the per-line emulator error, or ``None`` for a pre-#2941 weights file.

    Parameters
    ----------
    npz : dict
        Loaded npz contents, keyed by array name.

    Returns
    -------
    ndarray or None
        Float32 array, shape (n_lines_total,), in ``sorted_line_wav`` order, or
        ``None`` when the key is absent.
    """
    if "line_emul_sigma_frac" not in npz:
        return None
    return np.asarray(npz["line_emul_sigma_frac"], dtype=np.float32)


# ── Neural network forward pass (pure JAX, JIT-compatible) ────────


def _speculator_activation(x: jnp.ndarray, alpha: jnp.ndarray, beta: jnp.ndarray) -> jnp.ndarray:
    """Learned Swish activation for Speculator neural network.

    Implements x * (beta + (1 - beta) * sigmoid(alpha * x)), a learnable variant
    of the Swish activation.

    Parameters
    ----------
    x : array
        Input activations.
    alpha : array
        Scaling parameter (learned during training).
    beta : array
        Offset parameter (learned during training).

    Returns
    -------
    array
        Activated output.

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.

    """
    return x * (beta + (1.0 - beta) * jax.nn.sigmoid(alpha * x))


def _speculator_forward_pca(
    params: jnp.ndarray,
    net: SubNetWeights,
) -> jnp.ndarray:
    """Forward pass through Speculator NN, returning rescaled PCA coefficients.

    Parameters
    ----------
    params : array, shape (12,) or (batch, 12)
        Network input parameters (already converted: logq, 10**logn, etc.).
    net : SubNetWeights
        Pre-loaded network weights.

    Returns
    -------
    array, shape (..., n_pcas)
        Rescaled PCA coefficients (before PCA inverse transform).

    """
    # Normalize inputs
    x = (params - net.param_shift) / net.param_scale

    # Hidden layers with learned activation
    for i in range(net.n_layers - 1):
        x = x @ net.W[i] + net.b[i]
        x = _speculator_activation(x, net.alphas[i], net.betas[i])

    # Linear output layer
    x = x @ net.W[net.n_layers - 1] + net.b[net.n_layers - 1]

    # Rescale PCA coefficients
    return x * net.pca_scale + net.pca_shift


def _speculator_log_spectrum(
    params: jnp.ndarray,
    net: SubNetWeights,
) -> jnp.ndarray:
    """Full forward pass: parameters -> log10 spectrum.

    Parameters
    ----------
    params : array, shape (12,) or (batch, 12)
        Network input parameters.
    net : SubNetWeights
        Pre-loaded weights.

    Returns
    -------
    array, shape (..., n_wavelengths)
        Log10 spectrum (luminosity per Q_H).

    """
    pca_coeffs = _speculator_forward_pca(params, net)

    # PCA inverse transform: coeffs @ components + mean
    # (sklearn IncrementalPCA convention)
    log_spec_normalized = pca_coeffs @ net.pca_components + net.pca_mean

    # Denormalize
    return log_spec_normalized * net.log_spec_scale + net.log_spec_shift


# ── Parameter conversion: user-facing -> network input ────────────


#: Meanings of ``gas_logno`` (the ``nitrogen`` structural key, #2693): Cue's
#: absolute [N/O] input (default), or the offset from a named N/O--O/H relation.
CUE_NITROGEN_MODES: tuple[str, ...] = NITROGEN_MODES


def _param_input(value) -> jnp.ndarray:
    """A Cue input in the dtype of its parameter.

    ``jnp.result_type`` canonicalizes to the process dtype, so a Python float or a
    float64 array becomes float64 under x64 and float32 with x64 off, exactly as the
    former hard ``float32`` cast did in the x64-off process. A float32 parameter
    stays float32 under x64. The dtype is strong, so it promotes nothing.

    Parameters
    ----------
    value : array_like
        One Cue input parameter, scalar or array.

    Returns
    -------
    jnp.ndarray
        ``value`` as a strongly typed array in its own (canonical) dtype.
    """
    return jnp.asarray(value, dtype=jnp.result_type(value))


def _rescale_groups_to_total(logq_groups: jnp.ndarray, total_logqion) -> jnp.ndarray:
    """Shift each group's log Q_H by one common amount so the groups sum to ``total_logqion``.

    Empty groups (the -99 sentinel) stay at -99. With no occupied group nothing is shifted.
    Used for an explicit ``gas_logqion``: every group's Q_H is rescaled so the total equals
    it, each group's shape unchanged.
    """
    occupied = logq_groups > -99.0
    q_safe = jnp.where(occupied, logq_groups, 0.0)
    # Weights of 1 when nothing is occupied keep the log finite (the shift is then unused).
    weights = jnp.where(jnp.any(occupied), occupied.astype(q_safe.dtype), 1.0)
    shift = jnp.where(
        jnp.any(occupied), total_logqion - logsumexp(LN10 * q_safe, b=weights) / LN10, 0.0
    )
    return jnp.where(occupied, logq_groups + shift, -99.0)


def per_age_log_qion(lnu_age_ion, ssp_wave_ion, log_nion) -> jnp.ndarray:
    """Log10 Q_H of each SSP age row, as a share of the summed cube.

    Row ``a`` gets ``log_nion + I(row a) - I(sum of all rows)``, with ``I`` the stellar
    Q_H integral, so the rows' shares ``10**(log Q_a - log_nion)`` sum to one. A row with
    no ionizing photon gets -99.

    Parameters
    ----------
    lnu_age_ion : array_like, shape (n_age, n_ion)
        Age-weighted ionizing L_nu per SSP age row [erg/s/Hz].
    ssp_wave_ion : array_like, shape (n_ion,)
        Rest-frame wavelength of the ionizing prefix [Angstrom].
    log_nion : scalar
        Log10 of the total ionizing photon rate of the cube [dex photons/s].

    Returns
    -------
    ndarray, shape (n_age,)
        Log10 Q_H of each age row [dex photons/s]; -99 where the row has no photon.

    Notes
    -----
    **JIT-compatible**: yes. Differentiable in ``lnu_age_ion`` and ``log_nion``: the
    empty-row branch is selected with ``jnp.where`` after a finite-peak normalization, so
    its gradient is finite (pinned by the gradient tests in
    ``tests/components/nebular/test_cue_ionizing_combine.py``).
    """
    return _log_qion_of_groups(lnu_age_ion, jnp.sum(lnu_age_ion, axis=0), ssp_wave_ion, log_nion)


def _log_qion_of_groups(spec, total, wave_ion, log_nion) -> jnp.ndarray:
    """Log10 Q_H of each group spectrum: ``log_nion + I(group) - I(total)``, -99 when empty.

    ``I`` is the stellar Q_H integral. A group with no ionizing photon gets -99. Shared by
    the per-age rows and the composite and young/old groups, so one formula serves every
    ``ionizing_combine`` mode.
    """
    from tengri.components.stellar.component import _integrate_nion_log10

    live = jnp.sum(spec, axis=1) > 0  # an empty group has no ionizing photon
    total = jnp.where(jnp.any(live), total, 1.0)
    log_i = jax.vmap(lambda s: _integrate_nion_log10(s, wave_ion))(spec)
    log_i_all = _integrate_nion_log10(total, wave_ion)
    return jnp.where(live, log_nion + log_i - log_i_all, -99.0)


def _effective_gas_logno(p: dict, nitrogen: str = "absolute") -> jnp.ndarray:
    """The absolute [N/O] fed to the network (#2693).

    ``"absolute"``: ``gas_logno`` itself, untouched (Li+2025's parameterization).
    A relation name: that relation at ``gas_logz`` plus ``gas_logno``.
    """
    gas_logno = _param_input(p["gas_logno"])
    if nitrogen == "absolute":
        return gas_logno
    gas_logz = _param_input(p["gas_logz"])
    return relation_offset(nitrogen, gas_logz).astype(gas_logno.dtype) + gas_logno


def _logq_from_logu(
    gas_logu: jnp.ndarray, gas_logn: jnp.ndarray, log_R: float = 19.0
) -> jnp.ndarray:
    """Convert ionization parameter logU to logQ.

    Computes logQ = logU + log(4*pi*c) + 2*log(R) + logn using a fixed
    reference radius of the inner-face ionization parameter.

    Parameters
    ----------
    gas_logu : array
        Inner-face ionization parameter at R = 10^19 cm [log10(U)].
    gas_logn : array
        Gas density [log10(n_H / cm^-3)].
    log_R : float, optional
        Reference radius [log10(R / cm)]. Default: 19.0 (R = 10^19 cm).

    Returns
    -------
    array
        log10(Q) ionizing photon rate.

    Notes
    -----
    **JIT-compatible**: yes, simple arithmetic.

    `neb_logU` is the ionization parameter U = Q_H / (4π R² n_H c) evaluated
    at the inner face R = 10^19 cm, Cue's default
    (``cue.utils.logQ(logU, R=1e19, lognH=2)``). It is NOT the ionization
    parameter of Synthesizer, U = (α_B^(2/3) / c) (3 Q n_H / 4π)^(1/3)
    (Synthesizer's ``calculate_U_from_Q``), which is three times the
    Strömgren-radius U_S of Gutkin et al. (2016, eq. 7), the quantity their
    footnote 3 identifies with the volume-averaged ⟨U⟩. The two differ by a
    Q- and n_H-dependent factor. At n_H = 100 cm⁻³: Synthesizer's
    log U = −2 corresponds to neb_logU = −2.35, and neb_logU = −2 corresponds
    to Synthesizer's log U = −1.88 (the offset increases with Q).

    """
    return gas_logu + device_table(_LOG_4PI) + 2.0 * log_R + gas_logn + device_table(_LOG_C)


def _prepare_nn_params(
    ionspec_index1: jnp.ndarray,
    ionspec_index2: jnp.ndarray,
    ionspec_index3: jnp.ndarray,
    ionspec_index4: jnp.ndarray,
    ionspec_logLratio1: jnp.ndarray,
    ionspec_logLratio2: jnp.ndarray,
    ionspec_logLratio3: jnp.ndarray,
    gas_logu: jnp.ndarray,
    gas_logn: jnp.ndarray,
    gas_logz: jnp.ndarray,
    gas_logno: jnp.ndarray,
    gas_logco: jnp.ndarray,
) -> jnp.ndarray:
    """Convert user-facing parameters to Cue neural network input vector.

    Stacks 12 Cue parameters into a vector suitable for forward pass through
    Speculator networks. Converts logU -> logQ and logn -> linear density.

    Parameters
    ----------
    ionspec_index1, ionspec_index2, ionspec_index3, ionspec_index4 : array
        Ionizing spectrum slope per segment.
    ionspec_logLratio1, ionspec_logLratio2, ionspec_logLratio3 : array
        Log luminosity ratios between adjacent segment boundaries.
    gas_logu : array
        Ionization parameter [log10(U)].
    gas_logn : array
        Gas density [log10(n_H / cm^-3)].
    gas_logz : array
        Gas metallicity relative to solar [log10(Z/Zsun)].
    gas_logno, gas_logco : array
        N/O and C/O abundance offsets [log10(X/X_sun)].

    Returns
    -------
    array, shape (..., 12)
        Stacked NN input vector: [index1..4, logLratio1..3, logq, n_linear,
        logz, logno, logco].

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.

    The network expects logq (not logu) and linear density (not logn).
    This function handles the conversion via _logq_from_logu().

    """
    gas_logq = _logq_from_logu(gas_logu, gas_logn)
    gas_n_linear = 10.0**gas_logn

    return jnp.stack(
        [
            ionspec_index1,
            ionspec_index2,
            ionspec_index3,
            ionspec_index4,
            ionspec_logLratio1,
            ionspec_logLratio2,
            ionspec_logLratio3,
            gas_logq,
            gas_n_linear,
            gas_logz,
            gas_logno,
            gas_logco,
        ],
        axis=-1,
    )


# ── Line prediction ───────────────────────────────────────────────


def predict_all_lines(
    nn_params: jnp.ndarray,
    weights: CueWeights,
    gas_logq: jnp.ndarray,
    gas_logqion: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Predict all emission line luminosities.

    Uses batched matrix multiplications across all 16 line sub-networks
    for the shared hidden layers (same architecture: 12→256→256→256),
    then individual output layers + PCA inverse transforms.

    Parameters
    ----------
    nn_params : array, shape (12,)
        NN-ready parameters [dimensionless].
    weights : CueWeights
        Pre-loaded weights.
    gas_logq : float
        log10(Q) ionization charge parameter [dimensionless].
    gas_logqion : float
        log10(Q_H) total ionizing photon rate [log10(photons/s)].

    Returns
    -------
    wavelengths : array, shape (n_lines,)
        Line wavelengths in Angstrom (sorted, vacuum: converted from the
        file's air labels at load) [Angstrom].
    luminosities : array, shape (n_lines,)
        Line luminosities in Lsun [Lsun].

    Notes
    -----
    **JIT-compatible**: yes, all operations use stacked ``jnp`` primitives.

    **Batching**: Hidden layers process all 16 sub-networks simultaneously via
    stacked weight arrays. Individual output layers and PCA transforms follow,
    with zero-padding handling truncated output dimensions.

    **C IV limit**: each line of the C IV 1548, 1551 doublet is limited to
    ``CUE_MAX_CIV_TO_HBETA`` times H-beta of the same call. The network overshoots
    C IV for soft ionizing spectra near ``logU`` = -2.0 to -1.3. Every other line, and
    C IV below the limit, is the network's own output.

    References
    ----------
    .. [1] Li et al. 2025, "Cue: A Fast and Flexible Photoionization Emulator
        for Modeling Nebular Emission Powered by Almost Any Ionizing Source",
        ApJ, 986, 9 (2025). arXiv:2405.04598.
        https://doi.org/10.3847/1538-4357/adcab4

    """
    # Fully batched forward pass over the 16 sub-emulators using the
    # stacked/padded weight arrays prepared in load_cue_weights().
    x = (nn_params[None, :] - weights.batched_param_shifts) / weights.batched_param_scales

    for W, b, alpha, beta in zip(
        weights.batched_W_hidden,
        weights.batched_b_hidden,
        weights.batched_alpha_hidden,
        weights.batched_beta_hidden,
    ):
        x = jnp.einsum("ni,nio->no", x, W) + b
        x = x * (beta + (1.0 - beta) * jax.nn.sigmoid(alpha * x))

    pca_coeffs = jnp.einsum("ni,nio->no", x, weights.batched_W_out) + weights.batched_b_out
    pca_coeffs = pca_coeffs * weights.batched_pca_scale + weights.batched_pca_shift

    log_spec = (
        jnp.einsum("np,npl->nl", pca_coeffs, weights.batched_pca_comp) + weights.batched_pca_mean
    )
    log_spec = log_spec * weights.batched_spec_scale + weights.batched_spec_shift

    n_lines = weights.batched_n_lines
    log_lum_concat = jnp.concatenate([log_spec[i, :n] for i, n in enumerate(n_lines)])
    # Limit C IV before the exponential: the overshoot can exceed what float32 holds.
    hbeta = jnp.argmin(jnp.abs(weights.nn_line_wav - HBETA_VACUUM_AA))
    log_civ_max = log_lum_concat[hbeta] + math.log10(CUE_MAX_CIV_TO_HBETA)
    civ_group = weights.line_names.index("C4")
    civ_start = sum(n_lines[:civ_group])
    civ = slice(civ_start, civ_start + n_lines[civ_group])
    log_lum_concat = log_lum_concat.at[civ].min(log_civ_max)

    log_lum_sorted = log_lum_concat[weights.batched_sort_idx]
    wav_sorted = weights.nn_line_wav[weights.batched_sort_idx]

    # Stay in Lsun internally to avoid 10^x overflow; predict_nebular_sed
    # converts to erg/s at the boundary. The clip is the only defense against
    # NaN/inf poisoning a JAX gradient if gas_logq / gas_logqion go pathological
    # (e.g. inf from a float32 SSP overflow in fit_ionizing_spectrum, cf. #469).
    # ±50 dex is intentionally tight: physical line luminosities sit within
    # ~±20 dex of Lsun for typical galaxies, so saturation here is a load-loud
    # signal of an upstream bug. ±100 (the original) was wide enough that the
    # +51-dex `gas_logq = logU` bug fixed in #477 produced near-physical
    # silently-wrong output rather than blatantly-saturated output.
    exponent = log_lum_sorted - gas_logq + gas_logqion - device_table(_LOG_LSUN)
    # Double-where guard to prevent NaN/inf propagation through 10.0**clip VJP in f32 (#1719)
    finite = jnp.isfinite(exponent)
    exponent_safe = jnp.where(finite, jnp.clip(exponent, -50.0, representable_exponent(50.0)), 0.0)
    luminosities = jnp.where(finite, 10.0**exponent_safe, 0.0)

    return wav_sorted, luminosities


# ── Continuum prediction ──────────────────────────────────────────


def predict_continuum(
    nn_params: jnp.ndarray,
    weights: CueWeights,
    gas_logq: jnp.ndarray,
    gas_logqion: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Predict nebular continuum SED.

    Evaluates the continuum sub-network at the given parameters and rescales
    from log10(Lsun/Hz/Q_H) to erg/s/Hz via ionization parameter normalization.

    Parameters
    ----------
    nn_params : array, shape (12,)
        NN-ready parameters [dimensionless].
    weights : CueWeights
        Pre-loaded weights.
    gas_logq : float
        log10(Q) ionization charge parameter [dimensionless].
    gas_logqion : float
        log10(Q_H) for normalization [log10(photons/s)].

    Returns
    -------
    wavelength : array, shape (n_wave,)
        Continuum wavelength grid in Angstrom (sorted) [Angstrom].
    luminosity : array, shape (n_wave,)
        Nebular continuum in erg/s/Hz [erg/s/Hz].

    Notes
    -----
    **JIT-compatible**: yes, all operations use ``jnp`` primitives.

    **Conversion**: Internal output is log10(Lsun/Hz/Q_H). Rescaled to
    Lsun/Hz via Q_H, then to erg/s/Hz via L_sun constant (3.839e33 erg/s).

    References
    ----------
    .. [1] Li et al. 2025, "Cue: A Fast and Flexible Photoionization Emulator
        for Modeling Nebular Emission Powered by Almost Any Ionizing Source",
        ApJ, 986, 9 (2025). arXiv:2405.04598.
        https://doi.org/10.3847/1538-4357/adcab4

    """
    log_spec = _speculator_log_spectrum(nn_params, weights.cont_net)

    # Sort by wavelength (Cue does wavind_sorted = argsort(cont_wavelength)).
    # The index is precomputed at load (no per-call sort; the grid is fixed).
    # ``jnp.asarray`` at use, because ``cont_wav`` is NumPy when it comes from
    # ``load_cue_weights`` and a tracer when it arrives threaded as
    # ``template_data`` (#1631): indexing a *NumPy* array with a tracer calls
    # ``__array__()`` on it and raises ``TracerArrayConversionError``.
    cont_wav = jnp.asarray(weights.cont_wav)
    sort_idx = weights.cont_sort_idx
    log_spec_sorted = log_spec[sort_idx]
    wav_sorted = cont_wav[sort_idx]

    # Convert from log10(Lsun/Hz/Q_H) to Lsun/Hz:
    # Internal computation stays in Lsun/Hz to avoid exponent overflow;
    # converted to erg/s/Hz at predict_nebular_sed return. Clip tightened
    # from ±100 to ±50 dex in this revision; see predict_all_lines for the
    # full rationale (#477 follow-up).
    exponent = log_spec_sorted - gas_logq + gas_logqion - device_table(_LOG_LSUN)
    # Double-where guard to prevent NaN/inf propagation through 10.0**clip VJP in f32 (#1719)
    finite = jnp.isfinite(exponent)
    exponent_safe = jnp.where(finite, jnp.clip(exponent, -50.0, representable_exponent(50.0)), 0.0)
    luminosity = jnp.where(finite, 10.0**exponent_safe, 0.0)

    # Zero out wavelengths below Lyman limit (Cue convention)
    luminosity = jnp.where(wav_sorted > 911.6, luminosity, 0.0)

    return wav_sorted, luminosity


# ── Ionizing-spectrum warnings ────────────────────────────────────


class CueWNESSPWarning(UserWarning):
    """Deprecated alias retained for backwards compatibility.

    Previously emitted as a warning when wNE SSPs were detected at
    ``CueBackend`` construction; now superseded by ``CueWNESSPError``,
    which raises immediately. Kept so any user code that filters this
    warning class continues to import cleanly.
    """


class CueWNESSPError(ValueError):
    """Raised when CueBackend is constructed with a wNE (with-Nebular-Emission) SSP.

    SSP grids labeled 'wNE' have nebular emission baked in: the ionizing
    photons have already been absorbed by an internal nebular layer, so the
    SSP spectrum reports ``log10(Q_H) ~ 0`` instead of the physical 47–50.
    Feeding such an SSP to Cue produces line luminosities that are
    under-predicted by 4–7 dex (silently) because Cue infers Q_H from the
    SSP rather than receiving it explicitly.

    Detection
    ---------
    Two independent checks run during ``CueBackend.__init__`` when
    ``ssp_data`` is set. They differ in kind, and so does their bypass:

    1. **Declaration**: ``ssp_data.nebular == "included"``, resolved by
       :func:`load_ssp_data` from the ``nebular_included`` HDF5 attribute
       or the ``wNE`` filename convention. Checked first, because the
       retained-LyC wNE class keeps a physical-looking ``Q_H`` that no
       heuristic can catch. **Not bypassable** (#1579): a declaration has
       no false-positive mode, and Cue on top of baked-in nebular emission
       is double-counting in every case.
    2. **Q_H heuristic**: the maximum ``log10(Q_H)`` across SSP bins
       younger than 10 Myr falling outside ``[44, 52]``, on either side of
       the physical 47-50 range for bare stellar populations. This one is a
       suspicion with routine false positives (synthetic test grids read
       ~62), so it is downgradable to ``CueWNESSPWarning`` by setting
       ``TENGRI_ALLOW_WNE_CUE=1``.

    Resolution
    ----------
    Pick one of:

    1. **Use a bare-stellar SSP** (no baked-in nebular). Examples in
       ``data/``: ``fsps_prsc_miles_chabrier.h5``, ``fsps_mist_c3k_a_chabrier.h5``.
       The hosted catalog at https://halos.as.arizona.edu/suchethacooray/
       ssp-spectra/ ships only bare-stellar SSPs.
    2. **Keep the SSP and drop** ``neb={'type': 'cue'}``: a wNE grid's
       baked-in nebular backend already models the lines.
    3. **Pass ssp_data=None** to ``CueBackend`` and provide Q_H externally.
       Suitable when you have your own ionizing-spectrum source.
    """


# log10(Q_H) band outside which an SSP is suspected to be wNE.
# Normal bare O/B stars at < 10 Myr give log10(Q_H) ~ 47–50 per Msun.
# wNE SSPs fail in BOTH directions: grids with the LyC pre-absorbed report
# Q_H ≈ 0 (log10 stored as –99, caught by the lower bound), while grids
# that keep the baked-in nebular continuum corrupt the ionizing power-law
# fit UPWARD (observed: log10(Q_H) ≈ 62 for ssp_prsc_*_wNE_* files; the
# nebular continuum in the fit window masquerades as ionizing flux).
# The band gives > 2 dex headroom on each side of the physical range.
_WNE_LOGQH_THRESHOLD: float = 44.0
_WNE_LOGQH_UPPER: float = 52.0

# Age cutoff (log10 yr) for young SSP bins used in the wNE check.
_YOUNG_LOG_AGE_MAX: float = 7.0  # 10 Myr


# ── Cue backend: NN emulator of CLOUDY's nebular emission ─────────


class _BalmerExtension(NamedTuple):
    """Static (numpy) description of the Balmer lines appended to Cue's sorted catalog."""

    hbeta_index: int
    wavelength: np.ndarray
    ratio: np.ndarray
    sensitivity: np.ndarray
    names: tuple


def _build_balmer_extension(sorted_wav: np.ndarray, n_max: int | None) -> _BalmerExtension | None:
    """Locate H-beta in the sorted catalog and tabulate the lines appended after it."""
    if n_max is None or n_max < BALMER_SERIES_N_FIRST:
        return None
    hbeta_index = int(np.argmin(np.abs(sorted_wav - HBETA_VACUUM_AA)))
    if abs(float(sorted_wav[hbeta_index]) - HBETA_VACUUM_AA) > 0.1:
        raise ValueError(
            f"Cue catalog has no H-beta within 0.1 A of {HBETA_VACUUM_AA} A "
            f"(nearest {float(sorted_wav[hbeta_index])} A); cannot anchor the Balmer series."
        )
    n_upper, wavelength, ratio, sensitivity = balmer_series_arrays(n_max)
    return _BalmerExtension(
        hbeta_index,
        wavelength,
        ratio,
        sensitivity,
        tuple(f"H{int(n)}" for n in n_upper),
    )


#: Cue's ionizing-spectrum and gas overrides, forwarded when a caller sets them in ``params``.
_CUE_PARAM_OVERRIDE_KEYS: tuple[str, ...] = (
    "ionspec_index1",
    "ionspec_index2",
    "ionspec_index3",
    "ionspec_index4",
    "ionspec_logLratio1",
    "ionspec_logLratio2",
    "ionspec_logLratio3",
    "gas_logn",
    "gas_logno",
    "gas_logco",
)


class CueBackend(NebularBackendDefaults):
    """Cue neural net emulator backend for nebular emission.

    Loads pre-trained Speculator network weights and predicts nebular
    emission lines and continuum as a function of 12 parameters (7
    ionizing spectrum shape + 5 gas properties).

    Unlike the CLOUDY grid backend, Cue does NOT depend on SSP age bins
    or stellar metallicity for the nebular prediction itself. Instead,
    the ionizing spectrum shape and Q_H are provided directly (either
    from power-law fitting of the SSP or as free parameters).

    Parameters
    ----------
    weights_path : str
        Path to ``cue_weights.npz`` file containing pre-trained network weights.
    ssp_data : object, optional
        SSP data container with fields ``ssp_wave``, ``ssp_flux``,
        ``ssp_lgmet``, ``ssp_lg_age_gyr``. If provided, ionizing spectrum
        parameters and Q_H are precomputed for all (metallicity, age) bins
        and cached for fast interpolation. Default: None (no precomputation).
    default_gas_logqion : float, optional
        Default log10(Q_H) normalization [log10(photons/s)] when not specified
        per call. Default: 49.1 (typical for young stellar populations).
    balmer_series_n_max : int or None, optional
        Highest hydrogen Balmer upper level appended to the full catalog above
        Cue's last native line (H10), from 10 to 50; ``None`` (or 10) appends
        none. Default 50. The legacy 128-line subset is never extended.
    ionizing_combine : {"per_age", "composite", "young_old"}, optional
        How the counted SSP ages are grouped into Cue calls; the group line
        luminosities are summed. ``per_age`` (default) gives each age bin its own
        call with that row's shape, ``young_old`` splits at 1e7 yr, and
        ``composite`` is one call on the summed spectrum. See the Notes.

    Notes
    -----
    **JIT-compatible**: Methods return JAX arrays suitable for JIT compilation.
    Neural network forward passes are pure functions with no side effects.

    **Balmer series above H10**: the lines H11 to ``balmer_series_n_max`` carry
    :math:`L(\\mathrm{H}n) = R_n\\,L(\\mathrm{H}\\beta)` with :math:`R_n` the
    Case-B emissivity ratio of Storey & Hummer (1995) at 10^4 K and 10^2 cm^-3,
    taken from H-beta after the escape and dust factors so the added lines carry
    them too. They follow the native lines of the full catalog in order of ``n``,
    so every native index (``line_old_idx``) is unchanged. Approximation: fixed
    :math:`(T_e, n_e)`; the ratios change by up to
    6.7% for :math:`n \\le 24` and 27% at :math:`n = 50` over 5000-20000 K and
    :math:`n_e` = 10^2-10^3 cm^-3 (``tengri.components.nebular._balmer_series``).

    **Precomputation**: If ``ssp_data`` is provided, ionizing spectrum
    parameters are precomputed once at init time via
    ``precompute_ionizing_params_table``. At inference time, values are
    interpolated on the (metallicity, age) grid (linear in age, native-slope
    PCHIP across metallicity) for fast gradient evaluation. Warnings are emitted
    if the SSP appears to have baked-in nebular emission (wNE), which violates
    Cue's assumptions.

    **Response to ``neb_logU``**: ``neb_logU`` is passed unchanged as
    Cue's ``gas_logu``, the inner-face U at R = 10^19 cm (trained range
    ``CUE_TRAINED_LOG_U``; Li et al. 2025, arXiv:2405.04598, Table 1), and the
    network sees ``logQ = logU + log10(4 pi) + 2 log10(R) + log10(n_H) +
    log10(c)`` (``cue.utils.logQ``). Unlike a CLOUDY grid at a fixed ionizing
    spectrum, Cue also takes the 7 ionizing-shape inputs, and the O++ zone it
    predicts depends on them. For Cue's default hard young-starburst shape
    [O III]/H-beta rises from 3.4 to 6.1 between log U = -3 and -1.5. For the soft
    shape fitted to a delayed-tau population (tau = 300 Myr, age 100 Myr, FSPS
    MIST+MILES, Z = 0.02) it saturates: 0.60, 0.67, 0.65 at log U = -3, -2, -1.5.
    The saturated level depends on the population's age weights (about 0.3-0.65
    for nearby star formation histories). A flat [O III]/H-beta against
    ``neb_logU`` therefore reflects the SSP-derived shape, not a dead input; the
    wiring is guarded by ``tests/components/nebular/test_cue_logu_response.py``.
    Gas logU inputs are held inside ``CUE_TRAINED_LOG_U`` (Li et al. 2025,
    arXiv:2405.04598, Table 1, log U in [-4, -1]) by a straight-through clamp
    (:func:`~tengri.components.nebular.ionizing_spectrum.straight_through_clip`, #3683), applied
    to both the HII ``neb_logU`` and the DIG query ``neb_logU + neb_dig_delta_logU``
    at the network input. The clamp is published as ``neb_logU_clamped`` (HII, 1.0
    when held) and ``neb_dig_clamped_frac`` (the DIG share held).

    **Ionizing-shape range and SSP requirement**: the 7 ionizing-shape inputs
    (``ionspec_index1..4``, ``ionspec_logLratio1..3``) were trained inside the
    box held in ``ionizing_spectrum._CLIP_RANGES`` (the Cue reference code's
    range, which differs from Li et al. 2025, arXiv:2405.04598, Table 1 in two
    floors; see the comment there). The shape tengri derives from the SSP
    is clamped to that box (a straight-through clamp: value equal to the input
    and gradient unchanged wherever the shape is inside it) before the network,
    and :class:`~tengri.config.exceptions.CueIonizingShapeWarning` is issued at
    build when a constant-SFR young composite of the SSP leaves it. Use an SSP
    whose Lyman continuum below 912 Å is densely sampled (for example
    ``fsps_mist_c3k_a_chabrier`` or ``fsps_prsc_miles_chabrier``); the
    ionizing-shape fit needs points in each of the four segments
    (1-228, 228-353, 353-504 and 504-912 Å).

    **Ionizing combine**: each group's ionizing shape is the four-segment fit of its
    cube rows and its Q_H is its share of the stellar total (``per_age``: one group
    per age bin; ``young_old``: the ages below and above 1e7 yr; ``composite``: all
    counted ages). The group shapes are clamped to Cue's trained box at run time
    with the same straight-through clamp. The clamp is no longer silent: the derived scalar
    ``cue_clamped_qh_share`` is the Q_H-weighted share of the groups whose shape it moved
    (0 with explicit ``ionspec_*``, which replace the shape). Burst or quenched histories
    put most of their Q_H on the clamp (a single age at 1e8 yr gives 1); a young constant
    SFR gives about 0.006.

    **Calling conventions**: Two modes are supported:

    1. **High-level** (CloudyGridBackend compatible): Pass ``ssp_weights``,
       ``ssp_log_ages_yr``, ``log_z`` to ``predict_nebular_*`` methods.
       Q_H and ionizing spectrum are derived from the SSP internally.
    2. **Low-level** (direct Cue parameters): Pass ``gas_logu``, ``gas_logz``,
       ``gas_logqion``, and ``ionspec_*`` explicitly. Useful for fitting
       these parameters as free parameters or using external ionizing spectra.

    """

    config_name: ClassVar[str] = "cue"
    trained_log_u = CUE_TRAINED_LOG_U
    supports_split_sed: ClassVar[bool] = True
    #: ``predict_nebular_sed`` takes ``sed_unit_log10`` and returns hat = L_nu / U (#1388).
    hat_native_sed: ClassVar[bool] = True
    line_fraction_policy: ClassVar[bool] = True
    reads: ClassVar[tuple[str, ...]] = ("lnu_age", "ssp_ages_yr")
    carries_freefree: ClassVar[bool] = True
    additive: ClassVar[bool] = True
    requires_instance: ClassVar[bool] = True
    caches_filters: ClassVar[bool] = True

    def call_kwargs(self, state, params, common: dict) -> dict:
        """Cue's keyword surface for one evaluation: shared kwargs, stellar population, overrides.

        The population is SSP-derived when upstream publishes ``age_weights`` and
        ``ssp_ages_yr``, so the ionizing-spectrum shape and Q_H both follow the
        stellar population (the legacy ``predict_line_fluxes`` parity). The shape is
        fitted to the age sum of the stellar component's per-age ionizing spectrum
        ``lnu_age_ion`` when it is published, so the stellar metallicity treatment
        (tabulated, evolving, [alpha/Fe]) carries into the shape. Otherwise
        it falls back to the ``gas_logqion`` shortcut, or to Cue's own defaults
        when neither is published. ``ionspec_*`` and ``gas_*`` values in ``params``
        are forwarded. ``common`` is never mutated.

        Parameters
        ----------
        state : ForwardState
            Current pipeline state (age weights, ages and ``log_nion``).
        params : Mapping
            Prefix-sliced parameter dict this component sees.
        common : dict
            The component's shared kwargs.

        Returns
        -------
        dict
            Keyword arguments for :meth:`predict_nebular_sed`,
            :meth:`predict_nebular_line_luminosities` and :meth:`predict_nebular_split`.
        """
        age_weights = state.derived.get("age_weights")
        ssp_ages_yr = state.derived.get("ssp_ages_yr")
        population: dict = {}
        if "gas_logqion" in params:
            population["gas_logqion"] = jnp.asarray(params["gas_logqion"])
        elif age_weights is not None and ssp_ages_yr is not None:
            population["ssp_weights"] = jnp.asarray(age_weights)
            population["ssp_log_ages_yr"] = jnp.log10(jnp.asarray(ssp_ages_yr))
            lnu_age_ion = state.derived.get("lnu_age_ion")
            if lnu_age_ion is not None:
                population["ssp_lnu_ion"] = jnp.asarray(lnu_age_ion)
                population["ssp_log_lnu_ion"] = state.derived.get("log_lnu_age_ion")
                log_nion = state.derived.get("log_nion")
                population["ssp_log_nion"] = None if log_nion is None else jnp.asarray(log_nion)
        else:
            log_nion = state.derived.get("log_nion")
            if log_nion is not None:
                population["gas_logqion"] = jnp.maximum(log_nion, 0.0)
        overrides = {
            key: jnp.asarray(params[key]) for key in _CUE_PARAM_OVERRIDE_KEYS if key in params
        }
        call = dict(common)
        # Cue's low-level path defaults; ``mix_dig_emission`` names them explicitly.
        call.setdefault("ssp_weights", None)
        call.setdefault("ssp_log_ages_yr", None)
        call.setdefault("ssp_lnu_ion", None)
        call.setdefault("ssp_log_nion", None)
        call.setdefault("ssp_log_lnu_ion", None)
        call.update(population)
        call.update(overrides)
        return call

    @classmethod
    def line_catalog_kwargs(cls, *, full_catalog: bool) -> dict:
        """The 128-line Cloudy/FSPS subset, or the full ~271-species catalog on request (#303)."""
        return {"cloudyfsps_only": not full_catalog}

    def extra_derived(self, common: dict, params, state, *, clamped_share=None) -> dict:
        """Publish ``neb_log_no`` and the trained-range clamps (#2693, #3683, #3573).

        ``neb_logU_clamped`` is 1.0 when the HII ``neb_logU`` was held at the trained
        edge, else 0.0 [dimensionless]. ``neb_dig_clamped_frac`` is the DIG mass
        fraction whose query was held (0 when DIG is inactive or in range)
        [dimensionless, in [0, 1]]. ``cue_clamped_qh_share`` is the Q_H-weighted share
        of the groups whose ionizing shape the Cue clamp moved. On the grid path
        ``clamped_share`` is the table's build-time share: the build-time reference
        history's share; the shape is fixed at build, so no fit runs per evaluation.
        """
        share = (
            self._clamped_qh_share(self.call_kwargs(state, params, common))
            if clamped_share is None
            else jnp.asarray(clamped_share)
        )
        return {
            "neb_log_no": self.effective_log_no(
                neb_logZ_gas=common["neb_logZ_gas"],
                gas_logno=jnp.asarray(params.get("gas_logno", DEFAULT_GAS_LOGNO)),
                **({"gas_logz": jnp.asarray(params["gas_logz"])} if "gas_logz" in params else {}),
            ),
            "cue_clamped_qh_share": share,
            "neb_logU_clamped": held_logU_flag(common["neb_logU"], self.trained_log_u),
            "neb_dig_clamped_frac": dig_clamped_frac(
                common["neb_logU"],
                params.get("neb_dig_frac", DEFAULT_NEB_DIG_FRAC),
                params.get("neb_dig_delta_logU", DEFAULT_NEB_DIG_DELTA_LOGU),
                self.trained_log_u,
            ),
        }

    def _clamped_qh_share(self, call: dict) -> jnp.ndarray:
        """Q_H-weighted share of the groups whose ionizing shape the clamp moved.

        Zero without a stellar cube (no group shapes are fitted) and with all seven
        ``ionspec_*`` explicit (they replace the shape, which the clamp never reaches).
        """
        # Measured: compiled FLOPs with the share vs zeroed differ by 0.0009% (per_age exact).
        if call.get("ssp_lnu_ion") is None or call.get("ssp_weights") is None:
            return jnp.zeros(())
        if call.get("ssp_log_nion") is None or all(call.get(k) is not None for k in IONSPEC_NAMES):
            return jnp.zeros(())
        # gas_logz is not read here, so the scalar log_z is a placeholder.
        out = self._compute_weighted_cue_params(
            call["ssp_weights"],
            call["ssp_log_ages_yr"],
            0.0,
            ssp_lnu_ion=call["ssp_lnu_ion"],
            ssp_log_nion=call["ssp_log_nion"],
            ssp_log_lnu_ion=call.get("ssp_log_lnu_ion"),
        )
        return out["cue_clamped_qh_share"]

    def split_nebular(self, call: dict, template_data):
        """Return ``(continuum, line_wave, line_lum)`` from :meth:`predict_nebular_split`."""
        return self.predict_nebular_split(**call, template_data=template_data)

    @classmethod
    def parameters(cls) -> list:
        """Free-parameter declarations this backend contributes [see class docs]."""
        return [*NEBULAR_STANDARD_PARAMS, *CUE_IONSPEC_PARAMS, *CUE_GAS_EXTRA_PARAMS]

    #: erg/s per [Lsun] for **this backend's** line catalog, read by
    #: :class:`~tengri.components.nebular.component.NebularSEDComponent` at the
    #: one seam that publishes ``line_lums`` in erg/s (#1559).
    #:
    #: Cue is the exception, deliberately: its network was trained against
    #: ``L_sun = 3.839e33``, not IAU 2015's 3.828e33 (CLAUDE.md, "Physical
    #: constants"). Converting its output with the IAU value biases every Cue
    #: line by +0.287%: systematic, and far too small for a units test to see,
    #: which is exactly the kind of error that survives.
    lsun_erg: float = _LSUN_ERG

    @classmethod
    def from_spec(cls, spec, ssp_data):
        """Build the Cue backend that a model spec selects.

        Parameters
        ----------
        spec : Parameters
            Model spec. Reads ``cue_weights_path`` and the optional ``cue_nitrogen``,
            ``cue_lyc_max_age_yr`` and ``cue_balmer_series_n_max`` values.
        ssp_data : SSPData
            Stellar grid the emulator is evaluated on.

        Returns
        -------
        CueBackend
            The backend instance.
        """
        return cls(
            spec.cue_weights_path,
            ssp_data=ssp_data,
            nitrogen=getattr(spec, "cue_nitrogen", "absolute"),
            lyc_max_age_yr=getattr(spec, "cue_lyc_max_age_yr", "all"),
            ionizing_combine=getattr(spec, "cue_ionizing_combine", IONIZING_COMBINE_DEFAULT),
            balmer_series_n_max=getattr(
                spec, "cue_balmer_series_n_max", BALMER_SERIES_N_MAX_DEFAULT
            ),
        )

    def __init__(
        self,
        weights_path: str,
        ssp_data=None,
        default_gas_logqion: float = 49.1,
        nitrogen: str = "absolute",
        lyc_max_age_yr: str | float = LYC_ALL_AGES,
        balmer_series_n_max: int | None = BALMER_SERIES_N_MAX_DEFAULT,
        ionizing_combine: str = IONIZING_COMBINE_DEFAULT,
    ) -> None:
        if nitrogen not in CUE_NITROGEN_MODES:
            raise ValueError(
                f"CueBackend nitrogen={nitrogen!r}: expected one of {CUE_NITROGEN_MODES}."
            )
        self.nitrogen = nitrogen
        # Oldest stellar age whose ionizing photons are counted: 'all' or an age [yr].
        # The table below is built under the same cutoff and the age mask in
        # ``_compute_weighted_cue_params`` reads it, so the two cannot drift apart.
        self.lyc_max_age_yr = validate_lyc_max_age_yr(lyc_max_age_yr)
        self._lyc_max_log_age = lyc_max_log_age(self.lyc_max_age_yr)
        # How the counted ages are grouped into Cue calls (see _weighted_cue_params_raw).
        self.ionizing_combine = validate_ionizing_combine(ionizing_combine)
        # Build-only, static: keep the leading per-group axis (one row per Cue call)
        # through the lines, continuum and rendering instead of summing it in
        # _predict_emulator. Read at trace time; the default False is the summed path.
        self.keep_age_axis = False
        self.name = "cue"
        self.has_free_params = True
        self.has_continuum = True
        self.weights = load_cue_weights(weights_path)
        self.default_gas_logqion = default_gas_logqion

        # Cache sorted wavelength arrays. NumPy, for the reason in
        # ``load_cue_weights``: this backend is memoized in a module-level
        # global (``nlr_cloudy._CUE_AGN_BACKEND``), so anything built here
        # inside a jit trace would be handed to the *next* trace (#1631).
        self._line_sort_idx = np.argsort(self.weights.nn_line_wav)
        self.balmer_series_n_max = validate_balmer_series_n_max(balmer_series_n_max)
        self._balmer = _build_balmer_extension(
            np.asarray(self.weights.nn_line_wav)[np.asarray(self.weights.batched_sort_idx)],
            self.balmer_series_n_max,
        )

        # Precompute ionizing spectrum parameters from SSP if provided.
        # These serve as defaults when ionspec params are not explicitly
        # specified. Users can override by setting ionspec_index1..4 and
        # ionspec_logLratio1..3 as free params in Parameters.
        self._ionspec_table = None
        self._logqion_table = None
        self._ssp_lgmet = None
        self._ssp_log_age_yr = None
        self._ssp_wave_host = None
        if ssp_data is not None:
            self._precompute_ionizing_params(ssp_data)

    def _precompute_ionizing_params(self, ssp_data) -> None:
        """Precompute ionizing spectrum parameters for all SSP (met, age)."""
        import numpy as np

        from tengri.components.nebular.ionizing_spectrum import (
            precompute_ionizing_params_table,
            require_ionizing_coverage,
        )

        # Coverage check (#3417, shared helper #3444), first so that no table or cache work
        # runs on a grid that cannot give one. A truncated grid is refused, not read as dark.
        require_ionizing_coverage(ssp_data.ssp_wave, backend="cue (CueBackend)")

        # Metadata check (#1014): a grid flagged nebular-included is refused
        # outright, BEFORE the Q_H heuristic below: the retained-LyC wNE
        # class keeps its ionizing continuum (measured young-bin log Q_H =
        # 46.91, identical to the bare parent grid), so no physics heuristic
        # can catch it. The flag comes from the ``nebular_included`` HDF5
        # attribute or the wNE filename convention via ``load_ssp_data``.
        if getattr(ssp_data, "nebular", "unknown") == "included":
            # Deliberately NOT bypassable by TENGRI_ALLOW_WNE_CUE (#1579).
            # That switch exists for the Q_H *heuristic* below, whose false
            # positives are routine: the synthetic fixtures trip it, which
            # is why tests/conftest.py sets it suite-wide. This branch is a
            # *declaration*, not a suspicion: it reads the nebular_included
            # attribute (or the wNE filename), and there is no science case
            # for Cue on top of baked-in nebular emission. Wiring both to one
            # switch let the fixture accommodation silently license real wNE
            # grids, and the N=8 PSD pilot fit a double-counted model for it.
            raise CueWNESSPError(
                "CueBackend received an SSP flagged nebular-included (wNE): "
                "nebular continuum and lines are already baked into the "
                "templates, so adding Cue on top double-counts nebular "
                "emission.\n"
                "\n"
                "Fix (one of):\n"
                "  1. Download a bare-stellar SSP and retry:\n"
                "     tengri.download_ssp('fsps_prsc_miles_chabrier')\n"
                "     Then rebuild the model with that grid.\n"
                "  2. Keep this SSP and drop neb={'type': 'cue'}: the\n"
                "     baked-in nebular backend already models the lines."
            )

        # Segment coverage for the four-segment ionizing fit (IonizingSegmentCoverageError),
        # run here so a coarse Lyman continuum fails at build, not on the first forward call.
        from tengri.components.nebular.ionizing_fit import ionizing_layout
        from tengri.components.nebular.ionizing_spectrum import SEGMENT_EDGES

        ionizing_layout(np.asarray(ssp_data.ssp_wave, dtype=np.float64), np.asarray(SEGMENT_EDGES))

        ssp_flux_np = np.array(ssp_data.ssp_flux)
        self._alpha_fe_table_node = None
        if ssp_flux_np.ndim == 4:
            # A 4D ([alpha/Fe]-axis) library (#226): the ionizing-parameter tables are fitted per
            # (Z, age) from ONE [alpha/Fe] slab, the node nearest solar, so the nebular ionizing
            # spectrum is that of the solar-scaled templates whatever met_alpha_fe is sampled. The
            # Lyman-continuum shape of the young, hot stars that set Q_H and the ionizing slopes
            # depends weakly on [alpha/Fe] next to its dependence on Z and age; the stellar
            # continuum and lines of the 4D cube are still interpolated at met_alpha_fe by the
            # stellar component. Recorded in ``_alpha_fe_table_node`` so a record can state the
            # approximation.
            alpha_nodes = np.array(ssp_data.ssp_alpha_fe)
            k = int(np.argmin(np.abs(alpha_nodes)))
            ssp_flux_np = ssp_flux_np[:, k]
            self._alpha_fe_table_node = float(alpha_nodes[k])
        result = precompute_ionizing_params_table(
            np.array(ssp_data.ssp_wave),
            ssp_flux_np,
            np.array(ssp_data.ssp_lgmet),
            ssp_log_age_yr=np.array(ssp_data.ssp_lg_age_gyr) + 9.0,
            max_log_age=self._lyc_max_log_age,
        )
        self._ionspec_table = jnp.array(result["ionspec_table"])
        self._logqion_table = jnp.array(result["logqion_table"])
        self._ssp_lgmet = jnp.array(ssp_data.ssp_lgmet)
        self._ssp_log_age_yr = jnp.array(ssp_data.ssp_lg_age_gyr) + 9.0
        # The SSP wavelength grid: the stellar component's ``lnu_age_ion`` is a prefix
        # of it, and the four-segment fit's static layout is read from it.
        self._ssp_wave_host = np.asarray(ssp_data.ssp_wave, dtype=np.float64)

        self._warn_if_shape_outside_trained_box(result)

        # wNE SSP detection: young stellar populations (< 10 Myr) in a bare SSP
        # produce log10(Q_H) ~ 47–50.  If the maximum across all metallicities for
        # young bins is below the threshold, the SSP likely has baked-in nebular
        # emission (wNE), making Cue's ionizing-spectrum fit unreliable.
        log_age_yr_np = np.array(self._ssp_log_age_yr)
        young_mask = log_age_yr_np <= _YOUNG_LOG_AGE_MAX
        if young_mask.any():
            logqion_np = np.array(self._logqion_table)  # (n_met, n_age)
            max_logqion_young = float(logqion_np[:, young_mask].max())
            if not (_WNE_LOGQH_THRESHOLD <= max_logqion_young <= _WNE_LOGQH_UPPER):
                direction = (
                    "well below the ~47-50 floor for bare stellar populations "
                    ": the ionizing photons were pre-absorbed by a baked-in "
                    "nebular layer. Cue's ionizing-spectrum fit will "
                    "under-predict line luminosities by 4-7 dex"
                    if max_logqion_young < _WNE_LOGQH_THRESHOLD
                    else "far above the physical ~47-50 range for bare stellar "
                    "populations: baked-in nebular continuum in the fit "
                    "window masquerades as ionizing flux, corrupting Cue's "
                    "power-law fit"
                )
                msg = (
                    "CueBackend received a wNE (with-Nebular-Emission) SSP. "
                    f"Max log10(Q_H) for bins younger than 10 Myr is "
                    f"{max_logqion_young:.1f}, {direction}.\n"
                    "\n"
                    "Fix (one of):\n"
                    "  1. Use a bare-stellar SSP. The four recipes that\n"
                    "     use Cue (star_forming_photometry, quiescent_z0,\n"
                    "     stochastic_sfh_jwst, agn_panchromatic) need a\n"
                    "     file like fsps_prsc_miles_chabrier.h5. Download with:\n"
                    "         from tengri import download_ssp\n"
                    "         path = download_ssp('fsps_prsc_miles_chabrier.h5')\n"
                    "     then  load_ssp_data(str(path)). See\n"
                    "     tengri.data.list_remote_ssps() for the full catalog.\n"
                    "  2. Pass ssp_data=None to CueBackend and provide Q_H\n"
                    "     externally.\n"
                    "  3. Bypass for testing: set TENGRI_ALLOW_WNE_CUE=1\n"
                    "     (downgrades to a warning)."
                )
                if os.environ.get("TENGRI_ALLOW_WNE_CUE"):
                    warnings.warn(msg, CueWNESSPWarning, stacklevel=3)
                else:
                    raise CueWNESSPError(msg)

    def _warn_if_shape_outside_trained_box(self, table: dict) -> None:
        """Warn once per SSP when a row that carries photons leaves Cue's trained range.

        Reads the per-SSP shape table (each SSP row's own four-segment fit, clamped to
        ``_CLIP_RANGES``, the Cue reference code's training range) and the per-row Q_H.
        A row is flagged when one of its parameters sits on a bound of that range (it
        was clamped) and it carries at
        least :data:`_BOX_CHECK_MIN_QH_SHARE` of a constant-star-formation population's
        Q_H at its metallicity, over the bins that feed Cue (every age, or those up to
        ``lyc_max_age_yr``). Old or extreme rows that saturate routinely carry no
        photons and are not flagged. The verdict is memoized per SSP (keyed on the
        process-wide memoized ionizing table, one object per SSP fingerprint), so a
        repeated build neither recomputes nor repeats the warning.
        """
        if id(table) in _SHAPE_CHECKED:
            return
        _SHAPE_CHECKED[id(table)] = table  # holding the table keeps its id unique
        ages = np.asarray(self._ssp_log_age_yr)
        counted = (
            np.ones(ages.shape, dtype=bool)
            if self._lyc_max_log_age is None
            else ages <= self._lyc_max_log_age
        )
        if not counted.any():
            return
        shape = np.asarray(table["ionspec_table"], dtype=np.float64)  # (n_met, n_age, 7)
        logq = np.asarray(table["logqion_table"], dtype=np.float64)  # (n_met, n_age)
        dt = np.where(counted, np.gradient(10.0**ages), 0.0)
        q = np.where(np.isfinite(logq), 10.0 ** (logq - np.nanmax(logq)), 0.0) * dt[None, :]
        # Zero is legitimate: a row with no ionizing photons has all-zero shares (none flagged).
        share = q / np.maximum(q.sum(axis=1, keepdims=True), np.finfo(np.float64).tiny)
        carries = share >= _BOX_CHECK_MIN_QH_SHARE
        lgmet_np = np.asarray(self._ssp_lgmet)
        worst: dict[str, tuple[float, float]] = {}
        for j, name in enumerate(IONSPEC_NAMES):
            lo, hi = _CLIP_RANGES[name]
            v = shape[..., j]
            clamped = carries & ((v <= lo) | (v >= hi))
            if clamped.any():
                weight = np.where(clamped, share, 0.0)
                im, ia = np.unravel_index(int(np.argmax(weight)), weight.shape)
                worst[name] = (float(v[im, ia]), float(lgmet_np[im]))
        if not worst:
            return
        lines = "\n".join(
            f"  {name} clamped to {v:.3g} at log10(Z) = {z:.2f}; trained range "
            f"[{_CLIP_RANGES[name][0]:g}, {_CLIP_RANGES[name][1]:g}]"
            for name, (v, z) in worst.items()
        )
        warnings.warn(
            "The ionizing shape fitted to this SSP lies outside the range Cue was "
            "trained on (Cue reference code bounds; Li et al. 2025, "
            "arXiv:2405.04598) for an SSP age that carries ionizing photons:\n"
            f"{lines}\n"
            "The parameter is clamped to the nearest trained bound before the "
            "network, so the emulator is not extrapolated, but the nebular "
            "emission then reflects the clamped shape, not the SSP's. Use an SSP "
            "with a densely sampled Lyman continuum below 912 A, e.g. "
            "fsps_mist_c3k_a_chabrier or fsps_prsc_miles_chabrier, or pass "
            "explicit ionspec_* values.",
            CueIonizingShapeWarning,
            stacklevel=3,
        )

    def get_ionizing_params_at(
        self,
        log_z: float,
        log_age_yr: float,
    ) -> tuple[jnp.ndarray, float]:
        """Get precomputed ionizing params at (Z, age) via interpolation.

        Retrieves cached ionizing spectrum parameters and Q_H via interpolation
        on the SSP (metallicity, age) grid: linear in age, native-slope PCHIP
        across metallicity. Returns (None, None)
        if precomputation was not requested at initialization.

        Parameters
        ----------
        log_z : float
            Target stellar metallicity log10(Z) [log10(Z)].
        log_age_yr : float
            Target stellar age log10(age/yr) [log10(yr)].

        Returns
        -------
        ionspec_7 : ndarray, shape (7,) or None
            Interpolated ionizing spectrum parameters:
            [ionspec_index1, ionspec_index2, ionspec_index3, ionspec_index4,
            ionspec_logLratio1, ionspec_logLratio2, ionspec_logLratio3]
            [dimensionless] or None if not precomputed.
        logqion : float or None
            Interpolated log10(Q_H) [log10(photons/s)] or None if not precomputed.

        Notes
        -----
        **JIT-compatible**: yes, the interpolation uses ``jnp`` primitives.

        **Caching**: Results are precomputed once at CueBackend.__init__ if
        ``ssp_data`` is provided. Subsequent calls perform fast interpolation
        on the cached tables without recomputing power-law fits.

        """
        if self._ionspec_table is None:
            return None, None

        from tengri.components.nebular.ionizing_spectrum import interpolate_ionizing_params

        return interpolate_ionizing_params(
            self._ionspec_table,
            self._logqion_table,
            self._ssp_lgmet,
            self._ssp_log_age_yr,
            log_z,
            log_age_yr,
        )

    # ── High-level entry points: same signatures as CloudyGridBackend ────

    # Default ionizing spectrum shape (young starburst)
    _IONSPEC_DEFAULTS: ClassVar[dict] = dict(
        ionspec_index1=19.7,
        ionspec_index2=5.3,
        ionspec_index3=1.6,
        ionspec_index4=0.6,
        ionspec_logLratio1=3.9,
        ionspec_logLratio2=0.01,
        ionspec_logLratio3=0.2,
    )

    def _resolve_cue_params(
        self,
        ssp_weights=None,
        ssp_lnu_ion=None,
        ssp_log_nion=None,
        ssp_log_lnu_ion=None,
        ssp_log_ages_yr=None,
        log_z=None,
        neb_logU=DEFAULT_NEB_LOGU,
        neb_logZ_gas=None,
        gas_logu=None,
        gas_logn=DEFAULT_GAS_LOGN,
        gas_logz=None,
        gas_logno=DEFAULT_GAS_LOGNO,
        gas_logco=DEFAULT_GAS_LOGCO,
        gas_logqion=None,
        ionspec_index1=None,
        ionspec_index2=None,
        ionspec_index3=None,
        ionspec_index4=None,
        ionspec_logLratio1=None,
        ionspec_logLratio2=None,
        ionspec_logLratio3=None,
        **_kwargs,
    ) -> dict:
        """Resolve Cue params from high-level or low-level inputs.

        High-level (ssp_weights provided): derives Q_H, ionspec, gas_logz
        from SSP.  Explicit overrides take precedence over derived values.
        Low-level (ssp_weights=None): fills from defaults.

        Q_H always comes from the stellar cube when a population is given. All seven
        ``ionspec_*`` given explicitly replace the shape of every group. This is an exact
        identity, not an approximation: a Cue line is linear in Q_H and every group then
        has the same shape, so every ``ionizing_combine`` mode returns the lines of one
        call with the summed Q_H. An explicit ``gas_logqion`` rescales the groups to it.

        Unit conventions: `neb_logZ_gas` is ABSOLUTE log10(Z) while Cue's
        `gas_logz` is RELATIVE log10(Z/Zsun). Low-level path converts with
        `gas_logz = neb_logZ_gas - LOG10_ZSUN` (or 0.0 if neb_logZ_gas is None).

        Returns a flat dict with all 12 Cue params + gas_logqion.
        """
        if ssp_weights is not None and ssp_lnu_ion is None:
            raise ValueError(_NEEDS_LNU_AGE_ION)
        if ssp_weights is not None:
            # Q_H always comes from the cube; an explicit ionspec_* replaces the shape only.
            derived = self._compute_weighted_cue_params(
                ssp_weights,
                ssp_log_ages_yr,
                log_z,
                neb_logU=neb_logU,
                neb_logZ_gas=neb_logZ_gas,
                gas_logn=gas_logn,
                gas_logno=gas_logno,
                gas_logco=gas_logco,
                ssp_lnu_ion=ssp_lnu_ion,
                ssp_log_nion=ssp_log_nion,
                ssp_log_lnu_ion=ssp_log_lnu_ion,
            )
        else:
            derived = {}
        if jnp.ndim(derived.get("gas_logqion", 0.0)) == 1:
            # Grouped ionizing_combine. An explicit total Q_H rescales the groups (their
            # relative Q_H kept); without one, the groups stand as derived.
            q_groups = derived["gas_logqion"]
            if gas_logqion is not None:
                q_groups = _rescale_groups_to_total(q_groups, gas_logqion)
            derived = {**derived, "gas_logqion": q_groups}
            gas_logqion = q_groups

        # Check if we're about to silently use the built-in young-starburst defaults
        # This happens when: (1) no SSP data at construction time, (2) no SSP weights passed,
        # and (3) no explicit ionspec overrides provided.
        import sys

        if (
            self._ionspec_table is None
            and ssp_weights is None
            and ionspec_index1 is None
            and ionspec_index2 is None
            and ionspec_index3 is None
            and ionspec_index4 is None
            and ionspec_logLratio1 is None
            and ionspec_logLratio2 is None
            and ionspec_logLratio3 is None
        ):
            # Access the module-level flag via sys.modules to avoid closure issues
            this_module = sys.modules[__name__]
            if not getattr(this_module, "_IONSPEC_DEFAULT_WARNED", False):
                msg = (
                    "CueBackend: using built-in young-starburst ionizing spectrum defaults "
                    "(index1=19.7, index2=5.3, index3=1.6, index4=0.6, "
                    "logLratio1=3.9, logLratio2=0.01, logLratio3=0.2) because ssp_data was not "
                    "provided and no ionspec_* override was passed. For an older / quiescent "
                    "population this will overestimate emission lines. Either (a) pass ssp_data "
                    "at CueBackend construction, or (b) override ionspec_index{1..4} and "
                    "ionspec_logLratio{1..3} explicitly. To suppress: "
                    "warnings.filterwarnings('ignore', category=UserWarning, "
                    "module='tengri.components.nebular.cue')"
                )
                warnings.warn(msg, UserWarning, stacklevel=3)
                this_module._IONSPEC_DEFAULT_WARNED = True

        def _pick(name, explicit, default):
            """Return explicit value, derived value, or default in priority order."""
            if explicit is not None:
                return explicit
            if name in derived:
                return derived[name]
            return default

        _gas_logu = _pick("gas_logu", gas_logu, neb_logU)

        if self.trained_log_u is not None:
            _gas_logu = straight_through_clip(_gas_logu, *self.trained_log_u)

        # Both the HII and the DIG query reach the network through here (#3683).

        _default_gas_logz = neb_logZ_gas - _LOG10_ZSUN if neb_logZ_gas is not None else 0.0
        return dict(
            # Both the HII and the DIG query reach the network through here (#3683).
            gas_logu=_gas_logu,
            gas_logn=gas_logn,
            gas_logz=_pick("gas_logz", gas_logz, _default_gas_logz),
            gas_logno=gas_logno,
            gas_logco=gas_logco,
            gas_logqion=_pick("gas_logqion", gas_logqion, self.default_gas_logqion),
            ionspec_index1=_pick("ionspec_index1", ionspec_index1, 19.7),
            ionspec_index2=_pick("ionspec_index2", ionspec_index2, 5.3),
            ionspec_index3=_pick("ionspec_index3", ionspec_index3, 1.6),
            ionspec_index4=_pick("ionspec_index4", ionspec_index4, 0.6),
            ionspec_logLratio1=_pick("ionspec_logLratio1", ionspec_logLratio1, 3.9),
            ionspec_logLratio2=_pick("ionspec_logLratio2", ionspec_logLratio2, 0.01),
            ionspec_logLratio3=_pick("ionspec_logLratio3", ionspec_logLratio3, 0.2),
        )

    def effective_log_no(self, **kwargs) -> jnp.ndarray:
        """The absolute [N/O] the network is fed for these inputs (#2693).

        Takes the same keyword arguments as the prediction methods and equals
        ``gas_logno`` under ``nitrogen='absolute'``, else ``relation(gas_logz)
        + gas_logno``.
        """
        return _effective_gas_logno(self._resolve_cue_params(**kwargs), self.nitrogen)

    def _forward_lines(
        self,
        p: dict,
        # Bare-call default; every production call site passes this
        # explicitly. Matches ``predict_nebular_line_luminosities``'s own
        # default below.
        cloudyfsps_only=not CUE_FULL_CATALOG_DEFAULT,
        neb_fesc=DEFAULT_NEB_FESC,
        neb_fesc_lya=DEFAULT_NEB_FESC_LYA,
        neb_fdust_frac=DEFAULT_NEB_FDUST_FRAC,
        template_data=None,
    ):
        """Low-level line prediction from resolved param dict."""
        weights = template_data if template_data is not None else self.weights
        wav, lum = self._predict_emulator(p, predict_all_lines, weights)
        # Apply nebular emission scaling from ionizing photon loss.
        # Following CIGALE nebular.py, use the k-factor (Inoue 2011) which
        # accounts for both escape fraction and dust absorption via the
        # recombination coefficient ratio alpha_1 / alpha_B. #2436: the
        # absolute f_dust share is derived from neb_fdust_frac (fraction of
        # the NON-escaping budget) via the one shared lyc_shares helper.
        _, _f_dust, _ = lyc_shares(neb_fesc, neb_fdust_frac)
        k = lyc_dust_escape_factor(neb_fesc, _f_dust)
        lum = lum * k
        # Apply Lyα-specific resonant scattering escape via the shared helper.
        # This multiplies Lyα by neb_fesc_lya after k_factor was already applied.
        lum = apply_lya_escape(lum, wav, neb_fesc_lya)
        if cloudyfsps_only:
            old_idx = weights.line_old_idx
            return wav[old_idx], lum[..., old_idx]
        ext = self._balmer
        if ext is None:
            return wav, lum
        added = lum[..., ext.hbeta_index, None] * jnp.asarray(ext.ratio, dtype=lum.dtype)
        lum_all = jnp.concatenate([lum, added], axis=-1)
        xp = np if isinstance(wav, np.ndarray) else jnp
        wav_all = xp.concatenate([wav, ext.wavelength])
        return wav_all, lum_all

    @property
    def balmer_series_line_names(self) -> tuple[str, ...]:
        """Names (``'H11'``, ...) of the Balmer lines appended to the full catalog."""
        return () if self._balmer is None else self._balmer.names

    def published_line_wavelengths(
        self, *, cloudyfsps_only: bool = not CUE_FULL_CATALOG_DEFAULT
    ) -> np.ndarray:
        """The catalog wavelengths this backend would publish, without a forward pass.

        Parameters
        ----------
        cloudyfsps_only : bool, optional
            Select the legacy 128-line CLOUDY/FSPS-matched subset instead of
            the full ~138-line catalog. Default ``not CUE_FULL_CATALOG_DEFAULT``
            (#2239) -- the full catalog. Every production caller passes this
            explicitly.

        Returns
        -------
        ndarray, shape (n_lines,)
            Rest-frame **vacuum** wavelengths [Angstrom], plain ``numpy``:
            the same array :meth:`_forward_lines` and
            :meth:`predict_nebular_line_luminosities` return and
            ``state.derived["line_waves"]`` holds. The weights file stores
            Cloudy air labels; they are converted once, at load.

        Notes
        -----
        **Trace-safe by construction, not by exception handling**: every
        array read here (``weights.nn_line_wav``, ``weights.batched_sort_idx``,
        ``weights.line_old_idx``) is plain ``numpy``, loaded once from the
        weights file and never a function of any traced parameter, so this
        method never touches a JAX tracer regardless of whether the caller
        sits inside ``jax.jit``/``jax.vmap``. It exists so
        :func:`~tengri.forward.properties.warn_if_lines_are_unavailable` can
        answer "which lines does this backend publish" without running (or
        even having) a ``ForwardState``.

        Reuses the exact index arrays :meth:`_forward_lines` indexes with
        (``batched_sort_idx`` for the runtime sort order, ``line_old_idx``
        for the subset) rather than the raw ``weights.sorted_line_wav`` npz
        field, which can disagree with the runtime order (see
        ``scripts/convert_cue_weights.py`` and #2181) -- the runtime order is
        authoritative, so this method must derive it the same way
        :func:`predict_all_lines` does, not read a second, possibly-stale
        copy.
        """
        weights = self.weights
        wav_sorted = np.asarray(weights.nn_line_wav)[np.asarray(weights.batched_sort_idx)]
        if cloudyfsps_only:
            return wav_sorted[np.asarray(weights.line_old_idx)]
        ext = self._balmer
        if ext is None:
            return wav_sorted
        return np.concatenate([wav_sorted, ext.wavelength])

    def published_line_model_sigma(self, *, cloudyfsps_only: bool) -> np.ndarray | None:
        """Fractional 1-sigma emulator error per published line, without a forward pass.

        Optional generic backend hook: other nebular backends may implement a
        method of this name later, and callers reach it with ``getattr``.

        Parameters
        ----------
        cloudyfsps_only : bool
            Select the legacy 128-line CLOUDY/FSPS-matched subset, as in
            :meth:`published_line_wavelengths`. Pass the same value to both
            methods so the arrays align line by line.

        Returns
        -------
        ndarray, shape (n_lines,), float32, or None
            Dimensionless fractional 1-sigma error on each line, in the same
            order and length as ``published_line_wavelengths(cloudyfsps_only=...)``.
            ``None`` when the weights carry no sigma (a weights file written
            before ``line_emul_sigma_frac`` existed).

        Raises
        ------
        ValueError
            If the stored sigma does not have one entry per sorted line.

        Notes
        -----
        **Trace-safe by construction**: like :meth:`published_line_wavelengths`,
        every array here is plain ``numpy`` loaded from the weights file. The
        stored array is already in the ``sorted_line_wav`` order, which is the
        order :meth:`published_line_wavelengths` returns, so no reordering is
        needed; the 128-line subset indexes it with ``line_old_idx``, the same
        index the wavelengths use.
        """
        weights = self.weights
        if weights.line_emul_sigma_frac is None:
            return None
        sigma = np.asarray(weights.line_emul_sigma_frac, dtype=np.float32)
        if sigma.shape != np.shape(weights.sorted_line_wav):
            raise ValueError(
                f"line_emul_sigma_frac has shape {sigma.shape}, expected "
                f"{np.shape(weights.sorted_line_wav)} (one entry per sorted line)"
            )
        if cloudyfsps_only:
            return sigma[np.asarray(weights.line_old_idx)]
        ext = self._balmer
        if ext is None:
            return sigma
        added = balmer_series_sigma_frac(float(sigma[ext.hbeta_index]), ext.sensitivity)
        return np.concatenate([sigma, added.astype(np.float32)])

    def _predict_emulator(self, p: dict, predictor, weights):
        """Run one emulator predictor on the resolved params, summed over the Cue calls.

        Builds the network inputs from ``p`` and calls ``predictor``. A grouped
        ``ionizing_combine`` gives ``gas_logqion`` a leading group axis: the keys that
        carry it are mapped over, one call per group, and the luminosities are summed
        (exact: a line or continuum value is linear in each group's Q_H). The wavelength
        grid is that of one call.
        """

        def one(q):
            nn_params = _prepare_nn_params(
                *(_param_input(q[k]) for k in IONSPEC_NAMES),
                _param_input(q["gas_logu"]),
                _param_input(q["gas_logn"]),
                _param_input(q["gas_logz"]),
                _effective_gas_logno(q, self.nitrogen),
                _param_input(q["gas_logco"]),
            )
            gas_logq = _logq_from_logu(_param_input(q["gas_logu"]), _param_input(q["gas_logn"]))
            return predictor(nn_params, weights, gas_logq, _param_input(q["gas_logqion"]))

        if jnp.ndim(p["gas_logqion"]) == 0:
            return one(p)
        groups = {k: p[k] for k in (*IONSPEC_NAMES, "gas_logqion")}
        in_axes = {k: (0 if jnp.ndim(v) == 1 else None) for k, v in groups.items()}
        wav, lum = jax.vmap(lambda g: one({**p, **g}), in_axes=(in_axes,))(groups)
        if self.keep_age_axis:
            return wav[0], lum
        return wav[0], lum.sum(axis=0)

    def _forward_continuum(self, p: dict, template_data=None):
        """Low-level continuum prediction from resolved param dict."""
        weights = template_data if template_data is not None else self.weights
        return self._predict_emulator(p, predict_continuum, weights)

    def _compute_weighted_cue_params(
        self,
        ssp_weights: jnp.ndarray,
        ssp_log_ages_yr: jnp.ndarray,
        log_z: float,
        neb_logU: float = DEFAULT_NEB_LOGU,
        neb_logZ_gas: float | None = None,
        gas_logn: float = DEFAULT_GAS_LOGN,
        gas_logno: float = DEFAULT_GAS_LOGNO,
        gas_logco: float = DEFAULT_GAS_LOGCO,
        ssp_lnu_ion: jnp.ndarray | None = None,
        ssp_log_nion: jnp.ndarray | None = None,
        ssp_log_lnu_ion: jnp.ndarray | None = None,
    ) -> dict:
        """Derive Cue parameters from SSP weights, shape clamped to the trained box.

        Runs :meth:`_weighted_cue_params_raw` and moves the seven ionizing-shape
        parameters onto the Cue training range (``ionizing_spectrum._CLIP_RANGES``, the Cue
        reference code's range) with a straight-through clamp, so the
        emulator is never queried outside the range it was trained on. In-range
        values and their gradients pass through bit-identically; out of range the
        value is the bound and the gradient is the identity (not zeroed).

        ``neb_logU``, ``gas_logn``, ``gas_logno`` and ``gas_logco`` pass through to the
        returned dict unchanged (``gas_logu`` is ``neb_logU``); the SSP-derived
        quantities and the other parameters are those of :meth:`_weighted_cue_params_raw`.
        """
        out = self._weighted_cue_params_raw(
            ssp_weights,
            ssp_log_ages_yr,
            log_z,
            neb_logZ_gas=neb_logZ_gas,
            ssp_lnu_ion=ssp_lnu_ion,
            ssp_log_nion=ssp_log_nion,
            ssp_log_lnu_ion=ssp_log_lnu_ion,
        )
        gas = dict(gas_logu=neb_logU, gas_logn=gas_logn, gas_logno=gas_logno, gas_logco=gas_logco)
        # Stacked on the last axis: (7,) for the composite, (n_group, 7) for grouped modes.
        raw7 = jnp.stack([out[k] for k in IONSPEC_NAMES], axis=-1)
        i7 = clamp_ionspec_straight_through(raw7)
        share = _qh_weighted_share(out["gas_logqion"], jnp.any(i7 != raw7, axis=-1))
        return {
            **gas,
            **out,
            **{k: i7[..., j] for j, k in enumerate(IONSPEC_NAMES)},
            "cue_clamped_qh_share": share,
        }

    def _weighted_cue_params_raw(
        self,
        ssp_weights: jnp.ndarray,
        ssp_log_ages_yr: jnp.ndarray,
        log_z: float,
        neb_logZ_gas: float | None = None,
        ssp_lnu_ion: jnp.ndarray | None = None,
        ssp_log_nion: jnp.ndarray | None = None,
        ssp_log_lnu_ion: jnp.ndarray | None = None,
    ) -> dict:
        """Derive Cue parameters from SSP weights.

        Each group of counted SSP ages gets its ionizing shape and its Q_H from the
        stellar ionizing cube (:meth:`_cube_ionizing_params`), so both follow the
        population's metallicity history. An explicit ``ionspec_*`` is applied by the
        caller on top of this shape and does not change the Q_H.

        Parameters
        ----------
        ssp_weights : array (n_age,)
            CSP mass weights (Msun per age bin).
        ssp_log_ages_yr : array (n_age,)
            log10(age/yr) of SSP age bins.
        log_z : float
            Stellar metallicity log10(Z) (absolute).
        neb_logZ_gas : float or None
            Gas metallicity log10(Z) (absolute). None = tie to stellar.
        ssp_lnu_ion : array, shape (n_age, n_ion), or None
            The stellar component's per-age ionizing spectrum (``lnu_age_ion``):
            age-weighted, on the SSP grid's ionizing prefix.
        ssp_log_nion : scalar or None
            The stellar component's published log10(Q_H) (``log_nion``) of the same
            population. Required with ``ssp_lnu_ion``.
        ssp_log_lnu_ion : array, shape (n_age, n_ion), or None
            ``log10(ssp_lnu_ion)`` [dex] with a derivative float32 can hold
            (``log_lnu_age_ion``). None differentiates the cube itself.

        Returns
        -------
        dict
            Ready-to-use kwargs for the low-level Cue predict methods.

        """
        if self._ionspec_table is None:
            raise RuntimeError(
                "CueBackend requires ssp_data at init for the high-level "
                "interface.  Pass ssp_data= to the constructor."
            )

        # Which age bins count: all of them by default, those up to ``lyc_max_age_yr``
        # otherwise (1e8 yr is the former 100 Myr cut, the same comparison as before).
        if self._lyc_max_log_age is None:
            counted_mask = jnp.ones(ssp_log_ages_yr.shape, dtype=bool)  # (n_age,) bool
        else:
            counted_mask = ssp_log_ages_yr <= self._lyc_max_log_age
        gas_logz = neb_logZ_gas if neb_logZ_gas is not None else log_z

        if ssp_lnu_ion is None:
            raise ValueError(_NEEDS_LNU_AGE_ION)
        if ssp_log_nion is None:
            raise ValueError(_NEEDS_LOG_NION)
        return self._cube_ionizing_params(
            counted_mask, ssp_lnu_ion, ssp_log_nion, ssp_log_ages_yr, gas_logz, ssp_log_lnu_ion
        )

    def _cube_ionizing_params(
        self,
        counted_mask,
        ssp_lnu_ion,
        ssp_log_nion,
        ssp_log_ages_yr,
        gas_logz_abs,
        ssp_log_lnu_ion=None,
    ) -> dict:
        """Per-group Q_H and ionizing shape from the stellar ionizing cube.

        A group is a set of counted SSP ages: all of them (``composite``, one group), the
        ages below and above ``YOUNG_OLD_AGE_YR`` (``young_old``), or each age (``per_age``).
        Its spectrum is the sum of its cube rows (the cube carries the age weights and the
        metallicity history). Its shape is the four-segment fit of that spectrum. Its Q_H
        is its share of the stellar total, ``log_nion + I(group) - I(all rows)``, with I the
        stellar Q_H integral. A group with no ionizing photon gets Q_H -99, so its shape
        (fitted to a zero spectrum, finite) carries no weight.

        Returns
        -------
        dict
            ``gas_logz`` and Cue's ionizing parameters: scalars for ``composite``, with a
            leading group axis otherwise.
        """
        from tengri.components.nebular.ionizing_fit import compiled_fit, fit_ionizing_shape
        from tengri.components.nebular.ionizing_spectrum import SEGMENT_EDGES
        from tengri.utils.scale import log10_magnitude, log10_weighted_sum, with_tangent_of

        cube = self._checked_ionizing_cube(ssp_lnu_ion)
        n_age, n_ion = cube.shape
        if self.ionizing_combine == "composite":
            members = counted_mask[None, :]
        elif self.ionizing_combine == "per_age":
            members = jnp.eye(n_age, dtype=bool) & counted_mask[None, :]
        else:
            young = ssp_log_ages_yr < np.log10(YOUNG_OLD_AGE_YR)
            members = jnp.stack([counted_mask & young, counted_mask & ~young])
        spec = members.astype(cube.dtype) @ cube  # (n_group, n_ion)
        wave_ion = jnp.asarray(self._ssp_wave_host[:n_ion])
        if self.ionizing_combine == "per_age":
            logq = jnp.where(counted_mask, per_age_log_qion(cube, wave_ion, ssp_log_nion), -99.0)
        else:
            logq = _log_qion_of_groups(spec, jnp.sum(cube, axis=0), wave_ion, ssp_log_nion)
        layout, _ = compiled_fit(self._ssp_wave_host[:n_ion], np.asarray(SEGMENT_EDGES))
        log_spec = log10_magnitude(spec)
        if ssp_log_lnu_ion is not None:
            # Same value; the derivative of the log of a cell near 1e-38 overflows float32 (#1388).
            if self.ionizing_combine == "per_age":
                carrier = jnp.where(counted_mask[:, None], ssp_log_lnu_ion, -jnp.inf)
            else:
                weights = members[:, :, None].astype(cube.dtype)
                carrier = log10_weighted_sum(ssp_log_lnu_ion[None], weights, axis=1)
            log_spec = with_tangent_of(log_spec, carrier)
        shape = jax.vmap(lambda s: fit_ionizing_shape(s, layout).i7)(log_spec)
        if self.ionizing_combine == "composite":
            logq, shape = logq[0], shape[0]
        return dict(
            gas_logz=gas_logz_abs - _LOG10_ZSUN,
            gas_logqion=logq,
            ionspec_index1=shape[..., 0],
            ionspec_index2=shape[..., 1],
            ionspec_index3=shape[..., 2],
            ionspec_index4=shape[..., 3],
            ionspec_logLratio1=shape[..., 4],
            ionspec_logLratio2=shape[..., 5],
            ionspec_logLratio3=shape[..., 6],
        )

    def _checked_ionizing_cube(self, ssp_lnu_ion) -> jnp.ndarray:
        """The stellar ionizing cube, checked to be one row per SSP age on this grid's prefix.

        Raises
        ------
        ValueError
            When the shape is not ``(n_age, n_ion)`` for this backend's SSP grid.
        """
        from tengri.components.lyc import LYMAN_LIMIT_AA

        cube = jnp.asarray(ssp_lnu_ion)
        # The stellar slice is the prefix of the SSP grid below 2 x the Lyman limit
        # (stellar component, ``n_ion_bins``); the shapes are static, so this holds
        # under jit and catches a cube from another grid.
        n_ion_grid = int(np.count_nonzero(self._ssp_wave_host < 2.0 * LYMAN_LIMIT_AA))
        n_age_grid = int(np.asarray(self._ssp_log_age_yr).shape[0])
        if cube.ndim != 2 or cube.shape != (n_age_grid, n_ion_grid):
            raise ValueError(
                f"ssp_lnu_ion has shape {tuple(cube.shape)}; this backend's SSP grid "
                f"gives ({n_age_grid}, {n_ion_grid}) (age bins, ionizing pixels). The "
                "per-age ionizing spectrum must come from the SSP grid the backend was "
                "built with."
            )
        return cube

    def predict_nebular_line_luminosities(
        self,
        ssp_weights: jnp.ndarray | None = None,
        ssp_lnu_ion: jnp.ndarray | None = None,
        ssp_log_nion: jnp.ndarray | None = None,
        ssp_log_lnu_ion: jnp.ndarray | None = None,
        ssp_log_ages_yr: jnp.ndarray | None = None,
        log_z: float | None = None,
        neb_logU: float = DEFAULT_NEB_LOGU,
        neb_logZ_gas: float | None = None,
        neb_fesc: float = DEFAULT_NEB_FESC,
        neb_fesc_lya: float = DEFAULT_NEB_FESC_LYA,
        neb_fdust_frac: float = DEFAULT_NEB_FDUST_FRAC,
        cloudyfsps_only: bool = not CUE_FULL_CATALOG_DEFAULT,
        # Cue-specific overrides (bypass SSP-derived params)
        gas_logu: float | None = None,
        gas_logn: float = DEFAULT_GAS_LOGN,
        gas_logz: float | None = None,
        gas_logno: float = DEFAULT_GAS_LOGNO,
        gas_logco: float = DEFAULT_GAS_LOGCO,
        gas_logqion: float | None = None,
        ionspec_index1: float | None = None,
        ionspec_index2: float | None = None,
        ionspec_index3: float | None = None,
        ionspec_index4: float | None = None,
        ionspec_logLratio1: float | None = None,
        ionspec_logLratio2: float | None = None,
        ionspec_logLratio3: float | None = None,
        template_data: Any | None = None,
        **_kwargs,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Predict emission line luminosities [Lsun].

        Supports two calling conventions:

        1. **High-level** (CloudyGridBackend-compatible): pass
           ``ssp_weights``, ``ssp_log_ages_yr``, ``log_z``.
           Q_H and ionizing spectrum are derived from the SSP.
        2. **Low-level** (direct Cue params): pass ``gas_logu``,
           ``gas_logz``, ``gas_logqion``, ``ionspec_*`` explicitly.

        Parameters
        ----------
        ssp_weights : array or None
            CSP mass weights.  If provided, activates high-level mode.
        ssp_lnu_ion : array, shape (n_age, n_ion), or None
            The stellar component's per-age ionizing spectrum (``lnu_age_ion``);
            its age sum is the spectrum whose four-segment fit sets the shape.
            Required with ``ssp_weights`` unless the shape is given as ionspec_*.
        ssp_log_lnu_ion : array, shape (n_age, n_ion), or None
            ``log10(ssp_lnu_ion)`` [dex] as the stellar component publishes it
            (``log_lnu_age_ion``). Same values; it carries the shape's float32 derivative.
        ssp_log_ages_yr : array or None
            log10(age/yr) of SSP age bins.
        log_z : float or None
            Stellar metallicity log10(Z) (absolute).
        neb_logU : float
            Ionization parameter log10(U). Default -3.0.
        neb_logZ_gas : float or None
            Gas metallicity log10(Z) (absolute). None = tie to stellar.
        neb_fesc : float
            Escape fraction [0, 1].
        neb_fesc_lya : float
            Ly-alpha escape fraction [0, 1].
        neb_fdust_frac : float
            Fraction of the non-escaping ionizing budget (1 - neb_fesc)
            absorbed by dust in HII regions [0, 1] (#2436).
        cloudyfsps_only : bool
            If True, return only the 128 legacy CLOUDY/FSPS-matched lines
            (kept for cross-code comparisons). Default
            ``not CUE_FULL_CATALOG_DEFAULT`` (#2239): returns the full
            ~138-line Cue-trained catalog.
        gas_logu, gas_logn, gas_logz, gas_logno, gas_logco : float
            Cue gas params (low-level). Override high-level derivation.
        gas_logqion : float or None
            log10(Q_H) total. Override high-level derivation.
        ionspec_* : float or None
            Ionizing spectrum shape. Override high-level derivation.

        Returns
        -------
        wavelengths : ndarray, shape (n_lines,)
            Emission line wavelengths (vacuum) [Angstrom].
        luminosities : ndarray, shape (n_lines,)
            Emission line luminosities **[Lsun]**, matching CloudyGrid, CB19 and
            MappingsPhoto. :class:`~tengri.components.nebular.component.NebularSEDComponent`
            applies the single ``* L_sun`` before publishing
            ``state.derived["line_lums"]`` in erg/s.

        Notes
        -----
        **JIT-compatible**: yes, all operations use ``jnp`` primitives.

        **Units (#1559)**: this returned [erg/s] until 2026-08, alone among the
        four backends, while the component applied no conversion to any of them.
        Cue therefore came out right and the other three came out a factor
        ``L_sun = 3.839e33`` too faint. Both halves are fixed together: the
        conversion is now the component's, once, for everyone.

        **float32**: [Lsun] peaks around 1e22 here against a 3.4e38 ceiling, so
        this return is representable. Only the erg/s form the component
        publishes is not: which is why it also publishes ``log_line_lums``,
        derived at that seam from this value.

        **High-level mode**: When ``ssp_weights``, ``ssp_log_ages_yr``,
        and ``log_z`` are provided, Q_H and ionizing spectrum parameters
        are interpolated from precomputed SSP tables (or computed on-the-fly
        if precomputation was not requested). This mode is compatible with
        the CloudyGridBackend interface.

        **Low-level mode**: When ``gas_logu``, ``gas_logqion``, and
        ``ionspec_*`` are specified explicitly, they take precedence
        over SSP-derived values. Useful for direct parameter fitting.

        **Escape fraction**: When ``neb_fesc > 0`` or ``neb_fesc_lya < 1``,
        line luminosities are suppressed proportionally. This approximation
        assumes optically thin escape (energy-conserving).

        """
        p = self._resolve_cue_params(
            ssp_weights=ssp_weights,
            ssp_lnu_ion=ssp_lnu_ion,
            ssp_log_nion=ssp_log_nion,
            ssp_log_lnu_ion=ssp_log_lnu_ion,
            ssp_log_ages_yr=ssp_log_ages_yr,
            log_z=log_z,
            neb_logU=neb_logU,
            neb_logZ_gas=neb_logZ_gas,
            gas_logu=gas_logu,
            gas_logn=gas_logn,
            gas_logz=gas_logz,
            gas_logno=gas_logno,
            gas_logco=gas_logco,
            gas_logqion=gas_logqion,
            ionspec_index1=ionspec_index1,
            ionspec_index2=ionspec_index2,
            ionspec_index3=ionspec_index3,
            ionspec_index4=ionspec_index4,
            ionspec_logLratio1=ionspec_logLratio1,
            ionspec_logLratio2=ionspec_logLratio2,
            ionspec_logLratio3=ionspec_logLratio3,
        )
        wav, lum = self._forward_lines(
            p,
            cloudyfsps_only=cloudyfsps_only,
            neb_fesc=neb_fesc,
            neb_fesc_lya=neb_fesc_lya,
            neb_fdust_frac=neb_fdust_frac,
            template_data=template_data,
        )
        return wav, lum

    def predict_nebular_continuum(
        self,
        ssp_weights: jnp.ndarray | None = None,
        ssp_lnu_ion: jnp.ndarray | None = None,
        ssp_log_nion: jnp.ndarray | None = None,
        ssp_log_lnu_ion: jnp.ndarray | None = None,
        ssp_log_ages_yr: jnp.ndarray | None = None,
        log_z: float | None = None,
        neb_logU: float = DEFAULT_NEB_LOGU,
        neb_logZ_gas: float | None = None,
        neb_fesc: float = DEFAULT_NEB_FESC,
        neb_fdust_frac: float = DEFAULT_NEB_FDUST_FRAC,
        gas_logu: float | None = None,
        gas_logn: float = DEFAULT_GAS_LOGN,
        gas_logz: float | None = None,
        gas_logno: float = DEFAULT_GAS_LOGNO,
        gas_logco: float = DEFAULT_GAS_LOGCO,
        gas_logqion: float | None = None,
        ionspec_index1: float | None = None,
        ionspec_index2: float | None = None,
        ionspec_index3: float | None = None,
        ionspec_index4: float | None = None,
        ionspec_logLratio1: float | None = None,
        ionspec_logLratio2: float | None = None,
        ionspec_logLratio3: float | None = None,
        **_kwargs,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Predict nebular continuum SED.

        Supports the same high-level and low-level calling conventions
        as predict_nebular_line_luminosities. Returns the nebular continuum
        spectrum on the Cue native wavelength grid (ending at 1e8 Å); for
        interpolation onto an arbitrary model grid that may extend further,
        use ``predict_nebular_sed`` with ``ssp_wave`` argument, which continues
        the continuum as an optically thin free-free tail (#2346).

        Parameters
        ----------
        ssp_weights : array or None
            CSP mass weights. If provided, activates high-level mode.
        ssp_lnu_ion : array, shape (n_age, n_ion), or None
            The stellar component's per-age ionizing spectrum (``lnu_age_ion``);
            its age sum is the spectrum whose four-segment fit sets the shape.
            Required with ``ssp_weights`` unless the shape is given as ionspec_*.
        ssp_log_lnu_ion : array, shape (n_age, n_ion), or None
            ``log10(ssp_lnu_ion)`` [dex] as the stellar component publishes it
            (``log_lnu_age_ion``). Same values; it carries the shape's float32 derivative.
        ssp_log_ages_yr : array or None
            log10(age/yr) of SSP age bins.
        log_z : float or None
            Stellar metallicity log10(Z) (absolute).
        neb_logU : float
            Ionization parameter log10(U). Default -3.0.
        neb_logZ_gas : float or None
            Gas metallicity log10(Z) (absolute). None = tie to stellar.
        neb_fesc : float
            Escape fraction [0, 1]. Suppresses continuum luminosity.
        neb_fdust_frac : float
            Fraction of the non-escaping ionizing budget (1 - neb_fesc)
            absorbed by dust in HII regions [0, 1] (#2436).
        gas_logu, gas_logn, gas_logz, gas_logno, gas_logco : float
            Cue gas params (low-level). Override high-level derivation.
        gas_logqion : float or None
            log10(Q_H) total. Override high-level derivation.
        ionspec_* : float or None
            Ionizing spectrum shape. Override high-level derivation.

        Returns
        -------
        wavelength : ndarray, shape (n_wave,)
            Wavelength grid (sorted, native Cue grid to 1e8 Å) [Angstrom].
        luminosity : ndarray, shape (n_wave,)
            Nebular continuum [Lsun/Hz].

        Notes
        -----
        **JIT-compatible**: yes, all operations use ``jnp`` primitives.

        **Wavelength grid**: Returns the Cue native grid (fixed for all calls,
        ending at 1e8 Å). For interpolation to an arbitrary wavelength grid,
        use ``predict_nebular_sed`` with ``ssp_wave`` argument.

        **Escape fraction**: When ``neb_fesc > 0``, ionizing photons escape
        without photoionizing nebular gas. The continuum is suppressed by the
        CIGALE ionizing-budget k-factor
        ``tengri.components.nebular._recombination_coeffs.lyc_dust_escape_factor``
        ``(f_esc, f_dust)``, with the absolute shares derived from
        ``(neb_fesc, neb_fdust_frac)`` via ``lyc_shares`` (#2436), which → 0
        as ``f_esc + f_dust → 1`` (no surviving nebular emission when all
        ionizing photons are lost).

        """
        p = self._resolve_cue_params(
            ssp_weights=ssp_weights,
            ssp_lnu_ion=ssp_lnu_ion,
            ssp_log_nion=ssp_log_nion,
            ssp_log_lnu_ion=ssp_log_lnu_ion,
            ssp_log_ages_yr=ssp_log_ages_yr,
            log_z=log_z,
            neb_logU=neb_logU,
            neb_logZ_gas=neb_logZ_gas,
            gas_logu=gas_logu,
            gas_logn=gas_logn,
            gas_logz=gas_logz,
            gas_logno=gas_logno,
            gas_logco=gas_logco,
            gas_logqion=gas_logqion,
            ionspec_index1=ionspec_index1,
            ionspec_index2=ionspec_index2,
            ionspec_index3=ionspec_index3,
            ionspec_index4=ionspec_index4,
            ionspec_logLratio1=ionspec_logLratio1,
            ionspec_logLratio2=ionspec_logLratio2,
            ionspec_logLratio3=ionspec_logLratio3,
        )
        cont_wav, cont_lum = self._forward_continuum(p)
        # Apply CIGALE nebular emission scaling factor (k) accounting for both
        # ionizing photon escape (neb_fesc) and dust absorption (the absolute
        # f_dust share, #2436: lyc_shares(neb_fesc, neb_fdust_frac)[1]).
        # The k-factor applies the recombination coefficient ratio (alpha_1/alpha_B).
        _, _f_dust, _ = lyc_shares(neb_fesc, neb_fdust_frac)
        k = lyc_dust_escape_factor(neb_fesc, _f_dust)
        return cont_wav, cont_lum * k

    def predict_nebular_sed(
        self,
        ssp_wave: jnp.ndarray | None = None,
        ssp_weights: jnp.ndarray | None = None,
        ssp_lnu_ion: jnp.ndarray | None = None,
        ssp_log_nion: jnp.ndarray | None = None,
        ssp_log_lnu_ion: jnp.ndarray | None = None,
        ssp_log_ages_yr: jnp.ndarray | None = None,
        log_z: float | None = None,
        neb_logU: float = DEFAULT_NEB_LOGU,
        neb_logZ_gas: float | None = None,
        neb_fesc: float = DEFAULT_NEB_FESC,
        neb_fesc_lya: float = DEFAULT_NEB_FESC_LYA,
        neb_fdust_frac: float = DEFAULT_NEB_FDUST_FRAC,
        line_sigma_kms: float = 0.0,
        template_data: Any | None = None,
        *,
        _fixed_line_cells=None,
        _lines_sink: list | None = None,
        sed_unit_log10: float = 0.0,
        **neb_params,
    ) -> jnp.ndarray:
        """Predict total nebular emission on an arbitrary wavelength grid.

        Supports the same high-level interface as CloudyGridBackend:
        pass ``ssp_weights``, ``ssp_log_ages_yr``, ``log_z`` and the
        mass-weighted Q_H and ionizing spectrum are derived internally.

        Parameters
        ----------
        ssp_wave : array, shape (n_wave,)
            Output wavelength grid in Angstrom.
        ssp_weights : array or None
            CSP mass weights.  Activates high-level mode.
        ssp_lnu_ion : array, shape (n_age, n_ion), or None
            The stellar component's per-age ionizing spectrum (``lnu_age_ion``);
            its age sum is the spectrum whose four-segment fit sets the shape.
            Required with ``ssp_weights`` unless the shape is given as ionspec_*.
        ssp_log_lnu_ion : array, shape (n_age, n_ion), or None
            ``log10(ssp_lnu_ion)`` [dex] as the stellar component publishes it
            (``log_lnu_age_ion``). Same values; it carries the shape's float32 derivative.
        ssp_log_ages_yr : array or None
            log10(age/yr) of SSP age bins.
        log_z : float or None
            Stellar metallicity log10(Z) (absolute).
        neb_logU : float
            Ionization parameter.
        neb_logZ_gas : float or None
            Gas metallicity log10(Z) (absolute). None = tie to stellar.
        neb_fesc, neb_fesc_lya : float
            Escape fractions [dimensionless, in [0, 1]].
        neb_fdust_frac : float
            Fraction of the non-escaping ionizing budget (1 - neb_fesc)
            absorbed by dust in HII regions [dimensionless, in [0, 1]]
            (#2436). Reduces nebular emission via the CIGALE k-factor
            (Inoue 2011), applied to the absolute f_dust share
            ``lyc_shares(neb_fesc, neb_fdust_frac)[1]``.
        template_data : Any | None, optional
            Cue weights object. When provided, overrides ``self.weights``
            for JIT purposes (threading as a runtime parameter instead of
            closure-capturing). Default ``None`` uses ``self.weights``.
        **neb_params
            Additional Cue-specific overrides (gas_logn, gas_logno, etc.).

        Returns
        -------
        ndarray, shape (n_wave,)
            Total nebular SED in erg/s/Hz on the user-provided wavelength grid
            [erg/s/Hz].

        Notes
        -----
        **JIT-compatible**: yes, all operations use ``jnp`` primitives.

        **Line+Continuum**: This method computes both lines (via
        ``predict_nebular_line_luminosities``) and continuum (via
        ``predict_nebular_continuum``), then combines them on the user
        wavelength grid. For efficiency, parameters are resolved once and
        reused for both predictions (avoiding double computation).

        **Line profiles**: Emission lines are Gaussians of velocity width
        ``line_sigma_kms`` integrated over the grid cells (width 0 puts a line in its cell).

        **Ionizing photon loss**: Controlled via ``neb_fesc`` (escape fraction)
        and ``neb_fdust_frac`` (fraction of the non-escaping budget dust
        absorbs, #2436). Both reduce nebular emission (lines + continuum) via
        the CIGALE k-factor (Inoue 2011), accounting for the recombination
        coefficient ratio (alpha_1 / alpha_B).
        ``neb_fesc_lya`` applies additional Ly-alpha-specific scaling.

        """
        # One split (lines + continuum from the same resolved params, so no double
        # computation), then the lines are rendered onto the grid and added. The
        # split is the single source of the SED's two halves: the fast nebular grid
        # tabulates them separately from :meth:`predict_nebular_split`.
        cont_lsun, line_wav, line_lum = self.predict_nebular_split(
            ssp_wave=ssp_wave,
            ssp_weights=ssp_weights,
            ssp_lnu_ion=ssp_lnu_ion,
            ssp_log_nion=ssp_log_nion,
            ssp_log_lnu_ion=ssp_log_lnu_ion,
            ssp_log_ages_yr=ssp_log_ages_yr,
            log_z=log_z,
            neb_logU=neb_logU,
            neb_logZ_gas=neb_logZ_gas,
            neb_fesc=neb_fesc,
            neb_fesc_lya=neb_fesc_lya,
            neb_fdust_frac=neb_fdust_frac,
            template_data=template_data,
            **neb_params,
        )

        # Add emission lines via the shared renderer: Gaussians of the
        # lines' velocity widths integrated over the grid cells (a width of 0 is a delta).
        lines_lsun = render_nebular_lines(
            line_wav, line_lum, ssp_wave, line_sigma_kms, _fixed_cells=_fixed_line_cells
        )
        if _lines_sink is not None:
            # Trace-time hand-off of the rendered lines (waves, [Lsun], their deposit on the
            # grid) to the caller, so the exact band projection reads the lines this SED holds
            # without a second forward or render.
            _lines_sink.append((line_wav, line_lum, lines_lsun))
        neb_sed = cont_lsun + lines_lsun

        # Convert from internal Lsun/Hz to erg/s/Hz (to erg/s/Hz / U when the float32 SED unit
        # is active, #1388: an exact power of two, so float64 with unit 0.0 is unchanged).
        return neb_sed * (_LSUN_ERG / 2.0**100 if sed_unit_log10 != 0.0 else _LSUN_ERG)

    def predict_nebular_split(
        self,
        ssp_wave: jnp.ndarray | None = None,
        ssp_weights: jnp.ndarray | None = None,
        ssp_lnu_ion: jnp.ndarray | None = None,
        ssp_log_nion: jnp.ndarray | None = None,
        ssp_log_lnu_ion: jnp.ndarray | None = None,
        ssp_log_ages_yr: jnp.ndarray | None = None,
        log_z: float | None = None,
        neb_logU: float = DEFAULT_NEB_LOGU,
        neb_logZ_gas: float | None = None,
        neb_fesc: float = DEFAULT_NEB_FESC,
        neb_fesc_lya: float = DEFAULT_NEB_FESC_LYA,
        neb_fdust_frac: float = DEFAULT_NEB_FDUST_FRAC,
        template_data: Any | None = None,
        **neb_params,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        r"""The two halves of :meth:`predict_nebular_sed`: continuum and line catalog.

        The nebular SED is exactly

        .. math::

            L_\nu(\lambda) = \mathrm{cont}(\lambda) +
            \sum_l L_l\,\phi_l(\lambda),

        where ``cont`` is the emulator continuum linearly interpolated onto
        ``ssp_wave`` (free-free tail past the last node) and :math:`\phi_l` the
        unit-area line profile that :func:`render_nebular_lines` places at the
        line's wavelength. Both halves are linear in :math:`Q_H`.
        :meth:`predict_nebular_sed` is built from this method, so the two cannot
        drift; the fast nebular grid tabulates the halves separately because a
        line moves through a bandpass as :math:`(1+z)\lambda_0` while the
        continuum is a smooth function of :math:`z` (the halves need different
        redshift treatments).

        Parameters
        ----------
        ssp_wave : array_like, shape (n_wave,)
            Output wavelength grid [Angstrom].
        ssp_weights, ssp_log_ages_yr, log_z, neb_logU, neb_logZ_gas
            As :meth:`predict_nebular_sed`.
        neb_fesc, neb_fesc_lya, neb_fdust_frac : float
            Escape / dust-absorption fractions [dimensionless, in [0, 1]]. The
            CIGALE k-factor is applied to both halves; ``neb_fesc_lya`` to the
            Lyman-alpha line only.
        template_data : Any or None
            Cue weights threaded as a JIT argument (default ``self.weights``).
        **neb_params
            Cue-specific overrides (``gas_logn``, ``ionspec_*``, ...).

        Returns
        -------
        cont : ndarray, shape (n_wave,)
            Continuum on ``ssp_wave`` [Lsun/Hz].
        line_wav : ndarray, shape (n_lines,)
            Line centers **as the SED renders them** [Angstrom, vacuum]: the
            network wavelengths converted from the file's air labels at load,
            identical to the published catalog.
        line_lum : ndarray, shape (n_lines,)
            Integrated line luminosities [Lsun] (k-factor and Lyman-alpha escape
            applied), all ~138 catalog lines.

        Notes
        -----
        **JIT-compatible**: yes; ``jnp`` primitives only.
        """
        # Resolve params once (avoids double computation for lines + continuum)
        p = self._resolve_cue_params(
            ssp_weights=ssp_weights,
            ssp_lnu_ion=ssp_lnu_ion,
            ssp_log_nion=ssp_log_nion,
            ssp_log_lnu_ion=ssp_log_lnu_ion,
            ssp_log_ages_yr=ssp_log_ages_yr,
            log_z=log_z,
            neb_logU=neb_logU,
            neb_logZ_gas=neb_logZ_gas,
            **neb_params,
        )

        # Lines (all 138 for SED construction)
        line_wav, line_lum = self._forward_lines(
            p,
            cloudyfsps_only=False,
            neb_fesc=neb_fesc,
            neb_fesc_lya=neb_fesc_lya,
            neb_fdust_frac=neb_fdust_frac,
            template_data=template_data,
        )

        # Continuum (same resolved params: no double computation)
        cont_wav, cont_lum = self._forward_continuum(p, template_data=template_data)
        # Apply CIGALE nebular emission scaling factor (k) accounting for both
        # ionizing photon escape (neb_fesc) and dust absorption (the absolute
        # f_dust share, #2436: lyc_shares(neb_fesc, neb_fdust_frac)[1]).
        # The k-factor applies to both continuum and lines per CIGALE nebular.py.
        _, _f_dust, _ = lyc_shares(neb_fesc, neb_fdust_frac)
        k = lyc_dust_escape_factor(neb_fesc, _f_dust)
        cont_lum = cont_lum * k

        # Interpolate continuum onto SSP grid; past the emulator's last node (1e8 Å)
        # continue as optically thin free-free (#2346).
        cont = interp_continuum_with_freefree_tail(ssp_wave, cont_wav, cont_lum)
        return cont, line_wav, line_lum

    def cache_key(self) -> tuple:
        """Return a hashable cache key for this backend's structure.

        Returns
        -------
        tuple
            Cache key derived from the loaded network weights and identity
            flags. Sort indices and SSP-derived precompute tables are
            excluded: both are deterministic functions of ``weights`` and of
            ``ssp_data`` (content-keyed here and at the model level,
            respectively), so recomputing from the same inputs reproduces
            them exactly.
        """
        return derive_key(self, _CUE_BACKEND_CACHE_KEY_POLICY)


_CUE_BACKEND_CACHE_KEY_POLICY: KeyPolicy = {
    "name": content("backend identity string"),
    "has_free_params": content("whether ionization params are fittable"),
    "has_continuum": content("whether the backend publishes a continuum"),
    "weights": content(
        "trained Speculator network weights define the emitted nebular lines + continuum"
    ),
    "default_gas_logqion": content("default ionizing-photon normalization"),
    "nitrogen": content("meaning of gas_logno (absolute [N/O] or offset from a relation)"),
    "lyc_max_age_yr": content("oldest stellar age whose ionizing photons are counted"),
    "ionizing_combine": content(
        "how the counted ages are grouped into Cue calls (per_age, young_old, composite)"
    ),
    "balmer_series_n_max": content("highest Balmer level appended to the full line catalog"),
    "keep_age_axis": exclude("build-only, never set at run time"),
    "_balmer": exclude(
        "static arrays derived from weights and balmer_series_n_max, both content-keyed"
    ),
    "_lyc_max_log_age": exclude("log10 of lyc_max_age_yr, which is already content-keyed"),
    "_line_sort_idx": exclude("argsort of weights.nn_line_wav; weights is already content-keyed"),
    "_ionspec_table": exclude(
        "precomputed from ssp_data (content-keyed at the model level); "
        "deterministic function of an already-keyed input"
    ),
    "_logqion_table": exclude(
        "precomputed from ssp_data (content-keyed at the model level); "
        "deterministic function of an already-keyed input"
    ),
    "_ssp_lgmet": exclude("stashed ssp_data.ssp_lgmet, already content-keyed at the model level"),
    "_ssp_wave_host": exclude(
        "stashed ssp_data.ssp_wave (host copy for the ionizing-fit layout), already "
        "content-keyed at the model level"
    ),
    "_alpha_fe_table_node": exclude(
        "[alpha/Fe] node the ionizing tables were fitted at, set from ssp_data (content-keyed "
        "at the model level); deterministic function of an already-keyed input"
    ),
    "_ssp_log_age_yr": exclude(
        "stashed ssp_data age grid, already content-keyed at the model level"
    ),
}


# ── JIT-compiled pure-functional API (for use in inference loops) ─


@jax.jit
def predict_lines_jit(
    nn_params_12: jnp.ndarray,
    weights: CueWeights,
    gas_logq: jnp.ndarray,
    gas_logqion: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """JIT-compiled emission line prediction (functional API).

    Wrapper around predict_all_lines with @jax.jit decorator for use in
    inference loops and differentiable workflows.

    Parameters
    ----------
    nn_params_12 : array, shape (12,)
        NN-ready parameters (already converted via _prepare_nn_params).
    weights : CueWeights
        Pre-loaded weights (treated static by JIT via pytree).
    gas_logq : scalar
        log10(Q) ionizing photon rate normalization.
    gas_logqion : scalar
        log10(Q_H) total ionizing photon rate.

    Returns
    -------
    wavelengths : array, shape (n_lines,)
        Line wavelengths [Angstrom].
    luminosities : array, shape (n_lines,)
        Line luminosities [Lsun].

    Notes
    -----
    **JIT-compatible**: yes, decorated with @jax.jit.

    """
    return predict_all_lines(nn_params_12, weights, gas_logq, gas_logqion)


@jax.jit
def predict_continuum_jit(
    nn_params_12: jnp.ndarray,
    weights: CueWeights,
    gas_logq: jnp.ndarray,
    gas_logqion: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """JIT-compiled nebular continuum prediction (functional API).

    Wrapper around predict_continuum with @jax.jit decorator for use in
    inference loops and differentiable workflows.

    Parameters
    ----------
    nn_params_12 : array, shape (12,)
        NN-ready parameters (already converted via _prepare_nn_params).
    weights : CueWeights
        Pre-loaded weights (treated static by JIT via pytree).
    gas_logq : scalar
        log10(Q) ionizing photon rate normalization.
    gas_logqion : scalar
        log10(Q_H) total ionizing photon rate.

    Returns
    -------
    wavelength : array, shape (n_wave,)
        Wavelength grid [Angstrom].
    luminosity : array, shape (n_wave,)
        Nebular continuum [erg/s/Hz].

    Notes
    -----
    **JIT-compatible**: yes, decorated with @jax.jit.

    """
    return predict_continuum(nn_params_12, weights, gas_logq, gas_logqion)


# ── JAX pytree registration for CueWeights (enables JIT with string fields)


def _qh_weighted_share(logq, moved):
    """Q_H-weighted share of the groups flagged in ``moved``; 0 when no group has photons.

    Weights are ``10**(logq - max)``, so float32 cannot overflow (#1206); a group at -99
    (no ionizing photon) has no weight.
    """
    live = logq > -99.0
    q = jnp.where(live, 10.0 ** (logq - jnp.max(logq)), 0.0)
    total = jnp.sum(q)
    safe_total = jnp.where(total > 0.0, total, 1.0)
    return jnp.where(total > 0.0, jnp.sum(jnp.where(moved, q, 0.0)) / safe_total, 0.0)


def _cue_weights_flatten(cw):
    """Flatten CueWeights for JAX pytree: arrays as children, strings/ints as aux."""
    children = (
        cw.line_nets,
        cw.cont_net,
        cw.sorted_line_wav,
        cw.nn_line_wav,
        cw.line_old_idx,
        cw.cont_wav,
        # Batched arrays (JAX traceable)
        cw.batched_param_shifts,
        cw.batched_param_scales,
        cw.batched_W_hidden,
        cw.batched_b_hidden,
        cw.batched_alpha_hidden,
        cw.batched_beta_hidden,
        cw.batched_W_out,
        cw.batched_b_out,
        cw.batched_pca_scale,
        cw.batched_pca_shift,
        cw.batched_pca_comp,
        cw.batched_pca_mean,
        cw.batched_spec_scale,
        cw.batched_spec_shift,
        cw.batched_sort_idx,
        # ``line_wav_selections`` is a tuple of int arrays. It must live in
        # children, not aux_data: arrays in aux trigger a ``ValueError``
        # ("arrays cannot be passed as metadata fields") on the second JIT
        # cache lookup, because aux equality compares with ``==`` which
        # returns an array on ndarray inputs. See issue #464.
        cw.line_wav_selections,
        # Optional per-line emulator error (None for pre-#2941 weights files).
        cw.line_emul_sigma_frac,
        cw.cont_sort_idx,
    )
    # Non-array aux: strings and int tuples only.
    aux_data = (cw.line_names, cw.batched_n_lines)
    return children, aux_data


def _cue_weights_unflatten(aux_data, children):
    """Unflatten CueWeights from JAX pytree."""
    (
        line_nets,
        cont_net,
        sorted_line_wav,
        nn_line_wav,
        line_old_idx,
        cont_wav,
        b_ps,
        b_psc,
        b_Wh,
        b_bh,
        b_ah,
        b_beh,
        b_Wo,
        b_bo,
        b_pcas,
        b_pcash,
        b_pcac,
        b_pcam,
        b_ss,
        b_ssh,
        b_si,
        line_wav_selections,
        line_emul_sigma_frac,
        cont_sort_idx,
    ) = children
    line_names, batched_n_lines = aux_data
    return CueWeights(
        line_nets=line_nets,
        cont_net=cont_net,
        line_names=line_names,
        line_wav_selections=line_wav_selections,
        sorted_line_wav=sorted_line_wav,
        nn_line_wav=nn_line_wav,
        line_old_idx=line_old_idx,
        cont_wav=cont_wav,
        batched_param_shifts=b_ps,
        batched_param_scales=b_psc,
        batched_W_hidden=b_Wh,
        batched_b_hidden=b_bh,
        batched_alpha_hidden=b_ah,
        batched_beta_hidden=b_beh,
        batched_W_out=b_Wo,
        batched_b_out=b_bo,
        batched_pca_scale=b_pcas,
        batched_pca_shift=b_pcash,
        batched_pca_comp=b_pcac,
        batched_pca_mean=b_pcam,
        batched_spec_scale=b_ss,
        batched_spec_shift=b_ssh,
        batched_n_lines=batched_n_lines,
        batched_sort_idx=b_si,
        line_emul_sigma_frac=line_emul_sigma_frac,
        cont_sort_idx=cont_sort_idx,
    )


# Register after class definition
jax.tree_util.register_pytree_node(CueWeights, _cue_weights_flatten, _cue_weights_unflatten)


def _subnet_flatten(sw):
    """Flatten SubNetWeights: arrays as children, n_layers as aux."""
    children = (
        sw.W,
        sw.b,
        sw.alphas,
        sw.betas,
        sw.param_shift,
        sw.param_scale,
        sw.pca_shift,
        sw.pca_scale,
        sw.log_spec_shift,
        sw.log_spec_scale,
        sw.pca_components,
        sw.pca_mean,
    )
    return children, sw.n_layers


def _subnet_unflatten(n_layers, children):
    """Unflatten SubNetWeights."""
    (
        W,
        b,
        alphas,
        betas,
        param_shift,
        param_scale,
        pca_shift,
        pca_scale,
        log_spec_shift,
        log_spec_scale,
        pca_components,
        pca_mean,
    ) = children
    return SubNetWeights(
        W=W,
        b=b,
        alphas=alphas,
        betas=betas,
        param_shift=param_shift,
        param_scale=param_scale,
        pca_shift=pca_shift,
        pca_scale=pca_scale,
        log_spec_shift=log_spec_shift,
        log_spec_scale=log_spec_scale,
        pca_components=pca_components,
        pca_mean=pca_mean,
        n_layers=n_layers,
    )


jax.tree_util.register_pytree_node(SubNetWeights, _subnet_flatten, _subnet_unflatten)
