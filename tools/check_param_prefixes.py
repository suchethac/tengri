#!/usr/bin/env python3
"""CI guard for free-parameter prefix compliance with NAMING_CONTRACT.md §3.2.

This script walks every registered parameter and verifies that its name:
1. Is registered in the parameter registry (via tengri.list_parameters())
2. Follows the mandatory domain prefix rule (NAMING_CONTRACT §3.2):

    sfh_, met_, dust_, neb_, agn_, eline_, noise_, radio_, xray_, shock_,
    chem_, igm_, dla_, or is exactly 'redshift'.

Usage
-----
    python tools/check_param_prefixes.py

Exit code 0 if all parameters pass; non-zero with violations listed otherwise.

Implementation
--------------
Every name in the parameter registry must satisfy the NAMING_CONTRACT §3.2
prefix rule.

Violations can be:
- Fixed with a rename + alias (preferred), or
- Added to an allowlist with a tracking note (temporary/known).
"""

import re
import sys
from pathlib import Path

# Add src/ to path so we can import tengri
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# ── Naming contract regex ───────────────────────────────────────────────────

ALLOWED_PREFIXES = re.compile(
    r"^(sfh_|met_|dust_|neb_|agn_|eline_|noise_|radio_|xray_|shock_|chem_|igm_|dla_|spatial_|agb_dust_).*$"
)
EXACT_MATCHES = {"redshift"}

#: Registered names from before the rule covered the whole registry. Do not add to it:
#: give a new parameter a contract prefix. A name that leaves the registry must leave here.
KNOWN_EXCEPTIONS = frozenset(
    {
        "gas_logco",
        "gas_logn",
        "gas_logno",
        "ionspec_index1",
        "ionspec_index2",
        "ionspec_index3",
        "ionspec_index4",
        "ionspec_logLratio1",
        "ionspec_logLratio2",
        "ionspec_logLratio3",
        "line_flux_scaling",
        "lsf_scale",
        "mol_h2_log_density",
        "mol_h2_log_h_ratio",
        "mol_h2_log_mass",
        "mol_h2_opr_frac",
        "mol_h2_slope",
        "mol_h2_tau_si",
        "sigma_v_kms",
    }
)


def is_valid_param_name(name: str, registered_params: set[str] | None = None) -> bool:
    """Check if a parameter name complies with NAMING_CONTRACT §3.2.

    Multi-population (ADR-0012): names of the form
    ``"<population_name>.<param_name>"`` are valid iff the part after the
    first ``.`` satisfies the bare-name rule. This lets every population's
    namespaced parameters share the same prefix discipline without
    duplicating the registry per population.

    Parameters
    ----------
    name : str
        Parameter name to validate.
    registered_params : set[str] | None, optional
        Set of registered parameter names from the registry. If provided,
        the bare name (after namespace strip) must be in this set AND
        satisfy the prefix rule.

    Returns
    -------
    bool
        True if name matches the contract and is registered; False otherwise.
    """
    # Strip multi-population namespace (ADR-0012) before applying prefix check.
    bare_name = name.split(".", 1)[1] if "." in name else name
    # Check registry membership against the bare name
    if registered_params is not None and bare_name not in registered_params:
        return False
    # Check prefix rule against the bare name
    return bare_name in EXACT_MATCHES or bool(ALLOWED_PREFIXES.match(bare_name))


def collect_registered_params() -> set[str]:
    """Union of every declared parameter name the guard should accept.

    ``tengri.list_parameters()`` covers only the bucket registries (dust_*,
    agn_*, neb_*, ...). Structural SFH parameters are declared per-variant in
    ``SFH_REGISTRY`` (e.g. ``sfh_dpl_alpha``) and must be unioned in, plus the
    top-level settings every spec carries.
    """
    import tengri
    from tengri.components.stellar.sfh.registry import SFH_REGISTRY

    registered = set(tengri.list_parameters().names())
    for entry in SFH_REGISTRY.values():
        params = getattr(entry, "params", None)
        if params:
            registered.update(params.keys())
    registered.add("redshift")
    return registered


def main() -> int:
    """Run the parameter prefix guard.

    Returns
    -------
    int
        0 if all checks pass; 1 if violations found.
    """
    all_violations = []

    # Load the parameter registry
    try:
        registered_params = collect_registered_params()
    except Exception as e:
        print(f"ERROR loading parameter registry: {e}", file=sys.stderr)
        return 1

    stale = sorted(KNOWN_EXCEPTIONS - registered_params)
    if stale:
        print(f"KNOWN_EXCEPTIONS names no longer registered, remove them: {stale}")
        return 1

    for name in sorted(registered_params - KNOWN_EXCEPTIONS):
        if not is_valid_param_name(name, registered_params):
            all_violations.append(name)

    # Report findings
    if all_violations:
        print("Parameter violations found:")
        print()
        for param_name in sorted(all_violations):
            print(f"  [invalid prefix (not in NAMING_CONTRACT)] {param_name}")
        print()
        return 1

    print("All registered parameter names comply with NAMING_CONTRACT §3.2. ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())
