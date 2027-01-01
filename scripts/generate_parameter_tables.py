#!/usr/bin/env python
"""Generate per-domain parameter tables from component registries.

This script generates RST reference tables documenting all configurable
parameters for each physics component. Tables are written to
docs/_generated/ for inclusion in the published API reference.

The tables are organized by domain (sfh, dust_attenuation, neb, etc.) and
list each parameter's:
- Name (both short and full prefixed)
- Default value / free prior
- Units
- Description

Tables are regenerated on each `make html` via conf.py's setup hook.

Usage
-----
python scripts/generate_parameter_tables.py

Output
------
docs/_generated/parameter_tables.md
    RST file with all per-domain parameter tables, ready for inclusion
    in the reference documentation via ``.. include::``.
docs/_generated/parameter_reference.md
    One table row per declared parameter, included by
    docs/model_reference/parameters.md.
"""

from __future__ import annotations

import pathlib
import re
from collections.abc import Mapping

# (heading, owner module without "tengri.", declaration groups or None for all of them).
# The first match wins; a record that matches nothing is listed under "Other".
_SECTIONS = (
    ("Star formation history", "components.stellar.sfh.registry", None),
    ("Metallicity", "components.stellar.sfh.met_registry", None),
    ("Alpha enhancement", "components.stellar._params", None),
    ("Dust emission", "components.dust._params", ("PARAMS",)),
    ("Dust attenuation", "components.dust._params", None),
    ("Shock emission", "components.nebular._params", ("SHOCK_PARAMS",)),
    ("Nebular emission", "components.nebular._params", None),
    ("Intergalactic medium", "components.igm._params", None),
    ("Active galactic nuclei", "components.agn._params", None),
    ("X-ray", "components.xray._params", None),
    ("X-ray", "components.xray.agn_xray._params", None),
    ("Radio", "components.radio._params", None),
    ("Molecular gas", "components.molecular._params", None),
    ("Redshift, observation and shared parameters", "observation._params", None),
    ("Redshift, observation and shared parameters", "parameters._shared", None),
)
_TABLE_HEAD = (
    "| Parameter | Declared value or prior | Prior under `FREE` | Description |",
    "|:---|:---|:---|:---|",
)


def _section_of(record) -> str:
    """Page heading of a parameter record."""
    owner = record.owner.removeprefix("tengri.")
    for heading, module, groups in _SECTIONS:
        if owner == module and (groups is None or record.group in groups):
            return heading
    return "Other"


def _row(record) -> str:
    """Table row of a parameter record."""

    def code(prior) -> str:
        text = re.sub(r"-?\d+\.\d{6,}", lambda m: f"{float(m[0]):.6g}", repr(prior))
        default = getattr(prior, "default", None)
        if default is not None and type(prior).__name__ != "Fixed" and "default=" not in text:
            text = f"{text}`, default `{float(default):.6g}"
        return f"`{text}`"

    def fixed(prior) -> bool:
        return type(prior).__name__ == "Fixed"

    free = record.prior if record.free_prior is None else record.free_prior
    # First sentence only, without issue numbers; the declaration keeps the full text.
    text = re.split(
        r"(?<=\.)(?<!e\.g\.)(?<!i\.e\.)(?<!al\.)(?<!Eq\.)(?<!vs\.) (?=[A-Z])",
        " ".join(record.description.split()),
    )[0]
    text = re.sub(r",? ?#\d+", "", text).replace(" ()", "").rstrip(".")
    if record.units and not re.search(rf"[\[(]{re.escape(record.units)}[\];,)]", text):
        text += f" [{record.units}]"
    # Odd pieces are code spans, which need no escapes except for the cell separator.
    pieces = re.split(r"(`+[^`]+`+)", text)
    pieces[::2] = [re.sub(r"([\\$<*_\[\]~])", r"\\\1", piece) for piece in pieces[::2]]
    text = "".join(pieces).replace("|", r"\|")
    return (
        f"| `{record.name}` | {code(record.prior)} "
        f"| {'stays fixed' if fixed(free) else code(free)} | {text} |"
    )


def parameter_reference(records: Mapping) -> str:
    """Render one table row per declared parameter, grouped by component.

    Parameters
    ----------
    records : mapping
        Parameter name to ``ParameterRecord``, as ``registry()`` returns it.

    Returns
    -------
    str
        MyST text: a heading per component, and a subheading per star formation
        or metallicity history.
    """
    tables: dict[str, dict[str, list[str]]] = {h: {} for h, _, _ in _SECTIONS}
    for name in sorted(records):
        record = records[name]
        model = re.match(r"\w+_REGISTRY\['(.+?)'\]", record.group)
        by_model = tables.setdefault(_section_of(record), {})
        by_model.setdefault(f"### `{model[1]}`" if model else "", []).append(_row(record))

    lines: list[str] = []
    for heading, by_model in tables.items():
        if by_model:
            lines += [f"## {heading}", ""]
        for subheading in sorted(by_model):
            lines += [subheading, ""] if subheading else []
            lines += [*_TABLE_HEAD, *by_model[subheading], ""]
    return "\n".join(lines)


def structural_key_reference() -> str:
    """Render structural keys across all domains.

    Reads tengri.parameters.groups._GROUP_STRUCTURAL_KEYS and emits
    a reference table per domain. The internal '*' wildcard is rendered
    as 'all_params' (the user-facing name); '*' itself is never displayed.

    Returns
    -------
    str
        RST-formatted section with tables for each domain's structural keys.
    """
    from tengri.parameters.groups import _GROUP_STRUCTURAL_KEYS

    sections = []

    # Domain-specific structural key documentation
    STRUCTURAL_KEY_DOCS = {
        # Universal
        "type": "Physics variant (e.g., 'dpl', 'calzetti', 'cue'). Required.",
        "all_params": (
            "Wildcard: set all parameters to FREE or FIXED. Only user-facing wildcard (not '*')."
        ),
        "other_params": "Exact synonym of 'all_params'; reads best written last.",
        # SFH
        "age_kernel": (
            "Age integration: 'cic' (default) or 'dsps'; both names select the same integration."
        ),
        "bin_edges_gyr": "Non-parametric bin edges (Gyr). Only for type='histogram'.",
        "field_centering": "Field draw centering. Only for type='field'.",
        # Met (none beyond type/all_params)
        # Dust attenuation
        "law": "Dust law (e.g., 'calzetti', 'ccm89'). Required for single_component.",
        "law_bc": "Birth-cloud dust law. Required with law_diff on two_component.",
        "law_diff": "Diffuse dust law. Required with law_bc on two_component.",
        "law_neb": "Nebular dust law (reddens birth-cloud continuum only).",
        "dust_curve": "WG00 attenuation curve selector.",
        "geometry": "WG00 geometry ('slab', 'sphere', etc.).",
        "structure": "WG00 structure ('clumpy', 'homogeneous', etc.).",
        "slope_bc": "Birth-cloud law parameter override (two_component).",
        "slope_diff": "Diffuse law parameter override (two_component).",
        "slope_neb": "Nebular law parameter override (two_component).",
        "bump_strength_bc": "Birth-cloud bump strength override (two_component).",
        "bump_strength_diff": "Diffuse bump strength override (two_component).",
        "bump_strength_neb": "Nebular bump strength override (two_component).",
        "Rv_bc": "Birth-cloud RV override (two_component).",
        "Rv_diff": "Diffuse RV override (two_component).",
        "Rv_neb": "Nebular RV override (two_component).",
        "delta_bc": "Birth-cloud delta override (two_component).",
        "delta_diff": "Diffuse delta override (two_component).",
        "delta_neb": "Nebular delta override (two_component).",
        "lyman_cutoff": "Zero attenuation below 912 Å (Lyman limit). Two-component only.",
        "lyc_reprocessed_by": (
            "Which stars' non-escaping ionizing photons are reprocessed: 'young' (birth "
            "clouds, default) or 'all' (FSPS/CIGALE style). Two-component only."
        ),
        "lyc_in_energy_balance": "Include ionizing luminosity in dust energy-balance integral.",
        "t_birth_yr": (
            "Birth-cloud dispersal age [yr] (default 1e7; pcigale ``separation_age``). "
            "Two-component only."
        ),
        "transition_width_dex": (
            "Dispersal width [dex] of every age edge; 0 (default) is the hard step. "
            "Two-component and age_binned."
        ),
        # Dust emission
        "spinning_dust": "Include small spinning dust grains.",
        "f_cnm": "Cold neutral medium fraction.",
        "eta_balance": "Energy-balance coupling parameter or prior.",
        # Nebular
        "full_catalog": "Line catalog scope (bool).",
        "grid": "CLOUDY grid specification (dict).",
        # Shock
        "abundance": "Abundance mode: 'solar', 'lmc', etc.",
        # IGM
        "patchy": "Picket-fence vs smooth IGM (bool).",
        "dla": "Damped Lyman alpha sub-block. Omit or provide {'type': ...}.",
        # Radio / X-ray (no additional structural keys beyond type/all_params/subblocks)
        # AGN
        "norm": "Cross-component normalization: 'cigale_joint' (default) or 'independent'.",
        # AGN sub-blocks (named in _GROUP_STRUCTURAL_KEYS)
        "disc": "AGN accretion disk sub-block.",
        "torus": "AGN infrared torus sub-block.",
        "nlr": "Narrow-line region sub-block.",
        "blr": "Broad-line region sub-block.",
        "feii": "Iron emission sub-block.",
        "atten": "AGN attenuation sub-block.",
        "lines": "Deprecated: expands to (nlr, blr).",
        "sf": "Star-formation radio sub-block.",
        "agn": "AGN radio sub-block.",
        # Foreground (no type, only structural keys)
        "ebmv_mw": "Milky Way E(B-V) reddening (mag).",
        "rv": "Dust RV parameter for foreground reddening.",
    }

    # Top-level groups only (no '.' in the name)
    top_groups = sorted([g for g in _GROUP_STRUCTURAL_KEYS if "." not in g])

    # MyST, included under the page's "## II." section: these headings must nest
    # below it (### and ####), or each one becomes a top-level sidebar entry.
    sections.append("### Structural keys by domain")
    sections.append("")

    for group in top_groups:
        keys = _GROUP_STRUCTURAL_KEYS[group]
        # Filter out internal '*'; show 'all_params' instead
        display_keys = []
        for k in sorted(keys):
            if k == "*":
                display_keys.append(
                    (
                        "all_params",
                        STRUCTURAL_KEY_DOCS.get(
                            "all_params", "(Wildcard: set all parameters FREE/FIXED)"
                        ),
                    )
                )
            else:
                display_keys.append((k, STRUCTURAL_KEY_DOCS.get(k, "")))

        if display_keys:
            sections.append("")
            sections.append(f"#### `{group}`")
            sections.append("")
            seen = set()
            for key_name, key_doc in display_keys:
                if key_name in seen:
                    continue
                seen.add(key_name)
                sections.append(f"- `'{key_name}'` — {key_doc}")

    return "\n".join(sections)


def _write_parameter_tables(output_dir: pathlib.Path) -> None:
    """Write parameter tables to docs/_generated/parameter_tables.md."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # For now, generate a placeholder that will be expanded later if needed
    # The structural keys are the main reference; per-parameter details live in
    # the component docstrings (and can be auto-extracted via Sphinx autodoc).
    content = f"""The structural keys of every top-level group follow. For per-component
parameter details (defaults, units, descriptions), see {{doc}}`components`
or call `tengri.describe(component_name)`.

{structural_key_reference()}
"""

    output_file = output_dir / "parameter_tables.md"
    output_file.write_text(content, encoding="utf-8")
    print(f"Wrote {output_file}")


def _write_parameter_reference(output_dir: pathlib.Path) -> None:
    """Write the per-parameter tables to docs/_generated/parameter_reference.md."""
    from tengri.parameters.registry import registry

    output_file = output_dir / "parameter_reference.md"
    output_file.write_text(parameter_reference(registry()), encoding="utf-8")
    print(f"Wrote {output_file}")


def main() -> int:
    """Generate parameter tables and write to docs/_generated/."""
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    output_dir = repo_root / "docs" / "_generated"

    try:
        _write_parameter_tables(output_dir)
        _write_parameter_reference(output_dir)
        return 0
    except Exception as e:
        print(f"Error generating parameter tables: {e}", flush=True)
        raise


if __name__ == "__main__":
    exit(main())
