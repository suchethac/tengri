# SPDX-License-Identifier: BSD-3-Clause
"""``Bibliography``: a live citation container carried by tengri objects.

Each object that performs scientific work (``SEDModel``, ``Fitter``,
``FitResult``, a ``Posterior``) owns a :class:`Bibliography` instance.
Components register themselves into that bibliography at construction time
or when they are invoked. Reading the bibliography gives the user exactly
the citations that *their* configured run requires; no more, no less.

Basic usage
-----------

>>> import tengri as tg  # doctest: +SKIP
>>> model = tg.SEDModel.build(
...     ssp_data=ssp, observation=obs, **tg.recipes.high_z()
... )  # doctest: +SKIP
>>> bib = tg.Bibliography.from_object(model)  # doctest: +SKIP
>>> print(bib.report())  # doctest: +SKIP
>>> print(bib.to_bibtex())  # doctest: +SKIP
>>> bib.keys  # doctest: +SKIP

The container is intentionally small: it is an ordered, deduplicated list
of registry keys plus helpers for human / BibTeX output.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, ClassVar

from tengri.citations.citation import Citation
from tengri.citations.collect import collect_citations


@dataclass
class Bibliography:
    """Ordered, deduplicated set of citation keys for a specific run.

    Attributes
    ----------
    keys : list[str]
        Registry keys (e.g. ``"calzetti2000"``), in insertion order, without
        duplicates.
    source : str
        Human-readable label describing what the bibliography is tied to
        (e.g. ``"star-forming model"``); used in ``report()``.
    """

    keys: list[str] = field(default_factory=list)
    source: str = ""
    _seen: set[str] = field(default_factory=set, repr=False)

    # -- mutation -----------------------------------------------------------

    def add(self, *keys: str) -> Bibliography:
        """Add one or more citation keys. Duplicates are silently ignored.

        Parameters
        ----------
        *keys : str
            Registry keys (e.g. ``"calzetti2000"``). Empty strings and
            keys already present are skipped.

        Returns
        -------
        Bibliography
            ``self``, to allow chaining (``bib.add("a").add("b")``).

        Examples
        --------
        >>> bib = Bibliography().add("tengri", "jax").add("dsps")
        >>> bib.keys
        ['tengri', 'jax', 'dsps']
        >>> _ = bib.add("tengri")  # duplicate silently ignored
        >>> bib.keys
        ['tengri', 'jax', 'dsps']
        """
        for k in keys:
            if not k:
                continue
            if k not in self._seen:
                self._seen.add(k)
                self.keys.append(k)
        return self

    def extend(self, other: Bibliography | Iterable[str]) -> Bibliography:
        """Absorb keys from another Bibliography or iterable of keys.

        Parameters
        ----------
        other : Bibliography | Iterable[str]
            Source bibliography or plain iterable of registry keys.

        Returns
        -------
        Bibliography
            ``self``.

        Examples
        --------
        >>> bib = Bibliography().add("tengri")
        >>> other = Bibliography().add("jax", "dsps")
        >>> bib.extend(other).keys
        ['tengri', 'jax', 'dsps']
        """
        if isinstance(other, Bibliography):
            self.add(*other.keys)
        else:
            self.add(*list(other))
        return self

    def remove(self, key: str) -> None:
        """Remove a key. Silently no-op if the key is not present.

        Parameters
        ----------
        key : str
            Registry key to drop.

        Examples
        --------
        >>> bib = Bibliography().add("tengri", "jax")
        >>> bib.remove("jax")
        >>> bib.keys
        ['tengri']
        """
        if key in self._seen:
            self._seen.discard(key)
            self.keys = [k for k in self.keys if k != key]

    # -- queries ------------------------------------------------------------

    def __contains__(self, key: object) -> bool:
        return key in self._seen

    def __iter__(self):
        """Iterate over :class:`Citation` records (missing keys skipped)."""
        from tengri.citations.registry import cite

        for k in self.keys:
            try:
                yield cite(k)
            except KeyError:
                continue

    def __len__(self) -> int:
        return len(self.keys)

    def __bool__(self) -> bool:
        return bool(self.keys)

    def to_list(self) -> list[Citation]:
        """Return a list of :class:`Citation` records (missing keys skipped)."""
        return list(self)

    def by_category(self) -> dict[str, list[Citation]]:
        """Group citations by :attr:`Citation.category`, preserving insertion order.

        Returns
        -------
        dict of (str, list[Citation])
            Mapping from category name (``"ssp"``, ``"dust_attenuation"``,
            …) to the list of records in that category. Keys appear in the
            order their first member was added to the bibliography.

        Examples
        --------
        >>> from tengri.citations import Bibliography
        >>> bib = Bibliography().add("tengri", "calzetti2000")
        >>> grouped = bib.by_category()
        >>> sorted(grouped)
        ['dust_attenuation', 'framework']
        >>> [c.key for c in grouped["dust_attenuation"]]
        ['calzetti2000']
        """
        groups: dict[str, list[Citation]] = {}
        for c in self:
            groups.setdefault(c.category or "other", []).append(c)
        return groups

    # -- serialization ------------------------------------------------------

    # Stable print order for categories (others appended alphabetically).
    _CATEGORY_ORDER: ClassVar[tuple[str, ...]] = (
        "framework",
        "ssp",
        "sfh",
        "dust_attenuation",
        "dust_emission",
        "nebular",
        "agn",
        "igm",
        "preprocessing",
        "inference",
        "reference_code",
        "other",
    )

    _CATEGORY_HEADINGS: ClassVar[dict[str, str]] = {
        "framework": "Framework & theory",
        "ssp": "Stellar populations",
        "sfh": "Star formation history",
        "dust_attenuation": "Dust attenuation",
        "dust_emission": "Dust emission",
        "nebular": "Nebular emission",
        "agn": "AGN",
        "igm": "Intergalactic medium",
        "preprocessing": "Preprocessing",
        "inference": "Inference",
        "reference_code": "Peer codes (comparison / implementation credit)",
        "other": "Other",
    }

    def report(self, *, group_by_category: bool = True) -> str:
        """Human-readable multi-line report.

        Parameters
        ----------
        group_by_category : bool, optional
            If True (default), citations are grouped under category headings
            (Stellar populations / Dust / Nebular / Inference …). If False,
            print one flat numbered list.

        Returns
        -------
        str
            Multi-line report suitable for terminal or notebook output.

        Notes
        -----
        **JIT-compatible**: no, pure Python string formatting.

        Each citation renders as ``short; role`` on the first line, title
        on the second, and DOI / arXiv / upstream-code links on the third.
        The category ordering is stable (framework → ssp → dust → nebular
        → agn → igm → preprocessing → inference → reference_code → other).

        Examples
        --------
        >>> from tengri.citations import Bibliography
        >>> bib = Bibliography().add("calzetti2000")
        >>> print(bib.report())  # doctest: +SKIP
        Please cite the following when publishing results:
          ── Framework & theory ─────────────────────────────
            • Cooray et al. (2026, Paper I): ...
          ── Stellar populations ────────────────────────────
            • Hearin et al. (2023): ...
          ── Dust attenuation ───────────────────────────────
            • Charlot & Fall (2000): ...
            • Calzetti et al. (2000): ...
        """
        cites = self.to_list()
        if not cites:
            return "No citations registered.\n"
        header = "Please cite the following when publishing results:"
        if self.source:
            header += f"  ({self.source})"
        lines = [header, ""]

        if group_by_category:
            groups = self.by_category()
            ordered: list[str] = [c for c in self._CATEGORY_ORDER if c in groups]
            ordered += sorted(c for c in groups if c not in self._CATEGORY_ORDER)
            for cat in ordered:
                heading = self._CATEGORY_HEADINGS.get(cat, cat.replace("_", " ").title())
                lines.append(f"  ── {heading} " + "─" * max(2, 50 - len(heading)))
                for c in groups[cat]:
                    lines.extend(self._render_citation(c))
                lines.append("")
        else:
            for i, c in enumerate(cites, 1):
                lines.extend(self._render_citation(c, index=i))
                lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _render_citation(c: Citation, *, index: int | None = None) -> list[str]:
        """Render a single citation into 2-3 output lines."""
        prefix = f"  [{index}] " if index is not None else "    • "
        out = [f"{prefix}{c.short} : {c.role}"]
        if c.title:
            out.append(f"        {c.title}")
        bits: list[str] = []
        if c.doi:
            bits.append(f"DOI: {c.doi}")
        if c.arxiv:
            bits.append(f"arXiv: {c.arxiv}")
        if c.upstream_code:
            bits.append(f"code: {c.upstream_code}")
        if bits:
            out.append("        " + "   ".join(bits))
        return out

    def to_bibtex(self) -> str:
        """BibTeX block of every citation, ready to paste into a .bib file.

        Returns
        -------
        str
            Concatenated BibTeX entries separated by blank lines.

        Examples
        --------
        >>> bib = Bibliography().add("calzetti2000")
        >>> print(bib.to_bibtex())  # doctest: +SKIP
        @article{Calzetti_2000,
          author = {{Calzetti}, Daniela and ...},
          title = {...},
          year = {2000},
          ...
        }
        """
        return "\n\n".join(c.to_bibtex() for c in self)

    def __str__(self) -> str:  # short summary, e.g. in repr-heavy REPLs
        if not self.keys:
            return "Bibliography(empty)"
        preview = ", ".join(self.keys[:4])
        more = "" if len(self.keys) <= 4 else f" (+{len(self.keys) - 4} more)"
        return f"Bibliography({len(self.keys)}: {preview}{more})"

    # -- construction helpers ----------------------------------------------

    @classmethod
    def from_object(cls, obj: Any, *, include_backend: bool = True) -> Bibliography:
        """Build a Bibliography by inspecting any tengri object.

        Looks for the ``bibliography`` attribute first (in which case it's
        returned verbatim), otherwise falls back to inspecting
        ``model_config``, the last inference backend used, and any
        ``@cites``-annotated callables found on the object.

        Parameters
        ----------
        obj : Any
            SEDModel, Fitter, SEDModelConfig, FitResult, or any other
            object whose configuration can be inspected for component choices.
        include_backend : bool, optional
            Include inference-backend citations from ``obj._last_backend``
            or ``obj.backend_name``. Default ``True``.

        Returns
        -------
        Bibliography
            Newly constructed (or the object's existing :attr:`bibliography`
            attribute, if present).

        Notes
        -----
        **JIT-compatible**: no, performs attribute introspection.

        Examples
        --------
        >>> import tengri as tg
        >>> model = tg.SEDModel.build(
        ...     ssp_data=ssp,
        ...     observation=obs,
        ...     **tg.recipes.star_forming_photometry(),
        ... )  # doctest: +SKIP
        >>> bib = Bibliography.from_object(model)  # doctest: +SKIP
        >>> bib.keys  # doctest: +SKIP
        ['tengri', 'jax', 'dsps', 'charlot_fall2000', 'calzetti2000']
        """
        existing = getattr(obj, "bibliography", None)
        if isinstance(existing, Bibliography):
            return existing

        # Determine source label from class name if none provided.
        source = type(obj).__name__
        preset = getattr(obj, "preset_name", None)
        if preset:
            source = f"{source}(preset={preset})"

        bib = cls(source=source)

        bib.add(*(c.key for c in collect_citations(obj, include_backend=include_backend)))

        return bib

    def add_backend(self, backend: str | None) -> Bibliography:
        """Append citations for an inference backend.

        Parameters
        ----------
        backend : str or None
            Name as passed to :meth:`tengri.Fitter.run`; e.g. ``"map"``,
            ``"vi"``, ``"mcmc_nuts"``, ``"mcmc_raytrace"``, ``"evidence"``,
            ``"ess"``, ``"pathfinder"``. ``None`` is a silent no-op.

        Returns
        -------
        Bibliography
            ``self`` for chaining.

        Examples
        --------
        >>> bib = Bibliography()
        >>> bib.add_backend("mcmc_nuts").keys
        ['blackjax']
        >>> bib.add_backend("vi").keys
        ['blackjax', 'nifty', 'ift']
        """
        if not backend:
            return self
        from tengri.citations.associations import BACKEND_CITATIONS

        self.add(*BACKEND_CITATIONS.get(str(backend), []))
        return self
