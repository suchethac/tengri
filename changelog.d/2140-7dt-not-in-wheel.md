Changed
- **The 7DT filter curves no longer ship in the wheel or sdist (#2140).** The
  23 bundled curves under ``src/tengri/data/filters_7dt`` were removed from
  the release build (their ``[tool.setuptools.package-data]`` entry and the
  package itself); redistribution permission for the delivered curves is not
  on record. The repo copy is kept. Loading any ``7dt_*`` band from an
  installed wheel now raises :class:`~tengri.config.exceptions.TengriIOError`
  saying where to get the curves (a git checkout of the repository, or the
  depositor) instead of failing deep in the loader.
