Breaking
- **`tengri.dust.list_laws` is deprecated (#3547 D15).** Calling it emits
  `DeprecationWarning` and returns `tengri.list_dust_laws()` (whose `fn`
  column holds each registered callable, hidden from the rendered table, so
  `tengri.list_dust_laws().to_dict("fn")` is the name→callable mapping);
  `tengri.dust.list_laws(headline=True)` raises `TengriError` naming
  `tengri.list_dust_laws()`. The bridge will be removed together with the
  reproduction re-renders. The attenuation-module re-export of `list_laws`
  is removed: accessing it raises `TengriError` naming `tengri.list_dust_laws()`.
- **`tengri.list_remote_ssps()` is now a top-level lister** (#3547 D15), returning `_RegistryTable` like every other `tengri.list_*` verb; it makes a live HTTP request on every call (noted in its docstring), so `describe`, `search` and `list_all` do not sweep it; `list_known_ssps` serves the same names offline.
- **`tengri.describe(name, *, group=None)` now lists every match** (#3547 D19). With no `group` it renders each match, each block labelled with its group, and never errors on an ambiguous name (`KeyError` only when there is no match anywhere). `group=` narrows to one group: a build-group name (`neb`, `agn`, `dust_attenuation`, `dust_emission`, `sfh`, `radio`, `xray`, `igm`, `shock`, `met`) selects that group's menus, so `describe('powerlaw', group='agn')` is the AGN disc block and `group='radio'` the radio AGN block; any other string selects a raw `kind` or block category (`'disc'`, `'blr'`); an unknown group raises `KeyError` naming the groups that match. A single match still returns the plain record; indexing a multi-match result by field name (`describe('cue')['kind']`) raises `KeyError` naming the groups instead of reading the first match. The filter and preset `describe` functions stay module-scoped and reachable through `tengri.describe`.
