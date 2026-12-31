Fixed
- `PopulationSEDModel` raises when `shared` names a parameter the template does not have. With the default `shared` and a template without PSD parameters it now warns that no parameter is shared and each galaxy is fitted independently; before, both cases passed silently.
