Fixed
- **`list_components()` says how to turn each component on.** 32 of the 38 rows had a `use` such as `tengri.themis`, which does not exist. Each row now gives a `SEDModel.build(...)` call for that component.
