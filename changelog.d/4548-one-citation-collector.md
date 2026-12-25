Removed
- **`Bibliography.from_config` is removed (#4548).** Use `Bibliography.from_object` or `collect_citations`, which now list the same references. `from_object` returned only the framework references for a built model. Every composable AGN disc and torus block with a paper is now cited. An error inside a component's `citations()` is raised instead of skipped.
