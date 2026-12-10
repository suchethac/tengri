Fixed
- The Lopez et al. 2024 citation (`adaf_lopez2024`, `skirtor` disc type 2, the `lopez24` X-ray corona) now points at A&A 692, A209, DOI 10.1051/0004-6361/202450510, arXiv:2404.16938, replacing the wrong volume, page, title and a DOI that did not resolve (#3330).
- `tengri.components.agn.grahsp` is the subpackage again: `import tengri.components.agn.grahsp.lines` works. The package no longer re-exports the `grahsp` function under the subpackage's name; import it from `tengri.components.agn.grahsp` (#3564).
