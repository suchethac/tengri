Fixed
- **The PCHIP metallicity tangents compile as one program again (#3632).** The windowed slope computation (#3541) ran its roughly thirty ops per window eagerly, so each window's ops were separate XLA compiles and a free-redshift panchromatic build exceeded its compile budget (147 against 120). The windows now compile as one program per grid shape.
