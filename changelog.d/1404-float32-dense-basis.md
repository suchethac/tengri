Fixed
- The `dense_basis` star formation history no longer returns NaN in float32, where about a third of its prior draws did. Float64 results are unchanged. (#1404)
