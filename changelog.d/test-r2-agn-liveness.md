Changed
- **AGN liveness contract runs each arm once across the two tiers.** The slow tier now takes the pairs the fast sample does not cover, and the polar gradient is jitted once per model (test-only change).
