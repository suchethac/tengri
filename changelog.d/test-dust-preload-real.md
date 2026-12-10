Changed
- **The #390 dust-emission preload test asserts a resolution.** It checks that preloading a lazy dust-emission model replaces its registry slot, records it as resolved, and returns the same SED as the lazy first call, independent of earlier state.
