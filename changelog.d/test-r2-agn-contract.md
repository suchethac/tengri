Changed
- **AGN contract tests are stricter and cheaper.** The Fritz build test now predicts finite, positive infrared photometry and checks that the torus moves it; the Fritz tests reuse one cached grid engine. The template threading guard skips only for a missing grid file on the four known Synthesizer arms; any other build or trace error now fails.
