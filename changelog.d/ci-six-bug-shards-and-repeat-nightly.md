Changed
- CI splits the slowest test group, `regression-b`, into six jobs instead of three. A nightly run on a commit that an earlier nightly run already tested in full now repeats that run's result, pass or fail, instead of running every test again.
