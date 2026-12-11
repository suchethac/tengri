Fixed
- **ForwardModel now forwards `line_design` and the band spec to its inner SED.** A fit with fitted emission lines built through `ForwardModel` no longer raises `AttributeError` (#3606, #3668).
- **Five stale contract censuses and guards updated to the current API.** Refusal tests that pass a removed argument inside `pytest.raises(TypeError)` are no longer reported as stale calls, and the ambiguity-note guard owes a build call only for buildable alternatives.
