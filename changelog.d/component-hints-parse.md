Fixed
- **Component menu calls paste as valid Python.** Seven rows of `tengri.list_components()` (`stellar`, `agn`, `nebular`, `radio`, `igm`, `xray`, `shock`) had a note in parentheses after the `SEDModel.build(...)` call, so pasting the line raised a `SyntaxError`. The note is now a comment.
