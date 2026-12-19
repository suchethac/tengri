Changed
=======

Per-band ``NoiseModel.calibration_floor`` arrays are now wired into likelihood scoring (#3645 item 3). Before, an array was validated and then silently dropped, so the fit ran as if no floor was set. This is a behavior change for any fit that passes an array: its numbers move. A wrong-length array raises ``ParameterError`` naming ``n_bands``. The legacy jit and VI engines and the marginalized, fitted-line and pixel-covariance terms refuse an array by name.

Added
=====

``NoiseModel`` accepts ``scale="model"`` (the default, so no existing number moves) or ``scale="observed"`` to choose the flux the calibration floor multiplies. ``"observed"`` floors detected bands by the measured flux and leaves upper and lower limits unfloored.
