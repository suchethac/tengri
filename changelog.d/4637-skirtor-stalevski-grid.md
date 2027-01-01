Fixed
- `agn={'type': 'skirtor_stalevski'}` extends the model's wavelength grid to its template (10 Å to 1 cm), as the other SKIRTOR models do. The spectrum used to stop at the edges of the stellar library, which dropped the AGN light beyond them (about 13 % of the luminosity below 91 Å at 60° inclination). Values inside the old range change only by the finer grid (#4637).
