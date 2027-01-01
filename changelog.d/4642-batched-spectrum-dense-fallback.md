Fixed
- A spectrum catalog fit with `metric="dense"` warns when a galaxy falls back to the diagonal metric because its pilot run is too short. It fell back without saying so before; the photometry catalog fit already warned (#4642).
