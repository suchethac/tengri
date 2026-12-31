Fixed
- A NUTS or MAP fit whose best fit sits on a jump in the gradient (for example at the onset of
  a `delayed` star formation history) no longer runs every L-BFGS round of the MAP start to its
  iteration cap. A round ends when the loss has stopped falling (#4617).
