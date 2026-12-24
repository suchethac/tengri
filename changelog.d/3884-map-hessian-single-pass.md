Performance
- **The MAP convergence check compiles the model once** (`#3884`). Its Hessian is built in batches of parameters, and the compiled program used to hold two or three copies of the forward model. Values, gradients and Hessians agree with the previous version to rounding.
