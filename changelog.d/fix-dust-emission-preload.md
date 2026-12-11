Fixed
- **Preloading the Draine & Li 2014 and Dale & Helou 2002 dust emission models (#390).** A `draine_li2014` (or `dl14`) model whose first call ran inside a JAX jit trace could leak a tracer, so a later call outside the trace raised `UnexpectedTracerError`. Calling `preload_emission_model("dh02_ce01")` raised a `TypeError` about the missing `log_L_ir`.
