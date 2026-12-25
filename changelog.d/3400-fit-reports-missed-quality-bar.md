Added
- An MCMC fit now says when it finishes below the usual quality bar: an R-hat of 1.01 or more, an effective sample size of 400 or less, or more than 1 % divergent draws. The warning names the worst parameter and suggests a longer run, and `posterior.diagnostics["convergence_note"]` keeps the text. The draws are unchanged. (#3400)
