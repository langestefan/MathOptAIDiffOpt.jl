# MathOptAIDiffOpt.jl

## Deferred: freezing layers with a `filter` keyword

We tried and removed a `filter` keyword on `parameterize` / `add_trainable_predictor`, like
`MathOptAI.replace_weights_with_variables(model, predictor; filter)`, to keep chosen layers
constant. It was removed because:

- it had to be threaded through every `parameterize` method, which roughly doubled
  `src/parameterize.jl`;
- the Lux helpers (`weight_arrays`, `restructure_gradient`) assume every layer is trainable,
  so it did not work for Lux users, who can freeze with `Optimisers.freeze!` instead;
- calling `parameterize(model, p; filter)` silently skips custom `parameterize` methods that
  do not declare keyword arguments, so custom predictors had to add `; kwargs...`.

What it would still buy: frozen layers add no parameters, so the model is smaller and the
DiffOpt reverse pass is cheaper (`freeze!` only discards gradients after they are computed),
and it would give a way past the `ArgumentError` for `LayerNorm`, `GCNConv` and `TAGConv`. Revisit if someone needs either.
